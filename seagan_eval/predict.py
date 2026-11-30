"""Load a trained run and predict the limitation state of every point."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import curve_graphs, curve_sequences
from .metrics import scores
from .models import MODEL_INFO, build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_runs(checkpoint_dir, name):
    """Checkpoint files of all runs of one model."""
    return sorted((Path(checkpoint_dir) / MODEL_INFO[name]["folder"]).glob("run*.pt"))


def load_run(path):
    """Network with the trained weights of one run, and the checkpoint (input statistics, loss, run number)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["model"], ck["in_dim"])
    model.load_state_dict(ck["state_dict"])
    return model.to(DEVICE).eval(), ck


@torch.no_grad()
def predict_run(model, ck, curves, batch_size=512):
    """Class probabilities (points x 3) of every curve, in the curve's own point order."""
    info = MODEL_INFO[ck["model"]]
    if info["kind"] == "graph":
        from torch_geometric.loader import DataLoader
        graphs = curve_graphs(curves, ck["standardizer"], with_residuals=info["residuals"])
        out = []
        for b in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            b = b.to(DEVICE)
            pr = F.softmax(model(b.x, b.edge_index, getattr(b, "edge_attr", None), b.batch), dim=1).cpu().numpy()
            ptr = b.ptr.cpu().numpy()
            out += [pr[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)]
        return out
    X, L, order = curve_sequences(curves, ck["feature_mean"], ck["feature_std"])
    pr = []
    for s in range(0, len(curves), 1024):
        pr.append(F.softmax(model(X[s:s + 1024].to(DEVICE), L[s:s + 1024].to(DEVICE)), -1).cpu().numpy())
    pr = np.concatenate(pr)
    out = []
    for i, o in enumerate(order):                          # back from Ci-sorted to the curve's own order
        q = np.empty((len(o), 3))
        q[o] = pr[i, :len(o)]
        out.append(q)
    return out


def evaluate_model(checkpoint_dir, name, curves):
    """Scores of every run of one model on the given curves (one row per run)."""
    rows = []
    for path in list_runs(checkpoint_dir, name):
        model, ck = load_run(path)
        pred = [p.argmax(1) for p in predict_run(model, ck, curves)]
        rows.append({"model": name, "run": ck["run"], "loss": ck["loss"], **scores(curves, pred)})
    return pd.DataFrame(rows)
