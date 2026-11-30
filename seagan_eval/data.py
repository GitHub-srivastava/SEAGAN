"""Test curves and model inputs.

Each curve is a dictionary with the intercellular CO2 (ci, ppm), the net assimilation rate (anet,
umol m-2 s-1), the leaf temperature (tleaf, degC) and the true limitation state of every point
(y: 0 = Rubisco, Ac; 1 = RuBP regeneration, Aj; 2 = TPU, Ap).

Graph models receive a kNN graph of the points. Its edges carry two FvCB-consistency residuals:
how well the measured rate of a neighbor agrees with the rate expected if the neighbor were limited
by the same process (Rubisco or RuBP regeneration) as the point itself. Sequence models receive
the points sorted by Ci.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

CLASSES = ("Ac", "Aj", "Ap")
P_ATM = 101.325          # kPa, atmospheric pressure of the generator
O2 = 210.0               # mbar, O2 partial pressure
R_GAS = 8.314e-3         # kJ mol-1 K-1
K_NEIGHBORS = 4          # neighbors per point in the kNN graph


def load_curves(path) -> list[dict]:
    """Read a points table (one row per point) and return one dictionary per curve, in file order."""
    df = pd.read_csv(path)
    code = {c: i for i, c in enumerate(CLASSES)}
    curves = []
    for cid, g in df.groupby("curve_id", sort=False):
        g = g.sort_values("point")
        curves.append({"cid": int(cid), "n": len(g),
                       "ci": g["Ci_ppm"].to_numpy(float),
                       "anet": g["Anet_umol_m2_s"].to_numpy(float),
                       "tleaf": float(g["Tleaf_C"].iloc[0]),
                       "y": g["label"].map(code).to_numpy(int)})
    return curves


# ---------------------------------------------------------------------------
# Graph inputs
# ---------------------------------------------------------------------------
def kinetic_constants(tleaf):
    """CO2 compensation point and Michaelis-Menten constants (same temperature responses as the generator)."""
    tk = float(tleaf) + 273.15
    rt = R_GAS * 1000.0 * tk
    ko = 1000.0 / P_ATM * np.exp(12.3772 - 23720.0 / rt)
    kc = 1000.0 / P_ATM * np.exp(35.9774 - 80990.0 / rt)
    gamma_star = 1000.0 / P_ATM * np.exp(11.187 - 24460.0 / rt)
    return gamma_star, kc, ko


def knn_edges(ci, anet, k=K_NEIGHBORS):
    """Undirected kNN graph on the unnormalized (Ci, Anet) pairs, returned as a 2 x E array of directed edges."""
    X = np.column_stack([ci, anet]).astype(float)
    dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    src, dst = [], []
    for i in range(len(X)):
        for j in np.argsort(dist[i])[:min(k, len(X) - 1)]:
            src += [i, j]
            dst += [j, i]
    return np.unique(np.array([src, dst], dtype=np.int64).T, axis=0).T


def edge_residuals(c, edges, clip=5.0):
    """Two residuals per edge (source j -> target i): the rate at j minus the rate predicted from i,
    assuming that j is limited like i by Rubisco (first column) or by RuBP regeneration (second column),
    divided by the range of Anet of the curve."""
    gamma_star, kc, ko = kinetic_constants(c["tleaf"])
    ci, a = np.asarray(c["ci"], float), np.asarray(c["anet"], float)
    dci = np.maximum(ci - gamma_star, 1.0)
    shape_c = dci / (ci + kc * (1.0 + O2 / ko))           # shape of the Rubisco-limited rate along Ci
    shape_j = 0.25 * dci / (ci + 2.0 * gamma_star)        # shape of the RuBP-limited rate along Ci
    src, dst = edges
    scale = max(float(np.ptp(a)), 1.0)
    expected = np.column_stack([a[dst] * shape_c[src] / shape_c[dst], a[dst] * shape_j[src] / shape_j[dst]])
    return np.clip((a[src][:, None] - expected) / scale, -clip, clip)


def curve_graphs(curves, standardizer, with_residuals=True):
    """PyTorch Geometric graphs, standardized with the statistics stored in the checkpoint."""
    from torch_geometric.data import Data
    out = []
    for c in curves:
        e = knn_edges(c["ci"], c["anet"])
        x = torch.tensor(np.column_stack([c["ci"], c["anet"]]), dtype=torch.float)
        g = Data(x=(x - standardizer["x_mean"]) / standardizer["x_std"],
                 edge_index=torch.tensor(e, dtype=torch.long), y=torch.tensor(c["y"], dtype=torch.long))
        if with_residuals:
            r = torch.tensor(edge_residuals(c, e), dtype=torch.float)
            g.edge_attr = (r - standardizer["e_mean"]) / standardizer["e_std"]
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# Sequence inputs
# ---------------------------------------------------------------------------
def curve_sequences(curves, feature_mean, feature_std):
    """Points sorted by Ci, standardized and zero-padded to the longest curve.

    Returns the input tensor (curves x points x 2), the lengths, and for each curve the original
    index of every sorted position, so that predictions can be put back in the curve's own order."""
    max_len = max(c["n"] for c in curves)
    X = np.zeros((len(curves), max_len, 2), np.float32)
    L = np.zeros(len(curves), np.int64)
    order = []
    for i, c in enumerate(curves):
        o = np.argsort(c["ci"], kind="stable")
        f = np.column_stack([c["ci"], c["anet"]])[o]
        X[i, :len(o)] = (f - np.asarray(feature_mean)) / np.asarray(feature_std)
        L[i] = len(o)
        order.append(o)
    return torch.tensor(X), torch.tensor(L), order
