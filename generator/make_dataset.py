"""Write the synthetic dataset of the study as CSV files.

    python generator/make_dataset.py --out generated                 # 20,000 curves, Train/Val/Test
    python generator/make_dataset.py --out generated --protocol      # also the 1,000 protocol curves

With the default settings (seed 2026) the script reproduces the curves of the study: 2,500 curves
for each length of 8-15 points, split 60/20/20 into training, validation, and test curves,
stratified by curve length and point-selection scheme. Its test curves are those of
data/test_curves.csv. The protocol curves (seed 4021) are the 1,000 curves sampled at the set points
of a 400 -> 50 -> 400 -> 1500 ppm protocol, in measurement order.

Files written to --out:
  train_curves.csv, val_curves.csv, test_curves.csv   one row per point, in the format read by
                                                      seagan_eval.load_curves (plus the noise-free
                                                      rate Anet_clean_umol_m2_s)
  train_parameters.csv, ...                           the parameters of every curve at 25 degC,
                                                      Tleaf, and the point-selection scheme
  protocol_curves.csv, protocol_parameters.csv        with --protocol
  settings.json                                       settings and counts of accepted/rejected draws
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import SEAGAN_release.data.fvcb_generator as G  # noqa: E402

LENGTHS = list(range(8, 16))
SPLITS = ("Train", "Val", "Test")
PARAM_COLS = ["Vcmax25", "J25", "TPU25", "Rd25", "gm25", "Tleaf"]


def split_curves(curves, fractions, rng):
    """Split stratified by (length, selection scheme): each stratum is shuffled and cut."""
    groups = collections.defaultdict(list)
    for c in curves:
        groups[(c["n"], c["selection"])].append(c)
    out = {s: [] for s in SPLITS}
    for key in sorted(groups):
        g = groups[key]
        idx = rng.permutation(len(g))
        n_tr = int(round(fractions[0] * len(g)))
        n_va = int(round(fractions[1] * len(g)))
        for i, k in enumerate(idx):
            s = "Train" if i < n_tr else "Val" if i < n_tr + n_va else "Test"
            out[s].append(g[k])
    return out


def write(curves, out, name):
    """Points table (one row per point, in the stored order of the points) and parameter table."""
    rows, pars = [], []
    for c in sorted(curves, key=lambda c: (c["n"], c["cid"])):
        for j in range(c["n"]):
            rows.append((c["cid"], c["n"], j, float(c["ci"][j]), float(c["anet"][j]), float(c["tleaf"]),
                         G.CLASSES[int(c["y"][j])], float(c["anet_clean"][j])))
        pars.append((c["cid"], c["n"], *[float(c["params"][k]) for k in PARAM_COLS], c.get("selection", "")))
    pd.DataFrame(rows, columns=["curve_id", "n_points", "point", "Ci_ppm", "Anet_umol_m2_s", "Tleaf_C",
                                "label", "Anet_clean_umol_m2_s"]).to_csv(out / f"{name}_curves.csv", index=False)
    pd.DataFrame(pars, columns=["curve_id", "n_points", *PARAM_COLS, "selection"]).to_csv(
        out / f"{name}_parameters.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="generated", help="output folder")
    ap.add_argument("--n-total", type=int, default=20000, help="number of curves (divisible by 8)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.6, 0.2, 0.2), help="train, val, test")
    ap.add_argument("--protocol", action="store_true", help="also write the 1,000 protocol curves")
    ap.add_argument("--protocol-seed", type=int, default=4021)
    a = ap.parse_args()
    if a.n_total % len(LENGTHS):
        raise SystemExit(f"--n-total must be divisible by {len(LENGTHS)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_per = a.n_total // len(LENGTHS)
    len_ss, split_ss = np.random.SeedSequence(a.seed).spawn(2)
    seeds = dict(zip(LENGTHS, len_ss.spawn(len(LENGTHS))))

    t0, stats, curves = time.perf_counter(), {}, []
    for i, n in enumerate(LENGTHS):
        cs = G.generate_like_paper(n_curves=n_per, seed=seeds[n], n_points=(n, n), ci_max=1500.0,
                                   curve_id_start=i * n_per, anet_min=0.0, start_class=0, stats=stats)
        curves += cs
        print(f"  {n:2d} points: {len(cs)} curves ({time.perf_counter() - t0:.0f} s)", flush=True)
    parts = split_curves(curves, a.fractions, np.random.default_rng(split_ss))
    for s in SPLITS:
        write(parts[s], out, s.lower())
        print(f"  wrote {s.lower()}_curves.csv: {len(parts[s])} curves", flush=True)

    settings = {"seed": a.seed, "n_total": a.n_total, "curves_per_length": n_per, "lengths": LENGTHS,
                "split_fractions": dict(zip(SPLITS, a.fractions)), "ci_grid_ppm": [20.0, 1500.0],
                "parameter_ranges": G.DEFAULT_RANGES, "noise": "Gaussian, SD = 4% of the curve-mean noise-free Anet",
                "draws_by_outcome": stats, "curves": {s: len(parts[s]) for s in SPLITS}}
    if a.protocol:
        proto = G.generate_curves(1000, seed=a.protocol_seed, sampling="protocol", ci_min=20.0, ci_max=1500.0,
                                  anet_min=0.0, start_class=0, required_selected_classes=(0, 1),
                                  curve_id_start=900000)
        proto = G.protocol_order(proto)
        for c in proto:
            c["selection"] = "protocol"
        write(proto, out, "protocol")
        settings["protocol"] = {"seed": a.protocol_seed, "curves": len(proto), "set_points_ppm": G.PROTOCOL_CI}
        print(f"  wrote protocol_curves.csv: {len(proto)} curves", flush=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"done in {time.perf_counter() - t0:.0f} s -> {out.resolve()}")


if __name__ == "__main__":
    main()
