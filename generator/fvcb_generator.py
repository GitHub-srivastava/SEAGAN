"""Synthetic C3 A-Ci curves with known limitation states (the generator of the study).

Each curve is computed from the FvCB model on a dense Ci grid (20-1500 ppm, about 9.9 ppm spacing),
the limitation state of every grid point is the process with the lowest rate (Ac, Aj or Ap), and
m points (8-15) are then selected from the grid. Gaussian noise with a standard deviation of 4% of
the curve-mean noise-free Anet is added to Anet only.

Parameter sets are proposed from a scrambled Sobol sequence within the ranges of Table 1 of the
paper and are kept only if
  * the dense curve contains all three limitation states and starts in the Rubisco-limited state,
    using only grid points with a positive noise-free Anet, and
  * the selected points contain the required states.
Two point-selection schemes are used, each for about half of the curves:
  * "uniform_bins": one point at random from each of m consecutive bins of (nearly) equal size
    along Ci; the selected points must contain Ac and Aj,
  * "random": m points at random without bins; the selected points must contain all three states.

Kinetic constants (Gamma*, Kc, Ko) and the temperature responses of Vcmax, J, TPU, Rd and gm follow
Sharkey et al. (2007), with parameter values from Harley et al. (1992) and Bernacchi et al.
(2001, 2002, 2003). As in the study, Cc is evaluated once from the initial estimate Anet = Ci/10
(Cc = Ci - (Ci/10)/gm) instead of being iterated to self-consistency.

Only numpy and scipy are needed. ``make_dataset.py`` writes the dataset of the study with this module.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import qmc

CLASSES = ("Ac", "Aj", "Ap")
P_ATM = 101.325          # kPa
O2 = 210.0               # mbar (210 mmol mol-1 at P_ATM)
R_KJ = 8.314 / 1000.0    # kJ mol-1 K-1
NOISE_PCT = 0.04         # noise SD = 4% of the curve-mean noise-free Anet

# Parameter ranges (Table 1 of the paper); JV is J25 / Vcmax25
DEFAULT_RANGES = {
    "Tleaf": (25.0, 35.0),
    "Vcmax25": (20.0, 150.0),
    "JV": (1.5, 2.5),
    "TPU25": (4.0, 25.0),
    "Rd25": (0.5, 5.0),
    "gm25": (0.05, 0.8),
}
PARAM_ORDER = ["Tleaf", "Vcmax25", "JV", "TPU25", "Rd25", "gm25"]

# Set points of the protocol curves, in measurement order (only those inside the curve's Ci range are used)
PROTOCOL_CI = [400, 300, 200, 100, 50, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]

# Composition of the dataset: share of curves with random points and all three states required
N_BINNED, N_RANDOM = 5564, 5011  # relative weights of the two schemes (~50% each); these values reproduce data/test_curves.csv


# ---------------------------------------------------------------------------
# FvCB model
# ---------------------------------------------------------------------------
def kinetics(tleaf, gamma_scale=1.0, kc_scale=1.0, ko_scale=1.0):
    """Gamma*, Kc (umol mol-1) and Ko (mmol mol-1) at leaf temperature tleaf (degC)."""
    tk = np.asarray(tleaf, dtype=float) + 273.15
    ko = 1000.0 / P_ATM * np.exp(12.3772 - 23720.0 / (R_KJ * 1000.0 * tk)) * ko_scale
    kc = 1000.0 / P_ATM * np.exp(35.9774 - 80990.0 / (R_KJ * 1000.0 * tk)) * kc_scale
    gs = 1000.0 / P_ATM * np.exp(11.187 - 24460.0 / (R_KJ * 1000.0 * tk)) * gamma_scale
    return gs, kc, ko


def temperature_adjusted(p) -> dict:
    """Vcmax, J, TPU, Rd and gm at leaf temperature from the parameters at 25 degC."""
    tk = float(p["Tleaf"]) + 273.15
    R = R_KJ
    gm = float(p["gm25"]) * math.exp(20.01 - 49600.0 / (R * 1000.0 * tk)) / (
        1.0 + math.exp((1400.0 * tk - 437400.0) / (R * 1000.0 * tk)))
    return {
        "Vcmax": float(p["Vcmax25"]) * math.exp(26.355 - 65.33 / (R * tk)),
        "J": float(p["J25"]) * math.exp(17.71 - 43.9 / (R * tk)),
        "TPU": float(p["TPU25"]) * math.exp(21.46 - 53100.0 / (R * 1000.0 * tk)) / (
            1.0 + math.exp((650.0 * tk - 201800.0) / (R * 1000.0 * tk))),
        "Rd": float(p["Rd25"]) * math.exp(18.7145 - 46.39 / (R * tk)),
        "gm": gm,
    }


def _rates_at_cc(cc, t, gs, kc, ko):
    """Gross Rubisco-, RuBP-regeneration- and TPU-limited rates (Wc, Wj, Wp) at Cc."""
    with np.errstate(divide="ignore", invalid="ignore"):
        wc = (1.0 - gs / cc) * (t["Vcmax"] * cc) / (cc + kc * (1.0 + O2 / ko))
        wj = (1.0 - gs / cc) * (t["J"] * cc) / (4.0 * cc + 8.0 * gs)
    wp = np.full_like(cc, 3.0 * t["TPU"])
    return wc, wj, wp


def limiting_rates(ci, p, kinetic_scales=(1.0, 1.0, 1.0), gm_mode="generator"):
    """Gross Wc, Wj, Wp at each Ci (noise-free) and Rd.

    gm_mode="generator": Cc = Ci - (Ci/10)/gm, the generator of the study (no iteration).
    gm_mode="physical": Cc solved by bisection so that Cc = Ci - Anet(Cc)/gm (used only as a
    distribution shift in the study).
    """
    ci = np.asarray(ci, float)
    t = temperature_adjusted(p)
    gs, kc, ko = kinetics(p["Tleaf"], *kinetic_scales)
    if gm_mode == "generator":
        cc = ci - (ci / 10.0) / t["gm"]
    elif gm_mode == "physical":
        lo = np.full_like(ci, -50.0)
        hi = ci.copy()
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            wc, wj, wp = _rates_at_cc(mid, t, gs, kc, ko)
            a = np.nanmin(np.vstack([wc, wj, wp]), axis=0) - t["Rd"]
            f = mid - ci + a / t["gm"]
            hi = np.where(f > 0, mid, hi)
            lo = np.where(f > 0, lo, mid)
        cc = 0.5 * (lo + hi)
    else:
        raise ValueError(gm_mode)
    wc, wj, wp = _rates_at_cc(cc, t, gs, kc, ko)
    return wc, wj, wp, t["Rd"]


def labels_from_rates(wc, wj, wp):
    """Limitation state of each point: 0 = Ac, 1 = Aj, 2 = Ap (the process with the lowest rate)."""
    wg = np.minimum(np.minimum(wc, wj), wp)
    ids = np.full(len(wg), -1, dtype=int)
    ids[np.isclose(wg, wc, rtol=1e-12, atol=1e-12)] = 0
    ids[np.isclose(wg, wj, rtol=1e-12, atol=1e-12)] = 1
    ids[np.isclose(wg, wp, rtol=1e-12, atol=1e-12)] = 2
    return ids


# ---------------------------------------------------------------------------
# Parameters, point selection, noise
# ---------------------------------------------------------------------------
def _sample_params(u, ranges=None):
    """Map a 6-D point u in [0, 1)^6 to one parameter set within the ranges."""
    r = dict(DEFAULT_RANGES)
    r.update(ranges or {})
    lo, hi = r["Tleaf"]
    tleaf = (hi - lo) * u[0] + lo
    lo, hi = r["Vcmax25"]
    v = (hi - lo) * u[1] + lo
    lo, hi = r["JV"]
    j = ((hi - lo) * u[2] + lo) * v
    lo, hi = r["TPU25"]
    tpu = (hi - lo) * u[3] + lo
    lo, hi = r["Rd25"]
    rd = (hi - lo) * u[4] + lo
    lo, hi = r["gm25"]
    gm = (hi - lo) * u[5] + lo
    return {"Vcmax25": v, "J25": j, "TPU25": tpu, "Rd25": rd, "gm25": gm, "Tleaf": tleaf}


def _sobol_stream(seed_seq, first_block_log2=14):
    """6-D scrambled Sobol points without end, drawn in blocks that keep the total a power of 2."""
    sob = qmc.Sobol(d=len(PARAM_ORDER), scramble=True, seed=np.random.default_rng(seed_seq))
    block = sob.random_base2(first_block_log2)
    while True:
        yield from block
        block = sob.random_base2(int(np.log2(sob.num_generated)))


def _select_points(rng, n_keep, required, sampling, ci_dense):
    """Indices of the selected grid points."""
    if sampling == "uniform_bins":           # one point per bin of (nearly) equal size along Ci
        bins = np.array_split(np.arange(n_keep), required)
        return np.sort(np.array([int(rng.choice(b)) for b in bins if len(b)], dtype=int))
    if sampling == "random":                 # random points without bins
        return np.sort(rng.choice(n_keep, size=required, replace=False))
    if sampling == "protocol":               # set points of PROTOCOL_CI with a 3% (SD) jitter
        targets = [t for t in PROTOCOL_CI if ci_dense[0] <= t <= ci_dense[n_keep - 1]]
        jitter = rng.normal(0, 0.03, len(targets)) * np.asarray(targets)
        idx = [int(np.argmin(np.abs(ci_dense[:n_keep] - (t + e)))) for t, e in zip(targets, jitter)]
        return np.asarray(idx, dtype=int)   # the repeated 400 ppm set point is kept
    raise ValueError(sampling)


def add_noise(anet_clean, rng, level=NOISE_PCT):
    """Gaussian noise with SD = level x the curve-mean noise-free Anet, the same for every point."""
    a = np.asarray(anet_clean, float)
    sd = level * abs(np.mean(a))
    if level == 0:
        return a.copy()
    return a + rng.normal(0, sd, len(a))


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
def generate_curves(n_curves, seed, ranges=None, ci_min=20.0, ci_max=1500.0, n_points=(8, 15),
                    sampling="uniform_bins", noise_level=NOISE_PCT, kinetic_scales=(1.0, 1.0, 1.0),
                    gm_mode="generator", required_selected_classes=(0, 1), anet_min=0.0,
                    start_class=0, curve_id_start=0, max_attempts=2_000_000, stats=None):
    """Generate n_curves noisy curves; the points of each curve are returned in random order.

    seed: int or numpy SeedSequence. required_selected_classes: states that must all appear among
    the selected points (0 = Ac, 1 = Aj, 2 = Ap). anet_min: grid points are kept only where the
    noise-free Anet exceeds it. start_class: the dense curve and the selected points must start
    (lowest Ci) in this state (None: no rule). stats: optional dict that counts the rejected draws.
    """
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    seq_rng, seq_sobol = ss.spawn(2)
    rng = np.random.default_rng(seq_rng)
    draw_u = _sobol_stream(seq_sobol).__next__
    need = set(required_selected_classes)
    n_dense = 100 if ci_max == 1000.0 else int(round(100 * (ci_max - ci_min) / 980.0))
    ci_dense = np.linspace(ci_min, ci_max, n_dense)
    curves, attempts = [], 0
    while len(curves) < n_curves:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"only {len(curves)} curves accepted after {max_attempts} draws")
        lo, hi = n_points
        required = int(rng.integers(lo, hi + 1))
        p = _sample_params(draw_u(), ranges)
        wc, wj, wp, rd = limiting_rates(ci_dense, p, kinetic_scales, gm_mode)
        wg = np.minimum(np.minimum(wc, wj), wp)
        bad = ~np.isfinite(wg)
        wg = np.where(bad, 0.0, wg)
        anet = wg - rd
        keep = anet > anet_min
        ids = labels_from_rates(np.where(bad, np.inf, wc), np.where(bad, np.inf, wj), wp)[keep]
        ci_k, a_k = ci_dense[keep], anet[keep]
        valid = ids >= 0
        ci_k, a_k, ids = ci_k[valid], a_k[valid], ids[valid]
        if len(np.unique(ids)) < 3 or len(ids) < required:
            _count(stats, "dense: fewer than 3 regimes or too few points")
            continue
        if start_class is not None and ids[0] != start_class:
            _count(stats, "dense: does not start in start_class")
            continue
        sel = _select_points(rng, len(ids), required, sampling, ci_k)
        if len(np.unique(ids[sel])) < 2:
            _count(stats, "sampled: fewer than min_selected_classes")
            continue
        if not need.issubset(ids[sel].tolist()):
            _count(stats, "sampled: missing a required class")
            continue
        if start_class is not None and ids[sel][np.argmin(ci_k[sel])] != start_class:
            _count(stats, "sampled: does not start in start_class")
            continue
        _count(stats, "accepted")
        clean = a_k[sel]
        noisy = add_noise(clean, rng, noise_level)
        perm = rng.permutation(len(sel))
        curves.append({
            "cid": curve_id_start + len(curves), "n": len(sel),
            "ci": ci_k[sel][perm], "anet": noisy[perm], "anet_clean": clean[perm],
            "y": ids[sel][perm], "tleaf": p["Tleaf"], "params": p,
        })
    return curves


def _count(stats, key):
    if stats is not None:
        stats[key] = stats.get(key, 0) + 1


def generate_like_paper(n_curves, seed, **kw):
    """Curves with the composition of the study: about half with binned points (Ac and Aj required)
    and half with random points (all three states required), mixed in random order."""
    f = N_RANDOM / (N_BINNED + N_RANDOM)
    n3 = int(round(f * n_curves))
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    s_pair, s_all3, s_mix = ss.spawn(3)
    start = kw.pop("curve_id_start", 0)
    a = generate_curves(n_curves - n3, seed=s_pair, required_selected_classes=(0, 1),
                        sampling="uniform_bins", curve_id_start=start, **kw)
    b = generate_curves(n3, seed=s_all3, required_selected_classes=(0, 1, 2),
                        sampling="random", curve_id_start=start + len(a), **kw)
    for c in a:
        c["selection"] = "bins, Ac+Aj required"
    for c in b:
        c["selection"] = "random, all three required"
    curves = a + b
    order = np.random.default_rng(s_mix).permutation(len(curves))
    return [curves[i] for i in order]


def protocol_order(curves, targets=None):
    """Put the points of protocol curves in measurement order (400, 300, 200, 100, 50, 400, 600, ...)."""
    targets = targets or PROTOCOL_CI
    out = []
    for c in curves:
        free, idx = list(range(c["n"])), []
        for t in targets:
            if not free:
                break
            j = min(free, key=lambda i: abs(c["ci"][i] - t) / t)
            if abs(c["ci"][j] - t) / t < 0.25:
                idx.append(j)
                free.remove(j)
        idx += sorted(free, key=lambda i: c["ci"][i])
        o = np.asarray(idx)
        out.append({**c, **{k: np.asarray(c[k])[o] for k in ("ci", "anet", "anet_clean", "y")}})
    return out
