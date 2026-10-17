"""Lesson 2: what a 95% confidence interval does and does not promise.

Setting: a study measures n values from Normal(mu=100, sigma=15) and reports a t interval for mu.
"""
import numpy as np
from scipy import stats

from .. import config
from ..intervals import coverage, t_interval
from ..plots import plt, save

MU, SIGMA = 100.0, 15.0


def draw(n):
    return lambda r: r.normal(MU, SIGMA, n)


def forest(rng, n=30, studies=100):
    cis = [t_interval(draw(n)(rng)) for _ in range(studies)]
    hit = np.array([c.covers(MU) for c in cis])
    fig, ax = plt.subplots(figsize=(7, 8))
    for i, (c, h) in enumerate(zip(cis, hit)):
        ax.plot([c.lo, c.hi], [i, i], color="tab:blue" if h else "tab:red", lw=1.6)
    ax.axvline(MU, color="k", ls="--", lw=1)
    ax.set(title=f"100 studies, each with its own 95% interval\n{hit.sum()} contain the true mean (red = miss)",
           xlabel="interval for the mean", ylabel="study", yticks=[])
    return {"covered_of_100": int(hit.sum()), "figure": save(fig, "l2_forest")}


def long_run(rng):
    return {n: coverage(draw(n), t_interval, MU, n_sims=10_000, rng=rng) for n in (5, 30, 200)}


def misreading_contains_95pct_of_data(rng, n=30, sims=2000):
    """Myth: '95% of the data lies inside the CI'. The CI is about the mean, not individuals."""
    fr = []
    for _ in range(sims):
        x = draw(n)(rng)
        c = t_interval(x)
        fr.append(np.mean((x >= c.lo) & (x <= c.hi)))
    return {"mean_fraction_of_observations_inside_CI": float(np.mean(fr)),
            "prediction_interval_note": "a 95% *prediction* interval (mean +/- t*s*sqrt(1+1/n)) is what covers 95% of new values"}


def misreading_replication(rng, n=30, sims=20_000):
    """Myth: 'a repeat study's mean will land inside my CI 95% of the time'. It is about 83%."""
    hits = 0
    for _ in range(sims):
        c = t_interval(draw(n)(rng))
        hits += c.lo <= draw(n)(rng).mean() <= c.hi
    return {"P(replication mean inside original 95% CI)": hits / sims}


def misreading_overlap(rng, n=30, sims=20_000, shift=10.0):
    """Myth: 'overlapping CIs mean no significant difference'. Overlap can coexist with p < 0.05."""
    overlap_and_sig = sig = 0
    for _ in range(sims):
        a, b = draw(n)(rng), draw(n)(rng) + shift
        ca, cb = t_interval(a), t_interval(b)
        p = stats.ttest_ind(a, b).pvalue
        sig += p < 0.05
        overlap_and_sig += (p < 0.05) and (ca.hi >= cb.lo)
    return {"shift": shift, "P(p<0.05)": sig / sims,
            "share_of_significant_results_with_overlapping_CIs": overlap_and_sig / max(sig, 1)}


def misreading_this_interval(rng, n=30, studies=10_000):
    """Myth: 'there is a 95% chance mu is in [a, b]'. For any one computed interval, mu is in it or not.

    Shown by conditioning: keep only studies whose interval came out narrow (s below its 10th
    percentile). Their coverage is far from 95%, so '95%' can't be a property of each interval.
    """
    rows = []
    for _ in range(studies):
        x = draw(n)(rng)
        c = t_interval(x)
        rows.append((c.width, c.covers(MU)))
    w, h = map(np.array, zip(*rows))
    narrow, wide = w <= np.quantile(w, 0.1), w >= np.quantile(w, 0.9)
    return {"overall_coverage": float(h.mean()), "coverage_narrowest_10pct": float(h[narrow].mean()),
            "coverage_widest_10pct": float(h[wide].mean())}


def width_table():
    """Width = 2 * t * s / sqrt(n): 4x the data halves the width; more confidence costs width."""
    n_rows = {n: 2 * stats.t.ppf(0.975, n - 1) * SIGMA / np.sqrt(n) for n in (10, 40, 160, 640)}
    lvl_rows = {lvl: 2 * stats.t.ppf(0.5 + lvl / 2, 29) * SIGMA / np.sqrt(30) for lvl in (0.8, 0.9, 0.95, 0.99)}
    return {"width_by_n_at_95pct_sigma_known": n_rows, "width_by_level_at_n30_sigma_known": lvl_rows}


def run():
    rng = config.rng(2)
    return {
        "forest": forest(rng),
        "long_run_coverage": long_run(rng),
        "myth_95pct_of_data": misreading_contains_95pct_of_data(rng),
        "myth_replication": misreading_replication(rng),
        "myth_overlap": misreading_overlap(rng),
        "myth_this_interval": misreading_this_interval(rng),
        "width": width_table(),
    }
