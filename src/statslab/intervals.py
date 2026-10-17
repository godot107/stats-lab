"""Confidence intervals, and a coverage simulator that checks whether "95%" really means 95%.

A 95% CI is a *procedure*: if you repeated the study many times, about 95% of the intervals it
produces would contain the true value. Any single interval either contains it or it doesn't.
"""
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def covers(self, value) -> bool:
        return self.lo <= value <= self.hi

    @property
    def width(self) -> float:
        return self.hi - self.lo


def _z(level):
    return stats.norm.ppf(0.5 + level / 2)


# ---- means ------------------------------------------------------------------------------
def z_interval(x, sigma, level=0.95):
    """Known-sigma interval for a mean (textbook case; sigma is rarely known)."""
    x = np.asarray(x, float)
    half = _z(level) * sigma / np.sqrt(len(x))
    return Interval(x.mean() - half, x.mean() + half)


def t_interval(x, level=0.95):
    """Student-t interval for a mean with sigma estimated from the sample."""
    x = np.asarray(x, float)
    n = len(x)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return Interval(x.mean() - half, x.mean() + half)


# ---- proportions ------------------------------------------------------------------------
def wald_proportion(k, n, level=0.95):
    """p_hat +/- z*sqrt(p_hat(1-p_hat)/n). Collapses to zero width when k = 0 or k = n."""
    p = k / n
    half = _z(level) * np.sqrt(p * (1 - p) / n)
    return Interval(max(0.0, p - half), min(1.0, p + half))


def wilson_proportion(k, n, level=0.95):
    """Wilson score interval: inverts the score test, behaves near 0 and 1."""
    z = _z(level)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return Interval(centre - half, centre + half)


def clopper_pearson(k, n, level=0.95):
    """'Exact' interval from beta quantiles; guaranteed >= nominal coverage, so conservative."""
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return Interval(float(lo), float(hi))


# ---- bootstrap --------------------------------------------------------------------------
def bootstrap_percentile(x, statistic=np.mean, level=0.95, n_boot=2000, rng=None):
    """Resample the data with replacement, take the middle `level` of the statistic's values."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    reps = np.apply_along_axis(statistic, 1, x[idx])
    a = (1 - level) / 2
    return Interval(*np.quantile(reps, [a, 1 - a]))


# ---- coverage -------------------------------------------------------------------------
def coverage(draw, make_interval, truth, n_sims=2000, rng=None):
    """Fraction of simulated studies whose interval contains `truth`, plus mean width.

    draw(rng) -> one simulated dataset; make_interval(data) -> Interval.
    """
    rng = rng or np.random.default_rng()
    hits, widths = 0, []
    for _ in range(n_sims):
        ci = make_interval(draw(rng))
        hits += ci.covers(truth)
        widths.append(ci.width)
    return {"coverage": hits / n_sims, "mean_width": float(np.mean(widths)), "n_sims": n_sims}
