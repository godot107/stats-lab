"""Lesson 5: intervals around an MLE: Wald (curvature), Wald on the log scale, profile likelihood,
bootstrap, and the exact answer where one exists. Scored by coverage and by *which side* they miss on.
"""
import numpy as np
from scipy import stats

from .. import config
from .. import mle
from ..intervals import Interval
from ..plots import plt, save

Z = stats.norm.ppf(0.975)


def score(intervals, truth):
    lo = np.array([c.lo for c in intervals])
    hi = np.array([c.hi for c in intervals])
    return {"coverage": float(np.mean((lo <= truth) & (truth <= hi))),
            "miss_low_(interval_below_truth)": float(np.mean(hi < truth)),
            "miss_high_(interval_above_truth)": float(np.mean(lo > truth)),
            "median_width": float(np.median(hi - lo))}


# ---- exponential rate -------------------------------------------------------------------
def exponential_intervals(x, rng, n_boot=999):
    n = len(x)
    nll = mle.neg_log_lik(lambda x, rate: stats.expon.logpdf(x, scale=1 / rate) if rate > 0 else np.full_like(x, -np.inf), x)
    rate = 1 / x.mean()
    se = rate / np.sqrt(n)  # from observed information n / rate^2
    boot = 1 / x[rng.integers(0, n, (n_boot, n))].mean(axis=1)
    s = x.sum()
    return {
        "wald": Interval(rate - Z * se, rate + Z * se),
        "wald_log_scale": Interval(rate * np.exp(-Z / np.sqrt(n)), rate * np.exp(Z / np.sqrt(n))),
        "profile_likelihood": mle.profile_ci_1d(nll, [rate], bounds=(1e-9 * rate, 50 * rate)),
        "bootstrap_percentile": Interval(*np.quantile(boot, [0.025, 0.975])),
        # 2 * rate * sum(x) ~ chi2(2n) exactly, so this one is the gold standard
        "exact_chi2": Interval(stats.chi2.ppf(0.025, 2 * n) / (2 * s), stats.chi2.ppf(0.975, 2 * n) / (2 * s)),
    }


def exponential_study(rng, sims=4000, rate=2.0):
    out = {}
    for n in (5, 10, 30, 100):
        runs = [exponential_intervals(rng.exponential(1 / rate, n), rng) for _ in range(sims)]
        out[n] = {m: score([r[m] for r in runs], rate) for m in runs[0]}
    return out


# ---- Poisson mean, small counts -----------------------------------------------------------
def poisson_intervals(k):
    n, total = len(k), int(k.sum())
    lam = total / n
    se = np.sqrt(lam / n)
    nll = mle.neg_log_lik(lambda k, L: stats.poisson.logpmf(k, L) if L > 0 else np.full(k.shape, -np.inf), k)
    prof = Interval(0.0, mle.profile_ci_1d(nll, [1e-12], bounds=(1e-12, 50 / n + 1)).hi) if total == 0 \
        else mle.profile_ci_1d(nll, [lam], bounds=(1e-9, 50 * lam + 50 / n))
    garwood = Interval(0.0 if total == 0 else stats.chi2.ppf(0.025, 2 * total) / (2 * n),
                       stats.chi2.ppf(0.975, 2 * total + 2) / (2 * n))
    return {"wald": Interval(lam - Z * se, lam + Z * se), "profile_likelihood": prof, "exact_garwood": garwood}


def poisson_study(rng, sims=4000):
    out = {}
    for lam, n in ((0.3, 10), (1.0, 10), (5.0, 10)):
        runs = [poisson_intervals(rng.poisson(lam, n)) for _ in range(sims)]
        out[f"lambda={lam},n={n}"] = {m: score([r[m] for r in runs], lam) for m in runs[0]}
    return out


def figure(rng, n=10, rate=2.0):
    x = rng.exponential(1 / rate, n)
    rates = np.linspace(0.3, 6, 400)
    ll = np.array([stats.expon.logpdf(x, scale=1 / r).sum() for r in rates])
    ll -= ll.max()
    hat = 1 / x.mean()
    se = hat / np.sqrt(n)
    quad = -0.5 * ((rates - hat) / se) ** 2
    cis = exponential_intervals(x, rng)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(rates, ll, label="log-likelihood (true shape)")
    ax.plot(rates, quad, "--", label="Wald's quadratic approximation")
    ax.axhline(-stats.chi2.ppf(0.95, 1) / 2, c="gray", ls=":", label="profile cut-off (-1.92)")
    for y, m in zip((-3.0, -3.4), ("wald", "profile_likelihood")):
        ax.plot([cis[m].lo, cis[m].hi], [y, y], lw=4, label=f"{m} CI")
    ax.axvline(rate, c="k", lw=1, label="true rate")
    ax.set(ylim=(-4, 0.3), xlabel="rate", ylabel="log L - max",
           title=f"Exponential rate, n={n}: the likelihood is skewed, Wald assumes it is symmetric")
    ax.legend(fontsize=8)
    return save(fig, "l5_profile_vs_wald")


def run():
    rng = config.rng(5)
    return {"exponential_rate_2": exponential_study(rng), "poisson_mean": poisson_study(rng), "figure": figure(rng)}
