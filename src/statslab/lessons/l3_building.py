"""Lesson 3: building intervals, and checking each one's coverage where its assumptions bend."""
import numpy as np
from scipy import stats

from .. import config
from ..intervals import (Interval, bootstrap_percentile, clopper_pearson, coverage, t_interval,
                         wald_proportion, wilson_proportion)
from ..plots import plt, save

PROPORTION_METHODS = {"wald": wald_proportion, "wilson": wilson_proportion, "clopper_pearson": clopper_pearson}


def z_with_estimated_sigma(rng):
    """Using z = 1.96 with the *sample* SD ignores the uncertainty in s; t widens to pay for it."""
    def z_plugin(x):
        h = 1.959964 * x.std(ddof=1) / np.sqrt(len(x))
        return Interval(x.mean() - h, x.mean() + h)

    return {n: {"z_plugin": coverage(lambda r: r.normal(0, 1, n), z_plugin, 0, 10_000, rng)["coverage"],
                "t": coverage(lambda r: r.normal(0, 1, n), t_interval, 0, 10_000, rng)["coverage"]}
            for n in (3, 5, 10, 30, 100)}


def exact_proportion_coverage(method, n, p):
    """Coverage computed exactly: sum P(K = k) over every k whose interval contains p."""
    k = np.arange(n + 1)
    pmf = stats.binom.pmf(k, n, p)
    return float(sum(pmf[i] for i in k if method(int(i), n).covers(p)))


def proportion_grid():
    ps = np.round(np.linspace(0.005, 0.5, 100), 4)
    out, curves = {}, {}
    for n in (20, 50, 100, 500):
        out[n] = {}
        for name, fn in PROPORTION_METHODS.items():
            cov = np.array([exact_proportion_coverage(fn, n, p) for p in ps])
            out[n][name] = {"mean_coverage": float(cov.mean()), "min_coverage": float(cov.min()),
                            "p_at_min": float(ps[cov.argmin()]), "share_of_p_below_93pct": float((cov < 0.93).mean())}
            if n == 50:
                curves[name] = cov
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, cov in curves.items():
        ax.plot(ps, cov, label=name, lw=1.3)
    ax.axhline(0.95, c="k", ls="--", lw=1)
    ax.set(ylim=(0.5, 1.0), xlabel="true proportion p", ylabel="exact coverage",
           title="Promised 95%: exact coverage of proportion intervals, n = 50")
    ax.legend()
    out["figure"] = save(fig, "l3_proportion_coverage")
    return out


def cox_lognormal(x, level=0.95):
    """Model-based CI for a lognormal mean exp(m + s^2/2), built on the log scale (Cox method).

    Right only if the data really are lognormal; it is the payoff of knowing the distribution.
    """
    y = np.log(x)
    n, m, s2 = len(y), y.mean(), y.var(ddof=1)
    se = np.sqrt(s2 / n + s2**2 / (2 * (n - 1)))
    z = stats.norm.ppf(0.5 + level / 2)
    return Interval(np.exp(m + s2 / 2 - z * se), np.exp(m + s2 / 2 + z * se))


def skewed_mean(rng, sims=1000):
    """Mean of lognormal(0, 1.5): t, bootstrap percentile and BCa all undercover; the model-based one doesn't."""
    truth = float(np.exp(1.5**2 / 2))
    out = {}
    for n in (10, 30, 100, 300):
        draw = lambda r: r.lognormal(0, 1.5, n)
        bca = lambda x: Interval(*stats.bootstrap((x,), np.mean, n_resamples=999, method="BCa",
                                                  random_state=rng).confidence_interval)
        out[n] = {"t": coverage(draw, t_interval, truth, sims, rng),
                  "bootstrap_percentile": coverage(draw, lambda x: bootstrap_percentile(x, n_boot=999, rng=rng),
                                                   truth, sims, rng),
                  "bootstrap_bca": coverage(draw, bca, truth, sims, rng),
                  "cox_lognormal_model": coverage(draw, cox_lognormal, truth, sims, rng)}
    return {"true_mean": truth, "by_n": out}


def two_groups(rng, sims=10_000):
    """Difference of means with unequal spreads and sizes: pooled-variance t vs Welch."""
    def make(equal_var):
        def ci(data):
            a, b = data
            r = stats.ttest_ind(a, b, equal_var=equal_var).confidence_interval(0.95)
            return Interval(r.low, r.high)
        return ci

    out = {}
    for label, (na, sa, nb, sb) in {"small_group_noisier": (10, 4.0, 40, 1.0),
                                    "small_group_quieter": (10, 1.0, 40, 4.0),
                                    "equal": (25, 2.0, 25, 2.0)}.items():
        draw = lambda r: (r.normal(0, sa, na), r.normal(0, sb, nb))
        out[label] = {"pooled": coverage(draw, make(True), 0.0, sims, rng),
                      "welch": coverage(draw, make(False), 0.0, sims, rng)}
    return out


def run():
    rng = config.rng(3)
    return {"z_vs_t_coverage": z_with_estimated_sigma(rng), "proportions_exact": proportion_grid(),
            "skewed_mean": skewed_mean(rng), "two_groups": two_groups(rng)}
