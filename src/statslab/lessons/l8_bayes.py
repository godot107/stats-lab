"""Lesson 8: Bayesian credible intervals vs confidence intervals, on the same binomial data.

A 95% *confidence* interval: the procedure catches the fixed true p in 95% of repeated studies.
A 95% *credible* interval: given the prior and this data, p lies inside with 95% probability.

Different promises, so we score each one by both standards:
- frequentist coverage at a fixed true p (computed exactly, as in lesson 3);
- Bayesian coverage: draw p from the prior, then data, and ask how often the interval contains that p.

Priors for a success rate p, with posterior Beta(a + k, b + n - k):
- Jeffreys Beta(0.5, 0.5): the standard "uninformative" choice
- flat Beta(1, 1)
- informative Beta(2, 38): "about 5%, worth 40 observations", e.g. from past campaigns
"""
import numpy as np
from scipy import stats

from .. import config
from ..intervals import Interval, clopper_pearson, wilson_proportion
from ..plots import plt, save

PRIORS = {"jeffreys": (0.5, 0.5), "flat": (1.0, 1.0), "informative_5pct": (2.0, 38.0)}


def credible(k, n, a, b, level=0.95):
    """Equal-tailed credible interval; Jeffreys convention: 0 / 1 endpoints when k = 0 / n."""
    post = stats.beta(a + k, b + n - k)
    lo, hi = post.ppf([(1 - level) / 2, (1 + level) / 2])
    return Interval(0.0 if k == 0 else float(lo), 1.0 if k == n else float(hi))


def methods():
    out = {"wilson_(confidence)": wilson_proportion, "clopper_pearson_(confidence)": clopper_pearson}
    for name, (a, b) in PRIORS.items():
        out[f"credible_{name}"] = (lambda a, b: lambda k, n: credible(k, n, a, b))(a, b)
    return out


def frequentist_coverage(method, n, p):
    k = np.arange(n + 1)
    pmf = stats.binom.pmf(k, n, p)
    cis = [method(int(i), n) for i in k]
    hit = np.array([c.covers(p) for c in cis])
    width = np.array([c.width for c in cis])
    return float(pmf @ hit), float(pmf @ width)


def coverage_grid(n=50):
    ps = np.round(np.linspace(0.005, 0.3, 60), 4)
    out, curves = {}, {}
    for name, f in methods().items():
        cov = np.array([frequentist_coverage(f, n, p)[0] for p in ps])
        curves[name] = cov
        out[name] = {"mean_coverage_p_0.5%-30%": float(cov.mean()), "min_coverage": float(cov.min()),
                     "p_at_min": float(ps[cov.argmin()])}
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in ("wilson_(confidence)", "credible_jeffreys", "credible_informative_5pct"):  # flat ~ Wilson; CP above
        ax.plot(ps, curves[name], label=name, lw=1.5)
    ax.axhline(0.95, c="k", ls="--", lw=1)
    ax.set(xlabel="true rate p", ylabel="frequentist coverage (exact)", ylim=(0.0, 1.0),
           title=f"Promised 95%, judged as confidence procedures (n = {n})")
    ax.legend(fontsize=8)
    out["figure"] = save(fig, "l8_frequentist_coverage")
    return out


def informative_prior_at_fixed_p(n=50):
    """The informative prior is centred at 5%. Right prior: narrower and fine. Wrong prior: coverage collapses."""
    f = methods()
    rows = {}
    for p in (0.05, 0.10, 0.20):
        rows[p] = {name: dict(zip(("coverage", "expected_width"), frequentist_coverage(f[name], n, p)))
                   for name in ("wilson_(confidence)", "credible_jeffreys", "credible_informative_5pct")}
    return rows


def bayesian_coverage(rng, n=50, sims=20_000):
    """Average over the informative prior (p drawn from Beta(2, 38)): every credible interval built with the
    *matching* prior covers 95% by construction; confidence intervals are judged by the same yardstick."""
    a, b = PRIORS["informative_5pct"]
    p = rng.beta(a, b, sims)
    k = rng.binomial(n, p)
    out = {}
    for name, f in methods().items():
        cis = [f(int(ki), n) for ki in k]
        out[name] = {"coverage_with_p_drawn_from_prior": float(np.mean([c.covers(pi) for c, pi in zip(cis, p)])),
                     "mean_width": float(np.mean([c.width for c in cis]))}
    return out


def same_data_two_readings():
    """1 conversion in 50 visits (lessons 3 and fitcheck's example): what each interval lets you say."""
    k, n = 1, 50
    out = {name: [f(k, n).lo, f(k, n).hi] for name, f in methods().items()}
    a, b = PRIORS["jeffreys"]
    post = stats.beta(a + k, b + n - k)
    out["P(p < 5% | data), Jeffreys prior"] = float(post.cdf(0.05))
    out["P(p < 5% | data), informative prior"] = float(stats.beta(2 + k, 38 + n - k).cdf(0.05))
    return out


def run():
    rng = config.rng(8)
    return {"frequentist_coverage_n50": coverage_grid(), "informative_prior_fixed_p": informative_prior_at_fixed_p(),
            "bayesian_coverage_under_informative_prior": bayesian_coverage(rng), "one_dataset": same_data_two_readings()}
