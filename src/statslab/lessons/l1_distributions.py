"""Lesson 1: PMF vs PDF, probability as area, CDF and quantiles, and the central limit theorem."""
import numpy as np
from scipy import stats

from .. import config
from .. import distributions as d
from ..plots import plt, save


def density_is_not_probability():
    return {
        "uniform_0_0.5_density": float(d.uniform_pdf(0.25, 0, 0.5)),
        "uniform_0_0.5_area": d.total_probability(d.uniform_pdf, 0, 0.5, a=0, b=0.5),
        "normal_sd0.1_peak_density": float(d.normal_pdf(0, 0, 0.1)),
        "normal_sd0.1_area": d.total_probability(d.normal_pdf, mu=0, sigma=0.1),
        # P(X = exactly 0) is zero; the probability of a small window shrinks with the window
        "P(|X|<eps) for N(0,1)": {
            str(eps): d.interval_probability(d.normal_pdf, -eps, eps) for eps in (0.1, 0.01, 0.001)
        },
        "2*eps*density(0) for eps=0.001": 2 * 0.001 * float(d.normal_pdf(0)),
    }


def histogram_vs_pdf(rng):
    """A density-scaled histogram of draws approaches the PDF as the sample grows."""
    out = {}
    edges = np.linspace(-4, 4, 41)
    mids = (edges[:-1] + edges[1:]) / 2
    for n in (100, 1_000, 100_000):
        h, _ = np.histogram(rng.normal(size=n), bins=edges, density=True)
        out[n] = float(np.max(np.abs(h - d.normal_pdf(mids))))
    return {"max_abs_gap_hist_vs_pdf": out}


def cdf_and_quantiles(rng):
    x = rng.exponential(scale=2.0, size=500)  # rate 0.5
    ks = stats.kstest(x, lambda t: d.exponential_cdf(t, rate=0.5))
    return {
        "Phi(1.96)": float(d.normal_cdf(1.96)),
        "quantile_0.975": float(stats.norm.ppf(0.975)),
        "P(-1<Z<1)": float(d.normal_cdf(1) - d.normal_cdf(-1)),
        "exp_rate0.5_median_formula_ln2/rate": float(np.log(2) / 0.5),
        "exp_rate0.5_sample_median_n500": float(np.median(x)),
        "exp_rate0.5_mean": 2.0,
        "ks_distance_ecdf_vs_cdf_n500": float(ks.statistic),
    }


def pmfs():
    k = np.arange(0, 16)
    binom_big = np.array([stats.binom.pmf(i, 1000, 0.003) for i in k])
    pois = np.array([d.poisson_pmf(int(i), 3.0) for i in k])
    return {
        "binom_10_0.3_sum": float(sum(d.binomial_pmf(i, 10, 0.3) for i in range(11))),
        "binom_10_0.3_P(X=3)": d.binomial_pmf(3, 10, 0.3),
        "poisson_approx_binom1000_0.003_total_variation": float(0.5 * np.abs(binom_big - pois).sum()),
    }


def clt(rng):
    """Sample means of a skewed distribution: skewness shrinks like 1/sqrt(n), so normal-based CIs improve."""
    out = {}
    for n in (1, 5, 30, 100):
        means = rng.lognormal(0, 1.5, size=(20_000, n)).mean(axis=1)
        out[n] = float(stats.skew(means))
    return {"skewness_of_mean_lognormal_sigma1.5": out}


def figures(rng):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    k = np.arange(0, 11)
    ax[0].bar(k, [d.binomial_pmf(i, 10, 0.3) for i in k], color="tab:blue")
    ax[0].set(title="PMF: Binomial(10, 0.3)\nbar height = probability", xlabel="k", ylabel="P(X = k)")
    x = np.linspace(-0.4, 0.9, 600)
    ax[1].plot(x, d.uniform_pdf(x, 0, 0.5), label="Uniform(0, 0.5)")
    ax[1].plot(x, d.normal_pdf(x, 0.5, 0.1), label="Normal(0.5, 0.1)")
    sel = (x > 0.4) & (x < 0.6)
    ax[1].fill_between(x[sel], d.normal_pdf(x[sel], 0.5, 0.1), alpha=0.3, color="tab:orange",
                       label=f"P(0.4<X<0.6) = {d.normal_cdf(0.6, .5, .1) - d.normal_cdf(0.4, .5, .1):.2f}")
    ax[1].set(title="PDF: height = density (can exceed 1)\narea = probability", xlabel="x", ylabel="density")
    ax[1].legend(fontsize=8)
    t = np.linspace(-3.5, 3.5, 400)
    ax[2].plot(t, d.normal_cdf(t))
    ax[2].axhline(0.975, ls=":", c="gray")
    ax[2].axvline(1.96, ls=":", c="gray")
    ax[2].set(title="CDF: P(X <= x)\n0.975 quantile = 1.96", xlabel="x", ylabel="P(X <= x)")
    paths = [save(fig, "l1_pmf_pdf_cdf")]

    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    for a, n in zip(ax, (1, 5, 30, 100)):
        means = rng.lognormal(0, 1.5, size=(20_000, n)).mean(axis=1)
        a.hist(np.clip(means, None, np.quantile(means, 0.99)), bins=60, density=True, color="tab:green")
        a.set(title=f"mean of n={n}", yticks=[])
    fig.suptitle("Central limit theorem: means of skewed (lognormal) data become bell-shaped slowly")
    paths.append(save(fig, "l1_clt"))
    return paths


def run():
    rng = config.rng(1)
    return {
        "density_is_not_probability": density_is_not_probability(),
        **histogram_vs_pdf(rng),
        "cdf_and_quantiles": cdf_and_quantiles(rng),
        "pmfs": pmfs(),
        **clt(rng),
        "figures": figures(rng),
    }
