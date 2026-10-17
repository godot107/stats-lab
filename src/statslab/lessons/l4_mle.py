"""Lesson 4: maximum likelihood by grid, by formula and by optimizer; its bias, consistency and invariance."""
import numpy as np
from scipy import stats

from .. import config
from .. import mle
from ..plots import plt, save


def why_logs(rng):
    """The likelihood is a product of many densities; it underflows to 0, its log does not."""
    x = rng.normal(0, 1, 1000)
    return {"product_of_1000_densities": float(np.prod(stats.norm.pdf(x))),
            "sum_of_1000_log_densities": float(np.sum(stats.norm.logpdf(x)))}


def likelihood_surface(rng, n=20):
    """Normal(mu=10, sigma=3): grid search over (mu, sigma) lands on the closed form."""
    x = rng.normal(10, 3, n)
    mus, sigmas = np.linspace(7, 13, 241), np.linspace(1.5, 6, 181)
    M, S = np.meshgrid(mus, sigmas)
    ll = stats.norm.logpdf(x[:, None, None], M, S).sum(axis=0)
    i = np.unravel_index(ll.argmax(), ll.shape)
    closed = mle.normal_mle(x)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    cs = ax[0].contour(M, S, ll - ll.max(), levels=[-8, -4, -2, -1, -0.5], colors="tab:blue")
    ax[0].clabel(cs, fmt="%g", fontsize=8)
    ax[0].plot(closed["mu"], closed["sigma"], "r*", ms=12, label="MLE")
    ax[0].plot(10, 3, "kx", ms=9, label="truth")
    ax[0].set(xlabel="mu", ylabel="sigma", title=f"Log-likelihood surface (n={n}), drop from the peak")
    ax[0].legend()
    lam = np.linspace(0.2, 1.6, 300)
    for k, nn in ((5, 10), (50, 100)):
        y = np.random.default_rng(nn).poisson(0.5, nn)
        rel = np.exp([stats.poisson.logpmf(y, L).sum() for L in lam])
        ax[1].plot(lam, rel / rel.max(), label=f"Poisson, n={nn} (MLE = mean = {y.mean():.2f})")
    ax[1].set(xlabel="lambda", ylabel="likelihood / max", title="More data, sharper likelihood")
    ax[1].legend(fontsize=8)
    return {"grid_argmax": {"mu": float(M[i]), "sigma": float(S[i])},
            "closed_form": {k: float(v) for k, v in closed.items()},
            "figure": save(fig, "l4_likelihood")}


def numerical_vs_closed(rng):
    """Generic optimizer on -log L recovers the closed forms; gamma shape has no closed form."""
    out = {}
    x = rng.exponential(1 / 2.5, 300)
    nll = mle.neg_log_lik(lambda x, log_rate: stats.expon.logpdf(x, scale=np.exp(-log_rate)), x)
    out["exponential_rate"] = {"closed": mle.exponential_mle(x)["rate"], "numerical": float(np.exp(mle.fit(nll, [0.0]).x[0]))}
    k = rng.poisson(4.2, 300)
    nll = mle.neg_log_lik(lambda k, log_lam: stats.poisson.logpmf(k, np.exp(log_lam)), k)
    out["poisson_mean"] = {"closed": mle.poisson_mle(k)["lam"], "numerical": float(np.exp(mle.fit(nll, [0.0]).x[0]))}
    g = rng.gamma(2.0, 1.5, 500)
    nll = mle.neg_log_lik(lambda g, la, ls: stats.gamma.logpdf(g, np.exp(la), scale=np.exp(ls)), g)
    shape, scale = np.exp(mle.fit(nll, [0.0, 0.0]).x)
    a, _, sc = stats.gamma.fit(g, floc=0)
    out["gamma_shape_scale_truth_2_1.5"] = {"ours": [float(shape), float(scale)], "scipy_fit": [float(a), float(sc)]}
    return out


def least_squares_is_mle(rng):
    """With normal errors, maximizing the likelihood of a line = minimizing squared error."""
    x = rng.uniform(0, 10, 80)
    y = 1.5 + 0.8 * x + rng.normal(0, 2, 80)
    nll = mle.neg_log_lik(lambda y, b0, b1, ls: stats.norm.logpdf(y, b0 + b1 * x, np.exp(ls)), y)
    b0, b1, _ = mle.fit(nll, [0.0, 0.0, 0.0]).x
    slope, intercept = np.polyfit(x, y, 1)
    return {"mle": [float(b0), float(b1)], "least_squares": [float(intercept), float(slope)]}


def small_sample_bias(rng, sims=200_000):
    """MLEs are consistent, not always unbiased: sigma^2 is (n-1)/n too small; 1/mean overshoots a rate."""
    out = {}
    for n in (2, 5, 20, 100):
        x = rng.normal(0, 1, (sims, n))
        e = rng.exponential(1.0, (sims, n))
        out[n] = {"E[sigma2_mle]/sigma2": float(x.var(axis=1, ddof=0).mean()), "theory_(n-1)/n": (n - 1) / n,
                  "E[rate_mle]/rate": float((1 / e.mean(axis=1)).mean()) if n > 1 else None,
                  "theory_n/(n-1)": n / (n - 1)}
    return out


def consistency_and_fisher(rng, sims=20_000):
    """The spread of the MLE shrinks like 1/sqrt(n * I(theta)); Poisson I(lambda) = 1/lambda."""
    lam = 3.0
    return {n: {"sd_of_mle": float(rng.poisson(lam, (sims, n)).mean(axis=1).std()),
                "fisher_sd_sqrt(lam/n)": float(np.sqrt(lam / n))} for n in (5, 20, 100, 1000)}


def invariance(rng):
    """MLE of g(theta) is g(MLE): the exponential median ln2/rate needs no new fit."""
    x = rng.exponential(1 / 0.5, 400)
    rate = mle.exponential_mle(x)["rate"]
    return {"median_via_invariance_ln2/rate_hat": float(np.log(2) / rate), "true_median": float(np.log(2) / 0.5),
            "sample_median": float(np.median(x))}


def run():
    rng = config.rng(4)
    return {"why_logs": why_logs(rng), "surface": likelihood_surface(rng),
            "numerical_vs_closed": numerical_vs_closed(rng), "least_squares_is_mle": least_squares_is_mle(rng),
            "small_sample_bias": small_sample_bias(rng), "consistency": consistency_and_fisher(rng),
            "invariance": invariance(rng)}
