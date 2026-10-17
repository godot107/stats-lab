"""Maximum likelihood: choose the parameters that make the observed data most probable.

Closed forms where they exist, a generic numerical fitter otherwise, and three ways to put an
interval around an MLE (Wald from the curvature, profile likelihood, bootstrap).
"""
import numpy as np
from scipy import optimize, stats

from .intervals import Interval


# ---- closed forms -----------------------------------------------------------------------
def normal_mle(x):
    """mu_hat = mean; sigma2_hat divides by n (not n-1), so it is biased low in small samples."""
    x = np.asarray(x, float)
    return {"mu": x.mean(), "sigma": np.sqrt(np.mean((x - x.mean()) ** 2))}


def exponential_mle(x):
    return {"rate": 1.0 / np.mean(x)}


def poisson_mle(k):
    return {"lam": float(np.mean(k))}


def bernoulli_mle(y):
    return {"p": float(np.mean(y))}


# ---- numerical --------------------------------------------------------------------------
def neg_log_lik(logpdf, x, transform=None):
    """Build -sum log f(x | theta). `transform` maps unconstrained params to valid ones (e.g. exp)."""
    x = np.asarray(x)

    def f(theta):
        params = transform(theta) if transform else theta
        return -np.sum(logpdf(x, *params))

    return f


def fit(nll, theta0, method="Nelder-Mead"):
    res = optimize.minimize(nll, np.asarray(theta0, float), method=method)
    if not res.success:
        raise RuntimeError(f"MLE did not converge: {res.message}")
    return res


def observed_information(nll, theta_hat, eps=1e-4):
    """Numerical Hessian of the negative log-likelihood at the MLE (central differences)."""
    theta_hat = np.asarray(theta_hat, float)
    k = len(theta_hat)
    h = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * eps, np.eye(k)[j] * eps
            h[i, j] = (
                nll(theta_hat + ei + ej) - nll(theta_hat + ei - ej)
                - nll(theta_hat - ei + ej) + nll(theta_hat - ei - ej)
            ) / (4 * eps**2)
    return h


def wald_ci(nll, theta_hat, index=0, level=0.95):
    """theta_hat +/- z * se, with se from the inverse observed information."""
    cov = np.linalg.inv(observed_information(nll, theta_hat))
    se = np.sqrt(cov[index, index])
    z = stats.norm.ppf(0.5 + level / 2)
    return Interval(theta_hat[index] - z * se, theta_hat[index] + z * se)


def profile_ci_1d(nll, theta_hat, bounds, level=0.95):
    """For a one-parameter model: all theta with 2*(nll(theta) - nll(theta_hat)) <= chi2_1 quantile.

    `bounds` = (lo, hi) brackets the search and must lie inside the valid parameter range.
    Unlike Wald, the interval need not be symmetric, which matters for skewed likelihoods.
    """
    theta_hat = float(np.atleast_1d(theta_hat)[0])
    cut = stats.chi2.ppf(level, 1) / 2
    base = nll(np.array([theta_hat]))
    g = lambda t: nll(np.array([t])) - base - cut
    lo = optimize.brentq(g, bounds[0], theta_hat) if g(bounds[0]) > 0 else bounds[0]
    hi = optimize.brentq(g, theta_hat, bounds[1]) if g(bounds[1]) > 0 else bounds[1]
    return Interval(lo, hi)


def profile_ci(nll, theta_hat, index, bounds, level=0.95):
    """Profile-likelihood CI for one parameter of a multi-parameter model.

    For each candidate value of theta[index], re-maximize the likelihood over the other parameters;
    keep the values whose profile drops by less than chi2_1(level) / 2 from the peak.
    """
    theta_hat = np.asarray(theta_hat, float)
    others = [i for i in range(len(theta_hat)) if i != index]
    cut = stats.chi2.ppf(level, 1) / 2
    base = nll(theta_hat)
    start = {"x": theta_hat[others]}

    def profile(v):
        def inner(rest):
            t = theta_hat.copy()
            t[index], t[others] = v, rest
            return nll(t)
        res = optimize.minimize(inner, start["x"], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
        start["x"] = res.x
        return res.fun - base - cut

    v0 = theta_hat[index]
    lo = optimize.brentq(profile, bounds[0], v0) if profile(bounds[0]) > 0 else bounds[0]
    start["x"] = theta_hat[others]
    hi = optimize.brentq(profile, v0, bounds[1]) if profile(bounds[1]) > 0 else bounds[1]
    return Interval(lo, hi)
