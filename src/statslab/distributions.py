"""Probability distributions written from their formulas, so each can be checked against scipy.

A PMF gives P(X = k) for a discrete X. A PDF gives a *density*: probability per unit of x.
It can exceed 1 (Uniform(0, 0.5) has density 2), but it must integrate to 1.
"""
from math import comb, factorial

import numpy as np
from scipy import integrate, special


# ---- continuous: densities --------------------------------------------------------------
def normal_pdf(x, mu=0.0, sigma=1.0):
    z = (np.asarray(x, float) - mu) / sigma
    return np.exp(-0.5 * z**2) / (sigma * np.sqrt(2 * np.pi))


def normal_cdf(x, mu=0.0, sigma=1.0):
    return 0.5 * (1 + special.erf((np.asarray(x, float) - mu) / (sigma * np.sqrt(2))))


def exponential_pdf(x, rate=1.0):
    x = np.asarray(x, float)
    return np.where(x >= 0, rate * np.exp(-rate * np.clip(x, 0, None)), 0.0)


def exponential_cdf(x, rate=1.0):
    x = np.asarray(x, float)
    return np.where(x >= 0, 1 - np.exp(-rate * np.clip(x, 0, None)), 0.0)


def uniform_pdf(x, a=0.0, b=1.0):
    x = np.asarray(x, float)
    return np.where((x >= a) & (x <= b), 1.0 / (b - a), 0.0)


# ---- discrete: masses ---------------------------------------------------------------------
def binomial_pmf(k, n, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson_pmf(k, lam):
    return np.exp(-lam) * lam**k / factorial(k)


# ---- checks -------------------------------------------------------------------------------
def total_probability(pdf, lo=-np.inf, hi=np.inf, **params):
    """Area under a density; should be 1."""
    value, _ = integrate.quad(lambda x: float(pdf(x, **params)), lo, hi)
    return value


def interval_probability(pdf, lo, hi, **params):
    """P(lo < X < hi): for a density the probability is an area, never a single height."""
    value, _ = integrate.quad(lambda x: float(pdf(x, **params)), lo, hi)
    return value
