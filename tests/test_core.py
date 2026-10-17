import numpy as np
import pytest
from scipy import stats

from statslab import distributions as d
from statslab import intervals as ci
from statslab import mle


def test_pdfs_match_scipy_and_integrate_to_one():
    x = np.linspace(-3, 3, 13)
    assert np.allclose(d.normal_pdf(x, 1, 2), stats.norm.pdf(x, 1, 2))
    assert np.allclose(d.normal_cdf(x, 1, 2), stats.norm.cdf(x, 1, 2))
    assert np.allclose(d.exponential_pdf(x, 1.5), stats.expon.pdf(x, scale=1 / 1.5))
    assert d.total_probability(d.normal_pdf, mu=0, sigma=0.1) == pytest.approx(1)
    assert d.total_probability(d.exponential_pdf, 0, np.inf, rate=3) == pytest.approx(1)


def test_density_can_exceed_one_but_probability_cannot():
    assert d.uniform_pdf(0.25, 0, 0.5) == 2
    assert d.interval_probability(d.uniform_pdf, 0, 0.5, a=0, b=0.5) == pytest.approx(1)


def test_pmfs_match_scipy_and_sum_to_one():
    assert d.binomial_pmf(3, 10, 0.3) == pytest.approx(stats.binom.pmf(3, 10, 0.3))
    assert d.poisson_pmf(4, 2.5) == pytest.approx(stats.poisson.pmf(4, 2.5))
    assert sum(d.binomial_pmf(k, 10, 0.3) for k in range(11)) == pytest.approx(1)


def test_intervals_match_references():
    x = np.random.default_rng(0).normal(size=30)
    lo, hi = stats.t.interval(0.95, 29, loc=x.mean(), scale=stats.sem(x))
    t = ci.t_interval(x)
    assert (t.lo, t.hi) == pytest.approx((lo, hi))
    cp = ci.clopper_pearson(3, 40)
    ref = stats.binomtest(3, 40).proportion_ci(method="exact")
    assert (cp.lo, cp.hi) == pytest.approx((ref.low, ref.high))
    w = ci.wilson_proportion(3, 40)
    ref = stats.binomtest(3, 40).proportion_ci(method="wilson")
    assert (w.lo, w.hi) == pytest.approx((ref.low, ref.high))


def test_wald_proportion_collapses_at_zero():
    assert ci.wald_proportion(0, 50).width == 0
    assert ci.wilson_proportion(0, 50).width > 0


def test_t_interval_covers_about_95_percent_on_normal_data():
    res = ci.coverage(lambda r: r.normal(0, 1, 15), ci.t_interval, 0.0, n_sims=2000,
                      rng=np.random.default_rng(1))
    assert 0.93 < res["coverage"] < 0.97


def test_numerical_mle_matches_closed_form_and_wald_se():
    x = np.random.default_rng(2).exponential(scale=0.5, size=400)
    nll = mle.neg_log_lik(lambda x, rate: stats.expon.logpdf(x, scale=1 / rate), x)
    res = mle.fit(nll, [1.0])
    rate_hat = mle.exponential_mle(x)["rate"]
    assert res.x[0] == pytest.approx(rate_hat, rel=1e-3)
    wald = mle.wald_ci(nll, res.x)
    se = rate_hat / np.sqrt(len(x))  # Fisher information for the exponential rate is n / rate^2
    assert wald.width == pytest.approx(2 * 1.959964 * se, rel=1e-2)
    prof = mle.profile_ci_1d(nll, res.x, bounds=(1e-6, 10 * rate_hat))
    assert prof.lo < rate_hat < prof.hi


def test_normal_mle_variance_divides_by_n():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert mle.normal_mle(x)["sigma"] ** 2 == pytest.approx(np.var(x, ddof=0))


def test_multi_parameter_profile_matches_t_interval_shape_for_normal_mean():
    # For a normal mean with sigma profiled out, the profile CI is close to the t interval at moderate n
    x = np.random.default_rng(3).normal(5, 2, 60)
    nll = mle.neg_log_lik(lambda x, mu, ls: stats.norm.logpdf(x, mu, np.exp(ls)), x)
    hat = mle.fit(nll, [0.0, 0.0]).x
    prof = mle.profile_ci(nll, hat, index=0, bounds=(hat[0] - 5, hat[0] + 5))
    t = ci.t_interval(x)
    assert prof.lo == pytest.approx(t.lo, abs=0.05) and prof.hi == pytest.approx(t.hi, abs=0.05)


def test_aki_b_value_recovers_truth_on_binned_magnitudes():
    from statslab.lessons.l6_earthquakes import b_value

    rng = np.random.default_rng(4)
    # continuous Gutenberg-Richter magnitudes above 4.95 with b = 1, then reported to one decimal
    m = np.round(4.95 + rng.exponential(1 / np.log(10), 20_000), 1)
    fit = b_value(m, 5.0)
    assert fit["b"] == pytest.approx(1.0, abs=0.03)
    assert fit["profile"][0] < 1.0 < fit["profile"][1]


def test_exact_proportion_coverage_matches_simulation():
    from statslab.lessons.l3_building import exact_proportion_coverage

    exact = exact_proportion_coverage(ci.wald_proportion, 50, 0.02)
    sim = ci.coverage(lambda r: r.binomial(50, 0.02), lambda k: ci.wald_proportion(k, 50), 0.02,
                      n_sims=20_000, rng=np.random.default_rng(5))["coverage"]
    assert sim == pytest.approx(exact, abs=0.01)
