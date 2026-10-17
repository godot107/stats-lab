"""Build notebooks/walkthrough.ipynb: a markdown explanation before each short code cell.

The notebook runs small live demonstrations and reads the full results that `python -m statslab all`
wrote to reports/ (the full simulations take a few minutes).

  PYTHONPATH=src python notebooks/build_walkthrough.py
  PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# stats-lab walkthrough: distributions, confidence intervals, maximum likelihood

Every claim here is **checked by simulation**: we generate data where we know the right answer, apply
a method many times, and count how often it gets it right. The last section applies the same tools to
20 years of real earthquakes.

The full simulations were run with `python -m statslab all`; this notebook shows small live versions
and reads the full results from `reports/`."""),
    code("""import json
from pathlib import Path

import numpy as np
from IPython.display import Image, display

from statslab import distributions as d, intervals as ci, mle

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R = {p.stem: json.loads(p.read_text()) for p in (ROOT / "reports/results").glob("*.json")}
fig = lambda name: display(Image(filename=str(ROOT / "reports/figures" / f"{name}.png")))
rng = np.random.default_rng(0)"""),

    # ---- lesson 1
    md("""## 1. Probability distributions

- A **probability mass function (PMF)** is for things you count. Each bar is a probability, and the bars add up to 1.
- A **probability density function (PDF)** is for things you measure. The height is a *density*
  (probability per unit of x), and only the **area** under the curve is a probability.
- The **cumulative distribution function (CDF)** gives P(X ≤ x). Its inverse, the *quantile*, is where
  numbers like 1.96 come from."""),
    code("fig('l1_pmf_pdf_cdf')"),
    md("""A density can be bigger than 1. Uniform(0, 0.5) has height 2, but its area is still exactly 1.
The chance of hitting one exact value is 0. A small window around it has probability ≈ width × height."""),
    code("""print('height of Uniform(0, 0.5):', d.uniform_pdf(0.25, 0, 0.5))
print('area under it            :', round(d.total_probability(d.uniform_pdf, 0, 0.5, a=0, b=0.5), 6))
for eps in (0.1, 0.01, 0.001):
    print(f'P(|Z| < {eps}) = {d.interval_probability(d.normal_pdf, -eps, eps):.6f}')"""),
    md("""**Central limit theorem.** Averages of skewed data become bell-shaped, but *slowly* when the data
are very skewed. That is why the bell-curve-based intervals in section 3 struggle with skewed data."""),
    code("fig('l1_clt')\nR['distributions']['skewness_of_mean_lognormal_sigma1.5']"),

    # ---- lesson 2
    md("""## 2. What a 95% confidence interval promises

A 95% confidence interval is a promise about the **method**: repeat the study many times and about
95% of the intervals it produces will contain the true value. Below, 100 simulated studies each
measure 30 values from a population whose true mean is 100."""),
    code("fig('l2_forest')"),
    md("Live check with 2,000 studies:"),
    code("ci.coverage(lambda r: r.normal(100, 15, 30), ci.t_interval, 100, n_sims=2000, rng=rng)"),
    md("""### Four common misreadings, each measured

| Myth | Reality (simulated) |
|---|---|
| "95% of the data are inside the interval" | The interval is about the *mean*. It holds only about 29% of the individual values. |
| "A repeat study's mean will land inside it 95% of the time" | About 84%. Both studies have noise. |
| "Overlapping intervals mean no real difference" | Nearly half of the significant differences had overlapping intervals. |
| "There's a 95% chance the truth is in *this* interval" | Narrow intervals (unlucky small spread) cover only ~89%, wide ones ~98.5%. 95% is an average over intervals, not a property of each one. |"""),
    code("""r = R['interpreting']
{k: r[k] for k in ('myth_95pct_of_data', 'myth_replication', 'myth_overlap', 'myth_this_interval')}"""),
    md("Width shrinks with the square root of the sample size: **4× the data halves the width**. Asking for more confidence makes it wider."),
    code("R['interpreting']['width']"),

    # ---- lesson 3
    md("""## 3. Building intervals, and where they break

**z vs t.** If you plug the sample's spread into the z formula (1.96), small samples cover far less than 95%.
The t distribution widens the interval to pay for not knowing the true spread."""),
    code("R['building']['z_vs_t_coverage']"),
    md("""**Percentages (proportions).** The textbook *Wald* interval, p̂ ± 1.96·√(p̂(1−p̂)/n), fails badly
for rare events. When no events are seen (0 out of 50) it has zero width. Coverage here is computed
**exactly** by summing over every possible count, so there is no simulation noise. *Wilson* is the
practical choice. *Clopper-Pearson* never drops below 95% but is wider."""),
    code("fig('l3_proportion_coverage')"),
    code("""p = ci.wald_proportion(0, 50), ci.wilson_proportion(0, 50), ci.clopper_pearson(0, 50)
print('0 events in 50 trials ->', [(round(i.lo, 3), round(i.hi, 3)) for i in p])"""),
    md("""**Skewed data.** For the mean of very skewed (lognormal) data, the t interval and both bootstrap versions
cover only 67-91%, even with 300 values. Bootstrapping is not a cure. What works is **using what you know
about the shape**: a model-based interval built on the log scale reaches about 94% at n = 300."""),
    code("""{n: {m: v['coverage'] for m, v in row.items()} for n, row in R['building']['skewed_mean']['by_n'].items()}"""),
    md("""**Two groups with different spreads.** The classic pooled-variance t interval assumes both groups are
equally noisy. When the smaller group is noisier it covers 70%; Welch's version stays at 95%. Use Welch by default."""),
    code("""{k: {m: v['coverage'] for m, v in row.items()} for k, row in R['building']['two_groups'].items()}"""),

    # ---- lesson 4
    md("""## 4. Maximum likelihood

The **likelihood** of a parameter value is how probable the observed data would be if that value were true.
**Maximum likelihood** picks the value that makes the data most probable. We work with the *log*-likelihood,
because multiplying 1,000 small densities underflows to zero."""),
    code("""x = rng.normal(0, 1, 1000)
from scipy import stats
print(np.prod(stats.norm.pdf(x)), np.sum(stats.norm.logpdf(x)))"""),
    code("fig('l4_likelihood')"),
    md("""A general-purpose optimizer on −log L recovers the textbook formulas, and fits models that have none,
such as the gamma shape. With normal errors, maximum likelihood for a straight line *is* least squares."""),
    code("""e = rng.exponential(1 / 2.5, 300)
nll = mle.neg_log_lik(lambda e, log_rate: stats.expon.logpdf(e, scale=np.exp(-log_rate)), e)
print('formula 1/mean:', mle.exponential_mle(e)['rate'], ' optimizer:', np.exp(mle.fit(nll, [0.0]).x[0]))
R['mle']['numerical_vs_closed']['gamma_shape_scale_truth_2_1.5'], R['mle']['least_squares_is_mle']"""),
    md("""**Maximum likelihood can be biased in small samples.** The variance estimate divides by n rather than n − 1,
so on average it comes out (n − 1)/n too small. The estimated rate of an exponential comes out n/(n − 1) too large.
Both biases vanish as n grows (consistency). The spread of the estimate matches the Fisher-information
formula √(λ/n)."""),
    code("R['mle']['small_sample_bias'], R['mle']['consistency']"),

    # ---- lesson 5
    md("""## 5. Error bars on a maximum-likelihood estimate

Three general ways:
- **Wald:** estimate ± 1.96 × standard error from the curvature at the peak. It assumes the log-likelihood is a symmetric parabola.
- **Profile likelihood:** keep every value whose log-likelihood is within 1.92 of the peak. It follows the true shape.
- **Bootstrap:** refit on resampled data.

Below, the exponential rate with 10 observations: the true log-likelihood is lopsided, and Wald's parabola is not."""),
    code("fig('l5_profile_vs_wald')"),
    md("""Scored on 4,000 simulated studies, with *which side* each method misses on. A good 95% interval misses about
2.5% on each side. The bootstrap is the **worst** method at small n. Wald's total looks fine but all its misses
are on one side. Profile likelihood is close to the exact answer."""),
    code("""import pandas as pd
rows = {(n, m): v for n, row in R['mle_uncertainty']['exponential_rate_2'].items() for m, v in row.items()}
pd.DataFrame(rows).T.round(3)"""),
    md("For rare counts (Poisson with mean 0.3, 10 observations), Wald covers about 80%:"),
    code("""pd.DataFrame({(k, m): v for k, row in R['mle_uncertainty']['poisson_mean'].items() for m, v in row.items()}).T.round(3)"""),

    # ---- lesson 6
    md("""## 6. Capstone: 20 years of earthquakes (USGS, magnitude 5+, 2005-2024)

**Magnitudes.** The Gutenberg-Richter law says each step up in magnitude is about 10× rarer. Equivalently,
magnitudes above a threshold follow an exponential distribution, whose maximum-likelihood fit is the
Aki-Utsu *b-value*."""),
    code("fig('l6_gutenberg_richter')"),
    md("""The key lesson: the **confidence interval on b is about ±0.01–0.04**, yet reasonable analysis choices move b
from 0.86 to 1.13. Those choices are the cut-off magnitude and whether to mix magnitude scales. A confidence
interval measures only *sampling* noise. It says nothing about whether the model or data choices are right.
Below the cut-off the catalog is incomplete, and the older `mb` scale saturates, so the stable region (≥ 5.5)
is the one to trust: b ≈ 1.0."""),
    code("""pd.DataFrame({(t, mc): {'n': v['n'], 'b': v['b'], 'profile_lo': v['profile'][0], 'profile_hi': v['profile'][1]}
              for t, row in R['earthquakes']['b_value'].items() for mc, v in row.items()}).T.round(3)"""),
    md("""**From b to a forecast.** By the invariance property, the maximum-likelihood estimate of the M8+ rate is the formula
applied to the fitted b. The forecast is about 28 M8+ quakes in 20 years; 22 happened. That's well within Poisson
luck (P ≤ 22 is 0.15)."""),
    code("R['earthquakes']['m8_forecast']"),
    md("""**Waiting times between M6.5+ quakes.** If quakes arrived completely at random, the gaps would be exponential.
In fact 21% of gaps are under a day, against 12% for random arrivals, because aftershocks cluster. Gamma and
Weibull fits beat the exponential by a wide margin on AIC. The Weibull shape interval (0.70–0.78) excludes 1,
the value for random arrivals."""),
    code("fig('l6_waiting_times')"),
    code("""w = R['earthquakes']['waiting_times']
{k: {'aic': v['aic'], 'delta_aic': v['delta_aic'], **v['params']} for k, v in w['fits'].items()}, w['fits']['weibull']['shape_profile_ci']"""),
    md("""**Monthly counts.** A Poisson model assumes the variance equals the mean. Here the variance is 3.2× the mean,
again from clustering. The negative binomial fits far better, and its interval for the monthly rate is
1.55× wider. The Poisson interval was falsely precise."""),
    code("R['earthquakes']['monthly_counts']"),
    md("""**Removing aftershocks (declustering).** Gardner and Knopoff's windows let each quake claim the smaller ones that
follow it within a magnitude-dependent time and distance. Half the M5+ events go. What's left is much closer to
random arrivals, but not all the way: the Weibull shape is still below 1 and monthly counts still vary 1.45× more
than Poisson. The windows were tuned for California, and this catalog only goes down to M5."""),
    code("""dc = R['earthquakes']['declustered']
fig('l6_waiting_times_declustered')
{k: dc[k] for k in ('events_kept', 'share_removed_as_aftershocks', 'weibull_shape_ci_includes_1')}, dc['waiting_times']['fits']['weibull']['shape_profile_ci'], dc['monthly_counts']['dispersion_index_var/mean']"""),

    # ---- lesson 7
    md("""## 7. An interval for a ratio: vaccine efficacy and the delta method

Efficacy = 1 − (risk in vaccinated ÷ risk in unvaccinated). The *delta method* turns the uncertainty in each risk into
uncertainty in the ratio, using a straight-line approximation. On the raw scale that approximation is poor when the
treated arm has only a few cases. On the log scale it works. Coverage is again computed exactly."""),
    code("fig('l7_efficacy_coverage')"),
    md("""With 95% efficacy, the raw-scale interval misses on the "too good" side 7.3% of the time and on the other side 0.5%:
it systematically **overstates efficacy**. The log-scale and conditional-exact intervals miss about evenly."""),
    code("""pd.DataFrame(R['ratio']['scenarios']['vaccine_95pct_efficacy']).T.drop(columns='P(zero treated events)').round(3)"""),
    md("""On the Pfizer/BioNTech trial numbers Facure quotes (8 vs 162 cases, about 18,200 per arm; reported 95% efficacy,
interval 90.3–97.6%), the log-scale interval reproduces the reported one. The raw-scale interval pushes the top end up."""),
    code("R['ratio']['facure_pfizer_example']"),

    # ---- lesson 8
    md("""## 8. Bayesian credible intervals vs confidence intervals

A **confidence** interval promises that the *procedure* catches the fixed truth 95% of the time. A **credible**
interval says: given the prior and this data, there's a 95% probability the value is inside. We judge both by both
standards.

As a confidence procedure, the "uninformative" Jeffreys prior performs as well as Wilson. A prior centred on 5%
("past campaigns ran about 5%") is excellent when that's true, and collapses when it isn't."""),
    code("fig('l8_frequentist_coverage')"),
    code("""pd.DataFrame({p: {m: v['coverage'] for m, v in row.items()} for p, row in R['bayes']['informative_prior_fixed_p'].items()}).round(3)"""),
    md("""Judged the Bayesian way (rates drawn from that same prior), the informative interval keeps its 95% and is the
narrowest of all. The yardstick decides the verdict. And only the Bayesian reading lets you say things like
"84% probability the rate is below 5%" about 1 conversion in 50 visits."""),
    code("""pd.DataFrame(R['bayes']['bayesian_coverage_under_informative_prior']).T.round(3), R['bayes']['one_dataset']"""),

    md("""## Takeaways

1. A density is not a probability; areas are.
2. "95%" describes the method's long-run hit rate, not any one interval.
3. Check coverage before trusting an interval: Wald for proportions and the bootstrap at small n both fall short.
4. Maximum likelihood is the general recipe for fitting; profile-likelihood intervals respect its shape.
5. Intervals measure sampling noise only. Model choices (thresholds, independence, distribution) can matter far more.
6. For a ratio, build the interval on the log scale; the raw-scale delta method overstates large effects.
7. A credible interval is only as good as its prior: with a vague prior it behaves like a good confidence interval."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("walkthrough.ipynb"))
