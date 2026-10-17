# stats-lab: what a "95% confidence interval" really promises

Three ideas sit under almost every data analysis:

- **Probability distributions** describe how likely each outcome is. For counts (how many customers
  arrive) there is a *probability mass function*, which gives the chance of each exact value. For
  measurements (how long they wait) there is a *probability density function*: a curve where the
  **area** over a range is the probability.
- **Confidence intervals** put error bars around an estimate. A "95% interval" is a promise about the
  *method*: if the study were repeated many times, about 95% of the intervals would contain the true value.
- **Maximum likelihood** is the most common way to fit a model. It picks the parameter values under which
  the data you actually saw would have been most probable.

This project tests those promises. It simulates data where the right answer is known, applies each
method thousands of times, and counts how often it gets that answer right. The capstone then uses the
same tools on 20 years of real earthquakes.

Start with [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) (executed, with figures) or
[`blog.md`](blog.md) (the story in plain language).

## Results

### Intervals that promise 95%, and how often they actually deliver

| Situation | Method | Actually covered |
|---|---|---|
| Mean of 5 bell-curve values, true spread unknown | z formula with the sample spread | 87.9% |
| | t interval | 95.0% |
| Rare event (2%) in 50 trials (exact calculation) | Wald (the usual textbook formula) | 63.5% |
| | Wilson / Clopper-Pearson | 92.2% / 98.2% |
| Average over all rates 0.5%-50%, n = 20 | Wald / Wilson / Clopper-Pearson (exact calculation) | 85.1% / 95.3% / 97.7% |
| Mean of 300 very skewed values | t / bootstrap / bootstrap BCa | 89.6% / 87.7% / 90.6% |
| | model-based (log scale) | 94.4% |
| Two groups, small group noisier | classic pooled t | 70.3% |
| | Welch t | 95.0% |
| Exponential rate from 5 values | bootstrap | 79.2% |
| | profile likelihood | 94.8% |
| Poisson mean 0.3, 10 values | Wald | 80.5% |
| | profile likelihood | 91.3% |

### Four misreadings of a confidence interval, measured

- "95% of the data are inside it": only **29%** are. The interval is about the mean, not about individual values.
- "A repeat study's mean will land inside it 95% of the time": **84%**.
- "Overlapping intervals mean no real difference": **46%** of the significant differences had overlapping intervals.
- "95% chance the truth is in *this* interval": intervals that came out narrow covered **89%**, wide ones **98.5%**.
  95% is an average over the method's intervals, not a property of any single one.

### Maximum likelihood

- A general optimizer reproduces every textbook formula. With normal errors, maximum likelihood for a line
  equals least squares.
- It can be biased in small samples: the variance estimate averages **0.80** of the truth at n = 5, the
  exponential rate **1.25×**. Both biases disappear as n grows.
- Profile-likelihood intervals follow the real, lopsided shape of the likelihood. Wald intervals assume
  it is symmetric, so all their misses fall on one side.

### Capstone: 37,146 earthquakes of magnitude 5+ (USGS, 2005-2024)

- **Gutenberg-Richter b-value** (each magnitude step is about 10^b times rarer): b ≈ **1.00-1.03**
  above magnitude 5.5. Its 95% interval is about ±0.02, but analysis choices (cut-off, mixing magnitude
  scales) move b from **0.86 to 1.13**. Confidence intervals measure sampling noise only.
- **Forecast:** about 28 magnitude-8+ quakes per 20 years. 22 occurred, well within chance (P = 0.15).
- **Clustering:** 21% of gaps between M6.5+ quakes are under a day, against 12% if quakes arrived at
  random. The Weibull shape is 0.70-0.78 (random arrivals would be 1). Monthly counts vary **3.2×**
  more than a Poisson model allows, so the honest interval on the monthly rate is **1.55×** wider.
- **Removing aftershocks** (Gardner-Knopoff windows) takes out half the M5+ events. What remains is much closer to
  random arrivals but not all the way: 13% of gaps under a day vs 10% expected, Weibull shape 0.81-0.91, counts 1.45×
  more variable than Poisson. The textbook windows don't remove all the clustering in a global M5+ catalog.

### An interval for a ratio: vaccine efficacy

Efficacy = 1 − (risk if vaccinated ÷ risk if not). With 95% efficacy and 20,000 people per arm, the vaccinated arm
has only about 8 cases, and the method matters (exact coverage):

| Method | Covered | Misses claiming *more* efficacy | Misses claiming *less* |
|---|---|---|---|
| Delta method, raw scale | 92.2% | **7.3%** | 0.5% |
| Delta method, log scale | 96.0% | 0.8% | 3.2% |
| Conditional exact | 96.8% | 1.4% | 1.8% |

The raw-scale formula systematically overstates large effects. On the published Pfizer/BioNTech counts (8 vs 162
cases) the log-scale interval gives 90.0-97.6% efficacy, matching the reported 90.3-97.6%.

### Bayesian credible intervals vs confidence intervals

- With the "uninformative" Jeffreys prior, the credible interval works as a confidence interval too: 95.1% average
  coverage, like Wilson's 95.3%.
- A prior centred on 5% ("past campaigns ran about 5%") covers 99.7% and is 33% narrower when the true rate is 5%,
  but only **55.6%** when it is 20%. Judged over rates drawn from that same prior it keeps its 95% and is the
  narrowest, so which yardstick you use decides the verdict.
- Only the Bayesian reading allows "84% probability the rate is below 5%" for 1 conversion in 50 visits.

## Run

```bash
pip install -r requirements-dev.txt
pytest -q                                   # 14 tests
PYTHONPATH=src python -m statslab all       # ~3 minutes on CPU; downloads the USGS catalog on first run
```

Lessons can also run one at a time: `distributions`, `interpreting`, `building`, `mle`,
`mle_uncertainty`, `earthquakes`, `ratio`, `bayes`. Results go to `reports/results/*.json` and figures to `reports/figures/`.

Data: [USGS Earthquake Catalog](https://earthquake.usgs.gov/fdsnws/event/1/) (public domain).
