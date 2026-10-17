# stats-lab

Generic statistics fundamentals: **probability distributions (PDF/PMF/CDF), confidence intervals
(interpreting and building them), and maximum likelihood.** Same approach as eval-lab: every claim is
checked by simulation against a known truth, so "95%" or "unbiased" is something we measure, not take on faith.

## Run

```bash
source ../../.venv/bin/activate          # shared workspace venv (numpy 2.4, scipy 1.17); CPU only, seconds per lesson
pytest -q
PYTHONPATH=src python -m statslab all    # or name lessons; results -> reports/results/*.json
PYTHONPATH=src python notebooks/build_walkthrough.py && PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
```

## Layout

- `src/statslab/distributions.py`: PDFs, PMFs and CDFs written from their formulas and tested against scipy.
- `src/statslab/intervals.py`: z, t, Wald/Wilson/Clopper-Pearson proportion intervals, bootstrap percentile, `coverage()` simulator.
- `src/statslab/mle.py`: closed-form MLEs, generic `neg_log_lik` + `fit`, observed information, Wald and profile-likelihood CIs.
- `src/statslab/mle.py` also has `profile_ci` for one parameter of a multi-parameter model (inner re-maximization).
- `src/statslab/lessons/l{1..6}_*.py`: one module per lesson, `run()` -> dict; figures via `plots.save`.
- `src/statslab/__main__.py`: lesson registry (`LESSONS`), writes `reports/results/<lesson>.json`.
- `notebooks/build_walkthrough.py`: live mini-demos + reads the full results JSON/figures (run lessons first).

## Lessons (all 8 done; README has the results, blog.md the story)

1. **Distributions**: PMF vs PDF, why density can exceed 1, probability = area, CDF and quantiles, matching shape to data.
2. **Interpreting CIs**: 100 simulated studies, about 95 cover; the common misreadings; width vs n and level.
3. **Building CIs**: z vs t, proportions (Wald fails near 0/1), bootstrap; coverage when assumptions break (skew, small n).
4. **Maximum likelihood**: likelihood surface, closed forms, numerical fit, bias of sigma^2 (n vs n-1), invariance.
5. **Uncertainty around an MLE**: Fisher information / Wald SE vs profile likelihood vs bootstrap, with coverage. Ties 3 and 4 together.
6. **Capstone (earthquakes)**: USGS M5+ 2005-2024 (data/usgs, 4 five-year chunks under the 20k API cap). Aki-Utsu b-value
   with Wald/profile/bootstrap CIs, M8 forecast, inter-event times (exp vs gamma vs Weibull, AIC), monthly counts (Poisson vs NB),
   and Gardner-Knopoff declustering (aftershocks only, largest first; removes 50% of M5+; residual clustering remains:
   Weibull 0.81-0.91, dispersion 1.45).
7. **Ratio / delta method** (`ratio`): vaccine efficacy, exact coverage over (k_t, k_c). Raw-scale delta 92.2% with
   7.3% / 0.5% lopsided misses at 95% efficacy; log scale 96.0%; conditional exact 96.8%; Pfizer 8/162 -> log 90.0-97.6.
8. **Bayes vs confidence** (`bayes`): Jeffreys/flat/informative Beta(2,38) priors scored by exact frequentist coverage
   and by coverage with p drawn from the prior. Jeffreys 95.1% avg; informative 71% avg over p 0.5-30%, 55.6% at p=0.2,
   95.5% (narrowest) under its own prior.

## Key decisions

- Truth by simulation first, then one real dataset. Seeds come from `config.SEED` plus a per-lesson offset.
- Hand-written formulas are always tested against scipy (tests/test_core.py), then scipy is used freely.
- Coverage is the scorecard for every interval method: it is reported with mean width, since a wide interval trivially covers.
- Proportion coverage is computed exactly (sum over all k), not simulated.
- b-value: magnitudes rounded to 0.1, Aki-Utsu with the dM/2 binning correction. Mixed magnitude types (mb saturates)
  make b threshold-sensitive; >= 5.5 is the stable region. The M8 "interval" combines extreme b and rate bounds (conservative).
- nbconvert needs `PYTHONPATH=$PWD/src` because the kernel's working directory is notebooks/.
- References are in PRIOR_ART.md (found through textbook-kb).
- Docs are for a general audience: README + blog.md in plain language, and an executed walkthrough notebook.
