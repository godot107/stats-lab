"""Lesson 7: a confidence interval for a ratio, the delta method, and why the scale matters.

Setting: a vaccine-style trial. n people per arm; the event (illness) happens with probability p_c in the
control arm and p_t = RR * p_c in the treated arm. Efficacy = 1 - RR. With high efficacy the treated arm has
only a handful of events, which is exactly where the methods differ.

Methods for RR = (k_t / n) / (k_c / n):
- delta method on the raw scale: RR +/- z * RR * sqrt((1-p_t)/(n p_t) + (1-p_c)/(n p_c))
- delta method on the log scale (Katz): exp(log RR +/- z * sqrt(1/k_t - 1/n + 1/k_c - 1/n)); 0.5 added to
  zero counts
- conditional exact: given k_t + k_c events, k_t is binomial with probability RR / (1 + RR) (equal arms, rare
  events); a Clopper-Pearson interval for that probability maps back to RR
- parametric bootstrap percentile (simulated separately; it can't be enumerated cheaply)

Coverage is computed exactly by summing over every (k_t, k_c) pair with non-negligible probability.
"""
import numpy as np
from scipy import stats

from .. import config
from ..plots import plt, save

Z = stats.norm.ppf(0.975)


def delta_raw(kt, kc, n):
    rr = (kt / n) / (kc / n)
    pt, pc = kt / n, kc / n
    with np.errstate(divide="ignore", invalid="ignore"):
        se = rr * np.sqrt((1 - pt) / (n * pt) + (1 - pc) / (n * pc))
    se = np.where(kt == 0, 0.0, se)  # zero events: the raw-scale formula collapses to a point
    return rr - Z * se, rr + Z * se


def delta_log(kt, kc, n):
    a, c = np.where(kt == 0, 0.5, kt), np.where(kc == 0, 0.5, kc)
    log_rr = np.log(a / c)
    se = np.sqrt(1 / a - 1 / n + 1 / c - 1 / n)
    return np.exp(log_rr - Z * se), np.exp(log_rr + Z * se)


def conditional_exact(kt, kc, n):
    m = kt + kc
    lo = np.where(kt == 0, 0.0, stats.beta.ppf(0.025, kt, m - kt + 1))
    hi = np.where(kt == m, 1.0, stats.beta.ppf(0.975, kt + 1, m - kt))
    with np.errstate(divide="ignore"):
        return lo / (1 - lo), np.where(hi >= 1, np.inf, hi / (1 - hi))


METHODS = {"delta_raw_scale": delta_raw, "delta_log_scale": delta_log, "conditional_exact": conditional_exact}


def exact_coverage(n, pc, rr, method):
    pt = rr * pc
    kt = np.arange(0, int(stats.binom(n, pt).ppf(1 - 1e-10)) + 2)
    kc = np.arange(max(int(stats.binom(n, pc).ppf(1e-10)) - 1, 1), int(stats.binom(n, pc).ppf(1 - 1e-10)) + 2)
    KT, KC = np.meshgrid(kt, kc, indexing="ij")
    w = stats.binom.pmf(KT, n, pt) * stats.binom.pmf(KC, n, pc)
    lo, hi = method(KT, KC, n)
    hit = (lo <= rr) & (rr <= hi)
    miss_low = hi < rr   # interval entirely below the truth: efficacy overstated
    miss_high = lo > rr  # interval entirely above the truth: efficacy understated
    rr_hat = (KT / n) / (KC / n)
    width = np.where(np.isfinite(hi - lo), hi - lo, np.nan)
    return {"coverage": float((w * hit).sum() / w.sum()),
            "miss_low_(efficacy_overstated)": float((w * miss_low).sum() / w.sum()),
            "miss_high_(efficacy_understated)": float((w * miss_high).sum() / w.sum()),
            "expected_width": float(np.nansum(w * width) / w[np.isfinite(width)].sum()),
            "P(zero treated events)": float(stats.binom.pmf(0, n, pt))}


def bootstrap_coverage(n, pc, rr, rng, sims=2000, boots=999):
    pt = rr * pc
    hits = 0
    for _ in range(sims):
        kt, kc = rng.binomial(n, pt), rng.binomial(n, pc)
        bt, bc = rng.binomial(n, kt / n, boots), rng.binomial(n, kc / n, boots)
        with np.errstate(divide="ignore", invalid="ignore"):
            reps = np.where(bc > 0, bt / np.maximum(bc, 1), np.inf)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        hits += lo <= rr <= hi
    return hits / sims


SCENARIOS = {  # name: (n per arm, control risk, true RR)
    "vaccine_95pct_efficacy": (20_000, 0.008, 0.05),   # ~160 control events, ~8 treated
    "vaccine_70pct_efficacy": (20_000, 0.008, 0.30),   # ~48 treated events
    "small_trial_RR_0.5": (500, 0.05, 0.5),            # ~25 vs ~12 events
    "large_trial_RR_0.8": (5_000, 0.05, 0.8),
}


def efficacy_figure():
    n, pc = 20_000, 0.008
    rrs = np.linspace(0.02, 0.6, 30)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, f in METHODS.items():
        ax.plot(100 * (1 - rrs), [exact_coverage(n, pc, r, f)["coverage"] for r in rrs], label=name)
    ax.axhline(0.95, c="k", ls="--", lw=1)
    ax.set(xlabel="true efficacy (%)", ylabel="exact coverage", ylim=(0.5, 1.0),
           title="95% intervals for vaccine efficacy, 20,000 per arm, 0.8% control risk")
    ax.legend()
    return save(fig, "l7_efficacy_coverage")


def facure_check():
    """The trial Facure quotes (Pfizer/BioNTech): 8 vs 162 cases in ~18,200 per arm; reported 95% (90.3-97.6)."""
    n, kt, kc = 18_200, 8, 162
    out = {"efficacy": 1 - kt / kc}
    for name, f in METHODS.items():
        lo, hi = f(np.array(kt), np.array(kc), n)
        out[name] = [float(1 - hi), float(1 - lo)]  # efficacy interval = 1 - RR interval, flipped
    return out


def run():
    rng = config.rng(7)
    out = {}
    for name, (n, pc, rr) in SCENARIOS.items():
        out[name] = {m: exact_coverage(n, pc, rr, f) for m, f in METHODS.items()}
        out[name]["bootstrap_percentile_coverage_(simulated)"] = bootstrap_coverage(n, pc, rr, rng)
    return {"scenarios": out, "facure_pfizer_example": facure_check(), "figure": efficacy_figure()}
