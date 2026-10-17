"""Lesson 6 (capstone): earthquakes 2005-2024, magnitude >= 5, from the USGS catalog.

1. Magnitudes: Gutenberg-Richter says magnitudes above a threshold are exponential. Fit the b-value by
   maximum likelihood (Aki-Utsu), put three intervals on it, and carry the interval through to a
   question people care about: how often should we expect a magnitude 8+?
2. Time between big quakes: is it exponential (quakes arrive at random) or clustered? Compare
   exponential, gamma and Weibull fits by likelihood and AIC; profile CI for the Weibull shape.
3. Monthly counts: Poisson vs negative binomial, and what overdispersion does to a rate's CI.
4. Declustering: remove aftershocks with Gardner-Knopoff windows and re-test 2 and 3. If clustering is all
   aftershocks, the remaining mainshocks should look like random (Poisson) arrivals.
"""
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from .. import mle
from ..intervals import Interval
from ..plots import plt, save

DIR = config.DATA / "usgs"
URL = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime={y}-01-01&endtime={y2}-01-01"
       "&minmagnitude=5.0&eventtype=earthquake&orderby=time-asc&limit=20000")
YEARS = 20.0
DM = 0.1  # magnitudes are reported to one decimal
Z = stats.norm.ppf(0.975)


def load():
    DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for y in (2005, 2010, 2015, 2020):  # 5-year chunks stay under the API's 20,000-row cap
        path = DIR / f"m5_{y}.csv"
        if not path.exists():
            req = urllib.request.Request(URL.format(y=y, y2=y + 5), headers={"User-Agent": "stats-lab (contact@willieman.com)"})
            path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("id")
    df["time"] = pd.to_datetime(df["time"], format="ISO8601")
    df["mag"] = df["mag"].round(1)
    df["moment_mag"] = df["magType"].str.lower().str.startswith("mw")
    return df.sort_values("time").reset_index(drop=True)


# ---- 1. magnitudes ------------------------------------------------------------------------
def b_value(m, mc):
    """Aki-Utsu MLE: beta = 1 / (mean(M) - (Mc - dM/2)), b = beta / ln 10. Wald SE: b / sqrt(n)."""
    m = m[m >= mc - 1e-9]
    n = len(m)
    excess = m - (mc - DM / 2)
    beta = 1 / excess.mean()
    nll = mle.neg_log_lik(lambda e, bt: stats.expon.logpdf(e, scale=1 / bt) if bt > 0 else np.full(e.shape, -np.inf), excess)
    prof = mle.profile_ci_1d(nll, [beta], bounds=(beta / 3, beta * 3))
    rng = config.rng(60)
    boot = 1 / excess[rng.integers(0, n, (2000, n))].mean(axis=1)
    to_b = lambda x: float(x / np.log(10))
    b = to_b(beta)
    return {"n": n, "b": b,
            "wald": [b - Z * b / np.sqrt(n), b + Z * b / np.sqrt(n)],
            "profile": [to_b(prof.lo), to_b(prof.hi)],
            "bootstrap": [to_b(q) for q in np.quantile(boot, [0.025, 0.975])]}


def magnitude_study(df):
    out = {"all_types": {}, "moment_magnitude_only": {}}
    for mc in (5.0, 5.5, 6.0, 6.5):
        out["all_types"][mc] = b_value(df.mag.values, mc)
        out["moment_magnitude_only"][mc] = b_value(df.mag[df.moment_mag].values, mc)
    return out


def m8_forecast(df, mc=6.0):
    """Expected M>=8 per year = rate(M>=mc) * 10^(-b (8 - mc)). By invariance the MLE of the rate is the
    plug-in; the interval maps through the monotone function (profile CI on b, Poisson exact on the count)."""
    fit = b_value(df.mag.values, mc)
    n = fit["n"]
    rate_mc = n / YEARS
    f = lambda b, r: r * 10 ** (-b * (8.0 - mc))
    r_lo, r_hi = stats.chi2.ppf(0.025, 2 * n) / 2 / YEARS, stats.chi2.ppf(0.975, 2 * n + 2) / 2 / YEARS
    b_lo, b_hi = fit["profile"]
    observed = int((df.mag >= 8.0).sum())
    expected = f(fit["b"], rate_mc)
    return {"b": fit["b"], "expected_M8_per_year": expected, "expected_M8_in_20y": expected * YEARS,
            "approx_95_interval_per_year_(b_and_rate_extremes)": [f(b_hi, r_lo), f(b_lo, r_hi)],
            "observed_M8_in_20y": observed,
            "P(observed or fewer | Poisson(expected*20))": float(stats.poisson.cdf(observed, expected * YEARS)),
            "P(observed or more | Poisson(expected*20))": float(stats.poisson.sf(observed - 1, expected * YEARS))}


def gr_figure(df, mc=5.0):
    m = df.mag.values
    grid = np.round(np.arange(5.0, 9.2, 0.1), 1)
    cum = np.array([(m >= g - 1e-9).sum() for g in grid]) / YEARS
    b = b_value(m, mc)["b"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(grid, cum, "o", ms=3, label="observed, per year")
    ax.semilogy(grid, cum[0] * 10 ** (-b * (grid - mc)), label=f"Gutenberg-Richter MLE, b = {b:.3f}")
    ax.set(xlabel="magnitude M", ylabel="quakes per year with magnitude >= M",
           title="Each step of one magnitude is about 10x rarer")
    ax.legend()
    return save(fig, "l6_gutenberg_richter")


# ---- 2. inter-event times ---------------------------------------------------------------
def fit_waiting_times(gaps):
    """MLE fits on log-parameters (so they stay positive), with AIC = 2k - 2 log L."""
    fits = {}
    nll = mle.neg_log_lik(lambda g, lr: stats.expon.logpdf(g, scale=np.exp(-lr)), gaps)
    r = mle.fit(nll, [0.0])
    fits["exponential"] = {"params": {"rate_per_day": float(np.exp(r.x[0]))}, "nll": r.fun, "k": 1}
    nll = mle.neg_log_lik(lambda g, la, ls: stats.gamma.logpdf(g, np.exp(la), scale=np.exp(ls)), gaps)
    r = mle.fit(nll, [0.0, np.log(gaps.mean())])
    fits["gamma"] = {"params": {"shape": float(np.exp(r.x[0])), "scale_days": float(np.exp(r.x[1]))}, "nll": r.fun, "k": 2}
    nll_w = mle.neg_log_lik(lambda g, c, ls: stats.weibull_min.logpdf(g, c, scale=np.exp(ls)) if c > 0
                            else np.full(g.shape, -np.inf), gaps)
    r = mle.fit(nll_w, [1.0, np.log(gaps.mean())])
    prof = mle.profile_ci(nll_w, r.x, index=0, bounds=(0.3, 1.5))
    wald = mle.wald_ci(nll_w, r.x, index=0)
    fits["weibull"] = {"params": {"shape": float(r.x[0]), "scale_days": float(np.exp(r.x[1]))}, "nll": r.fun, "k": 2,
                       "shape_profile_ci": [prof.lo, prof.hi], "shape_wald_ci": [wald.lo, wald.hi]}
    for f in fits.values():
        f["aic"] = 2 * f["k"] + 2 * f["nll"]
    best = min(f["aic"] for f in fits.values())
    for f in fits.values():
        f["delta_aic"] = f["aic"] - best
    return fits


def waiting_time_study(df, threshold=6.5, figure_name="l6_waiting_times",
                       title="Short gaps are too common for purely random arrivals"):
    t = df.time[df.mag >= threshold]
    gaps = t.diff().dt.total_seconds().dropna().values / 86400
    gaps = gaps[gaps > 0]
    fits = fit_waiting_times(gaps)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    edges = np.linspace(0, np.quantile(gaps, 0.99), 50)
    ax.hist(gaps, bins=edges, density=True, alpha=0.4, label="observed gaps")
    x = np.linspace(0.05, edges[-1], 400)
    p = fits["exponential"]["params"]
    ax.plot(x, stats.expon.pdf(x, scale=1 / p["rate_per_day"]), label="exponential (random arrivals)")
    p = fits["weibull"]["params"]
    ax.plot(x, stats.weibull_min.pdf(x, p["shape"], scale=p["scale_days"]), label=f"Weibull, shape {p['shape']:.2f}")
    ax.set(yscale="log", xlabel="days between M6.5+ quakes", ylabel="density (log scale)",
           title=title)
    ax.legend()
    return {"threshold": threshold, "n_gaps": int(len(gaps)), "mean_gap_days": float(gaps.mean()),
            "share_of_gaps_under_1_day": float((gaps < 1).mean()),
            "exponential_P(gap<1 day)": float(1 - np.exp(-1 / gaps.mean())),
            "fits": fits, "figure": save(fig, figure_name)}


# ---- 3. monthly counts ------------------------------------------------------------------
def count_study(df, threshold=6.0):
    months = pd.period_range("2005-01", "2024-12", freq="M")
    k = df[df.mag >= threshold].time.dt.tz_localize(None).dt.to_period("M").value_counts().reindex(months, fill_value=0).values
    n = len(k)
    lam = k.mean()
    pois_nll = -stats.poisson.logpmf(k, lam).sum()
    # negative binomial with mean mu and size r: variance mu + mu^2 / r
    nll = mle.neg_log_lik(lambda k, lmu, lr: stats.nbinom.logpmf(k, np.exp(lr), np.exp(lr) / (np.exp(lr) + np.exp(lmu))), k)
    r = mle.fit(nll, [np.log(lam), 1.0])
    mu, size = np.exp(r.x)
    nb_se = np.sqrt((mu + mu**2 / size) / n)
    return {"threshold": threshold, "months": n, "mean_per_month": float(lam), "variance": float(k.var(ddof=1)),
            "dispersion_index_var/mean": float(k.var(ddof=1) / lam),
            "poisson": {"nll": float(pois_nll), "aic": float(2 + 2 * pois_nll),
                        "rate_95ci_wald": [float(lam - Z * np.sqrt(lam / n)), float(lam + Z * np.sqrt(lam / n))]},
            "neg_binomial": {"mu": float(mu), "size": float(size), "nll": float(r.fun), "aic": float(4 + 2 * r.fun),
                             "rate_95ci_wald": [float(mu - Z * nb_se), float(mu + Z * nb_se)]},
            "ci_width_ratio_nb/poisson": float(nb_se / np.sqrt(lam / n))}


# ---- 4. declustering ---------------------------------------------------------------------
def gk_windows(m):
    """Gardner & Knopoff (1974) aftershock windows: days and km, growing with the mainshock's magnitude."""
    m = np.asarray(m, float)
    days = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    km = 10 ** (0.1238 * m + 0.983)
    return days, km


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def decluster(df):
    """Mainshock mask. Largest first: each unclaimed event claims the smaller later events inside its window.

    Only aftershocks (later events) are removed, as in the original method. The catalog starts at M5, so
    smaller aftershocks were never in it; this removes clustering among M5+ events only.
    """
    t = (df.time - df.time.min()).dt.total_seconds().values / 86400
    lat, lon, mag = df.latitude.values, df.longitude.values, df.mag.values
    days, km = gk_windows(mag)
    claimed = np.zeros(len(df), bool)
    for i in np.argsort(-mag, kind="stable"):
        if claimed[i]:
            continue
        lo, hi = np.searchsorted(t, t[i], side="right"), np.searchsorted(t, t[i] + days[i], side="right")
        if hi <= lo:
            continue
        j = np.arange(lo, hi)
        j = j[(mag[j] <= mag[i]) & ~claimed[j]]
        claimed[j[haversine_km(lat[i], lon[i], lat[j], lon[j]) <= km[i]]] = True
    return ~claimed


def declustered_study(df):
    keep = decluster(df)
    main = df[keep].reset_index(drop=True)
    wt = waiting_time_study(main, figure_name="l6_waiting_times_declustered",
                            title="After removing aftershocks: closer to random, but short gaps still too common")
    ct = count_study(main)
    w = wt["fits"]["weibull"]
    return {"events_kept": int(keep.sum()), "share_removed_as_aftershocks": float(1 - keep.mean()),
            "m65_kept": int((main.mag >= 6.5).sum()), "m65_all": int((df.mag >= 6.5).sum()),
            "waiting_times": wt, "monthly_counts": ct,
            "weibull_shape_ci_includes_1": bool(w["shape_profile_ci"][0] <= 1 <= w["shape_profile_ci"][1])}


def run():
    df = load()
    return {"events": int(len(df)), "share_moment_magnitude": float(df.moment_mag.mean()),
            "b_value": magnitude_study(df), "m8_forecast": m8_forecast(df), "gr_figure": gr_figure(df),
            "waiting_times": waiting_time_study(df), "monthly_counts": count_study(df),
            "declustered": declustered_study(df)}
