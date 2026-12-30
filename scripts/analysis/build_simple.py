"""Build the simple-statistics movie paper outputs from the read-only clean data.

Outputs go to:
  simple_paper/results/*.csv
  simple_paper/figures/fig1_simple.pdf
  simple_paper/figures/fig2_simple.pdf
"""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Data" / "02_clean"
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

BIN_VALUES = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
BIN_COLS = ["bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
            "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0"]
Z95 = 1.96


def write_csv(df: pd.DataFrame, name: str) -> None:
    out = df.copy()
    for col in out.columns:
        if col == "p":
            out[col] = out[col].map(lambda v: p_text(float(v)))
    out.to_csv(RES / name, index=False)
    print(f"wrote results/{name}  ({len(df)} rows)")


def desc_stats(x) -> dict:
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / math.sqrt(n)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    return {
        "n": n, "mean": mean, "sd": sd, "se": se,
        "median": x.median(), "q1": q1, "q3": q3, "iqr": q3 - q1,
        "ci_low": mean - Z95 * se, "ci_high": mean + Z95 * se,
    }


def welch_test(a, b) -> dict:
    """Two-sided Welch difference test and 95% CI for mean(a) - mean(b)."""
    a = pd.Series(a).dropna().astype(float)
    b = pd.Series(b).dropna().astype(float)
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    se = math.sqrt(s1 * s1 / n1 + s2 * s2 / n2)
    diff = m1 - m2
    t_stat = diff / se
    num = (s1 * s1 / n1 + s2 * s2 / n2) ** 2
    den = (s1 * s1 / n1) ** 2 / (n1 - 1) + (s2 * s2 / n2) ** 2 / (n2 - 1)
    df = num / den
    p = 2 * stats.t.sf(abs(t_stat), df)
    return {
        "n1": n1, "mean1": m1, "sd1": s1,
        "n2": n2, "mean2": m2, "sd2": s2,
        "diff": diff, "se_diff": se, "ci_low": diff - Z95 * se,
        "ci_high": diff + Z95 * se, "t": t_stat, "df": df, "p": p,
    }


def one_sample_test(x, mu=0.0) -> dict:
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    mean, sd = x.mean(), x.std(ddof=1)
    se = sd / math.sqrt(n)
    t_stat = (mean - mu) / se
    p = 2 * stats.t.sf(abs(t_stat), n - 1)
    return {
        "n": n, "mean": mean, "sd": sd, "se": se,
        "ci_low": mean - Z95 * se, "ci_high": mean + Z95 * se,
        "t": t_stat, "df": n - 1, "p": p,
    }


def chi_square(table: pd.DataFrame) -> dict:
    vals = table.to_numpy(dtype=float)
    chi2, p, dof, expected = stats.chi2_contingency(vals, correction=False)
    return {
        "chi2": chi2, "df": dof, "p": p,
        "n_rows_cells": int(vals.sum()),
        "min_expected": float(expected.min()),
    }


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# RQ01: platform agreement across 9,901 shared films
# ---------------------------------------------------------------------------
def run_rq01():
    m = pd.read_csv(DATA / "rq01_three_platform_matched.csv.gz")
    p = m[
        m["in_primary_sample"].astype(bool)
        & m["imdb_averageRating"].notna()
        & m["lb_rating"].notna()
        & m["rt_audience_rating"].notna()
    ].copy()
    assert len(p) == 9901, len(p)

    rows = []
    for plat, col in [("IMDb", "imdb_averageRating"),
                      ("Letterboxd", "lb_rating"),
                      ("RT audience", "rt_audience_rating")]:
        d = desc_stats(p[col])
        d["platform"] = plat
        d["scale"] = {"IMDb": "1-10", "Letterboxd": "0.5-5.0",
                      "RT audience": "0-100% positive"}[plat]
        rows.append(d)
    plat = pd.DataFrame(rows)
    write_csv(plat, "rq01_platforms.csv")

    pairs = [("IMDb-Letterboxd", "imdb_averageRating", "lb_rating"),
             ("IMDb-RT audience", "imdb_averageRating", "rt_audience_rating"),
             ("Letterboxd-RT audience", "lb_rating", "rt_audience_rating")]
    corr_rows = []
    for label, xcol, ycol in pairs:
        x, y = p[xcol].astype(float), p[ycol].astype(float)
        lr = stats.linregress(x, y)
        corr_rows.append({
            "pair": label, "n": len(p), "r": lr.rvalue, "r2": lr.rvalue ** 2,
            "slope": lr.slope, "intercept": lr.intercept, "p": lr.pvalue,
        })
    corr = pd.DataFrame(corr_rows)
    write_csv(corr, "rq01_correlations.csv")

    zrows = {}
    for pref, col in [("imdb_z", "imdb_averageRating"),
                      ("letterboxd_z", "lb_rating"),
                      ("rt_z", "rt_audience_rating")]:
        zrows[pref] = (p[col] - p[col].mean()) / p[col].std(ddof=1)
    zdf = pd.DataFrame(zrows)
    zdf["imdb_genres_unified"] = p["imdb_genres_unified"].values
    ex = zdf.assign(genre=zdf["imdb_genres_unified"].fillna("").str.split("|")).explode("genre")
    ex = ex[ex["genre"].astype(str).str.len() > 0]
    counts = ex["genre"].value_counts()
    keep = counts[counts >= 100].index
    ex = ex[ex["genre"].isin(keep)]
    gz = ex.groupby("genre")[["imdb_z", "letterboxd_z", "rt_z"]].mean()
    gz["n_films"] = ex.groupby("genre").size()
    gz["z_mean"] = gz[["imdb_z", "letterboxd_z", "rt_z"]].mean(axis=1)
    gz = gz.sort_values("z_mean", ascending=False).reset_index()
    write_csv(gz, "rq01_genre_zscores.csv")
    return plat, corr, gz


# ---------------------------------------------------------------------------
# RQ02: extreme scores in MovieLens films with 100+ ratings
# ---------------------------------------------------------------------------
def run_rq02():
    ml = pd.read_csv(DATA / "ml_film_metrics.csv.gz")
    b = ml[(ml["n_ratings"] >= 100) & ml["is_imdb_movie"].astype(bool)].copy()
    assert len(b) == 11621, len(b)

    low = b["bin_0_5"] + b["bin_1_0"]
    high = b["bin_5_0"]
    mid = b["n_ratings"] - low - high

    summary = pd.DataFrame([
        {"level": "Average film", "n_films": len(b), "n_ratings": int(b["n_ratings"].sum()),
         "p_low": float((low / b["n_ratings"]).mean()),
         "p_high": float((high / b["n_ratings"]).mean()),
         "p_extreme": float(((low + high) / b["n_ratings"]).mean())},
        {"level": "All votes pooled", "n_films": len(b), "n_ratings": int(b["n_ratings"].sum()),
         "p_low": float(low.sum() / b["n_ratings"].sum()),
         "p_high": float(high.sum() / b["n_ratings"].sum()),
         "p_extreme": float((low.sum() + high.sum()) / b["n_ratings"].sum())},
    ])
    write_csv(summary, "rq02_summary.csv")

    genre_rows = []
    for _, row in b.iterrows():
        lo = row["bin_0_5"] + row["bin_1_0"]
        hi = row["bin_5_0"]
        mi = row["n_ratings"] - lo - hi
        for g in str(row["genres"]).split("|"):
            if g and g != "(no genres listed)":
                genre_rows.append((g, lo, mi, hi))
    gct = pd.DataFrame(genre_rows, columns=["genre", "low", "mid", "high"]).groupby("genre", as_index=False).sum()
    gct["total"] = gct["low"] + gct["mid"] + gct["high"]
    gct["extreme_share"] = (gct["low"] + gct["high"]) / gct["total"]
    gct = gct.sort_values("extreme_share", ascending=False).reset_index(drop=True)
    write_csv(gct, "rq02_genre_extremes.csv")

    tab = gct.set_index("genre")[["low", "mid", "high"]]
    c = chi_square(tab)
    c["n_genres"] = len(tab)
    c["total_ratings_pooled"] = int(b["n_ratings"].sum())
    write_csv(pd.DataFrame([c]), "rq02_chisq.csv")

    shift = b["trimmed_mean"] - b["mean_rating"]
    st = one_sample_test(shift, 0.0)
    st["mean_shift"] = float(shift.mean())
    write_csv(pd.DataFrame([st]), "rq02_shift_test.csv")
    return summary, gct, c, st


# ---------------------------------------------------------------------------
# RQ03: cast prominence and IMDb ratings
# ---------------------------------------------------------------------------
def run_rq03():
    a = pd.read_csv(DATA / "rq03_actor_features.csv.gz")
    prim = a[
        a["is_non_adult"].astype(bool)
        & (a["count_matched_actors_top3"] > 0)
        & (a["numVotes"] >= 100)
    ].copy()
    assert len(prim) == 137905, len(prim)

    prom = prim["max_prior_votes_top3"].astype(float)
    x = np.log10(prom + 1.0)
    y = prim["averageRating"].astype(float)
    lr = stats.linregress(x, y)
    overall = pd.DataFrame([{
        "n": len(prim), "r": lr.rvalue, "r2": lr.rvalue ** 2,
        "slope": lr.slope, "intercept": lr.intercept, "p": lr.pvalue,
        "mean_rating": float(y.mean()), "sd_rating": float(y.std(ddof=1)),
    }])
    write_csv(overall, "rq03_overall.csv")

    groups = []
    for pct, label in [(0.90, "Top 10%"), (0.75, "Top 25%")]:
        cut = float(prom.quantile(pct))
        hi = prim.loc[prom >= cut, "averageRating"]
        lo = prim.loc[prom < cut, "averageRating"]
        w = welch_test(hi, lo)
        w.update({"comparison": f"{label} most-famous vs rest", "cutoff_prior_votes": cut})
        groups.append(w)
    write_csv(pd.DataFrame(groups), "rq03_groups.csv")

    im = pd.read_csv(DATA / "imdb_movies.csv.gz", usecols=["tconst", "genres"])
    merged = prim.merge(im, on="tconst", how="left")
    genre_rows = []
    for g in ["Horror", "Action", "Comedy", "Drama"]:
        mask = merged["genres"].fillna("").str.split(",").apply(lambda lst: g in lst)
        d = merged[mask].copy()
        pv = d["max_prior_votes_top3"].astype(float)
        cut = float(pv.quantile(0.90))
        hi = d.loc[pv >= cut, "averageRating"]
        lo = d.loc[pv < cut, "averageRating"]
        w = welch_test(hi, lo)
        w.update({"genre": g, "cutoff_prior_votes": cut})
        genre_rows.append(w)
    write_csv(pd.DataFrame(genre_rows), "rq03_genre_top10.csv")
    return overall, groups, genre_rows


# ---------------------------------------------------------------------------
# RQ04: release era, film age, and rating
# ---------------------------------------------------------------------------
def moments_from_bins(bins: np.ndarray, n_votes: np.ndarray):
    """Pooled mean/SD/ean counts from 10-bin rating histograms."""
    n = float(np.sum(n_votes))
    s = float(np.sum(bins * BIN_VALUES[None, :]))
    ss = float(np.sum(bins * (BIN_VALUES ** 2)[None, :]))
    mean = s / n
    var = (ss - n * mean * mean) / (n - 1) if n > 1 else np.nan
    return n, mean, math.sqrt(max(var, 0.0))


def run_rq04():
    ml = pd.read_csv(DATA / "ml_film_metrics.csv.gz")
    b = ml[(ml["n_ratings"] >= 100) & ml["is_imdb_movie"].astype(bool)].copy()
    tmdb_year = pd.to_datetime(b["tmdb_release_date"], errors="coerce").dt.year
    rel_year = tmdb_year.fillna(b["ml_release_year"]).astype(float)
    b["release_year"] = rel_year
    b = b[b["release_year"].notna()].copy()
    n_cohort = len(b)

    b["decade"] = (b["release_year"] // 10 * 10).astype(int)
    dec = b.groupby("decade").agg(
        n=("mean_rating", "size"), mean=("mean_rating", "mean"),
        sd=("mean_rating", "std"),
    ).reset_index()
    dec["se"] = dec["sd"] / np.sqrt(dec["n"])
    dec["ci_low"] = dec["mean"] - Z95 * dec["se"]
    dec["ci_high"] = dec["mean"] + Z95 * dec["se"]
    dec = dec[dec["n"] >= 30].reset_index(drop=True)
    write_csv(dec, "rq04_decades.csv")
    high_row = dec.loc[dec["mean"].idxmax()]
    low_row = dec.loc[dec["mean"].idxmin()]

    tests = []
    pre = b.loc[b["release_year"] < 2000, "mean_rating"]
    post = b.loc[b["release_year"] >= 2000, "mean_rating"]
    w = welch_test(pre, post)
    w["comparison"] = "Before 2000 vs 2000+"
    tests.append(w)

    hist = pd.read_csv(DATA / "ml_movie_year_hists.csv.gz")
    hist = hist.merge(b[["movieId", "release_year", "mean_rating"]], on="movieId", how="inner")
    hist["film_age"] = hist["rating_year"].astype(float) - hist["release_year"].astype(float)
    hist = hist[hist["film_age"] >= 0].copy()
    n_cells_neg = 0

    def pooled(df):
        bins = df[BIN_COLS].to_numpy(dtype=float)
        nv = df["n_votes"].to_numpy(dtype=float)
        return moments_from_bins(bins, nv)

    age20 = hist[hist["film_age"] >= 20]
    year1 = hist[hist["film_age"] <= 1]
    n20, m20, s20 = pooled(age20)
    n1, m1, s1 = pooled(year1)
    se_d = math.sqrt(s20 * s20 / n20 + s1 * s1 / n1)
    diff = m20 - m1
    df_w = ((s20 * s20 / n20 + s1 * s1 / n1) ** 2) / (
        (s20 * s20 / n20) ** 2 / (n20 - 1) + (s1 * s1 / n1) ** 2 / (n1 - 1)
    )
    t_w = diff / se_d
    p_w = 2 * stats.t.sf(abs(t_w), df_w)
    tests.append({
        "comparison": "Age 20+ vs Year 1 when rated",
        "n1": n20, "mean1": m20, "sd1": s20,
        "n2": n1, "mean2": m1, "sd2": s1,
        "diff": diff, "se_diff": se_d, "ci_low": diff - Z95 * se_d,
        "ci_high": diff + Z95 * se_d, "t": t_w, "df": df_w, "p": p_w,
    })
    write_csv(pd.DataFrame(tests), "rq04_tests.csv")

    r_year = stats.pearsonr(b["release_year"], b["mean_rating"])
    w_age = hist.groupby("movieId").apply(
        lambda d: np.average(d["film_age"], weights=d["n_votes"]), include_groups=False
    ).rename("mean_age_at_rating")
    age_df = b[["movieId", "mean_rating"]].merge(w_age, on="movieId", how="inner")
    r_age = stats.pearsonr(age_df["mean_age_at_rating"], age_df["mean_rating"])
    links = pd.DataFrame([
        {"link": "Release year vs rating", "n": len(b), "r": r_year.statistic,
         "r2": r_year.statistic ** 2, "p": r_year.pvalue},
        {"link": "Mean age when rated vs rating", "n": len(age_df),
         "r": r_age.statistic, "r2": r_age.statistic ** 2, "p": r_age.pvalue},
    ])
    write_csv(links, "rq04_links.csv")

    decade_n = b.groupby("decade")["movieId"].transform("size")
    b_chi = b[decade_n >= 200].copy()
    tiers = pd.cut(b_chi["mean_rating"], bins=[-np.inf, 3.0, 4.0, np.inf],
                   labels=["Low (<3.0)", "Mid (3.0-<4.0)", "High (>=4.0)"], right=False)
    tab = pd.crosstab(b_chi["decade"], tiers)
    tab = tab.loc[:, [c for c in ["Low (<3.0)", "Mid (3.0-<4.0)", "High (>=4.0)"] if c in tab.columns]]
    c = chi_square(tab)
    c["n_films"] = len(b_chi)
    c["n_decades"] = len(tab)
    write_csv(pd.DataFrame([c]), "rq04_chisq.csv")

    return b, dec, tests, links, high_row, low_row, c


# ---------------------------------------------------------------------------
# RQ05: single-genre vs multi-genre MovieLens films
# ---------------------------------------------------------------------------
def run_rq05():
    ml = pd.read_csv(DATA / "ml_film_metrics.csv.gz")
    b = ml[(ml["n_ratings"] >= 100) & ml["is_imdb_movie"].astype(bool)].copy()
    single = b[b["ml_is_single_genre"].astype(bool)]
    multi = b[~b["ml_is_single_genre"].astype(bool)]
    rows = []
    for label, d in [("Single-genre", single), ("Multi-genre", multi)]:
        sd = desc_stats(d["std_rating"])
        ar = desc_stats(d["mean_rating"])
        rows.append({
            "group": label, "n": len(d),
            "mean_sd": sd["mean"], "sd_ci_low": sd["ci_low"], "sd_ci_high": sd["ci_high"],
            "mean_rating": ar["mean"], "rating_ci_low": ar["ci_low"],
            "rating_ci_high": ar["ci_high"],
        })
    groups = pd.DataFrame(rows)
    write_csv(groups, "rq05_groups.csv")
    tests = []
    for metric, col in [("Rating SD", "std_rating"), ("Average rating", "mean_rating")]:
        w = welch_test(single[col], multi[col])
        w["metric"] = metric
        w["comparison"] = "Single-genre minus Multi-genre"
        tests.append(w)
    write_csv(pd.DataFrame(tests), "rq05_tests.csv")
    return groups, tests


# ---------------------------------------------------------------------------
# RQ06: early rating stability over the first 24 months
# ---------------------------------------------------------------------------
def run_rq06():
    r6 = pd.read_csv(DATA / "rq06_monthly_hists.csv.gz")
    meta = r6.groupby("movieId").agg(
        elig=("tmdb_eligible_rq06_24mo", "first"),
        nonadult=("is_imdb_non_adult_movie", "first"),
    )
    keep = meta["elig"].astype(bool) & meta["nonadult"].astype(bool)
    r6 = r6[r6["movieId"].isin(keep[keep].index)].copy()

    pv = r6.pivot_table(index="movieId", columns="month", values="n_votes",
                        aggfunc="sum", fill_value=0).reindex(columns=range(1, 25), fill_value=0)
    bins = {}
    for c in BIN_COLS:
        bins[c] = r6.pivot_table(index="movieId", columns="month", values=c,
                                 aggfunc="sum", fill_value=0).reindex(
            index=pv.index, columns=range(1, 25), fill_value=0)
    arr_bins = np.stack([bins[c].to_numpy(dtype=float) for c in BIN_COLS], axis=2)
    arr_n = pv.to_numpy(dtype=float)
    cum_n = np.cumsum(arr_n, axis=1)
    cum_bins = np.cumsum(arr_bins, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cum_mean = (cum_bins * BIN_VALUES[None, None, :]).sum(axis=2) / cum_n
    tracked = cum_n[:, 0] >= 5.0
    n_tracked = int(tracked.sum())
    assert n_tracked == 4030, n_tracked
    cum_n, cum_bins, cum_mean = cum_n[tracked], cum_bins[tracked], cum_mean[tracked]

    m1, m12, m24 = cum_mean[:, 0], cum_mean[:, 11], cum_mean[:, 23]
    drift = m12 - m1
    dt = one_sample_test(drift, 0.0)
    dt["n_tracked"] = n_tracked
    dt["pct_within_010_of_24m_at_m12"] = float((np.abs(m12 - m24) <= 0.10 + 1e-9).mean() * 100)
    dt["mean_votes_m1"] = float(cum_n[:, 0].mean())
    dt["mean_votes_m12"] = float(cum_n[:, 11].mean())

    def se_vec(idx):
        n = cum_n[:, idx]
        b = cum_bins[:, idx, :]
        s = (b * BIN_VALUES[None, :]).sum(axis=1)
        ss = (b * (BIN_VALUES ** 2)[None, :]).sum(axis=1)
        mean = cum_mean[:, idx]
        var = (ss - n * mean * mean) / np.maximum(n - 1, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
        return sd / np.sqrt(n)

    se1 = se_vec(0)
    se12 = se_vec(11)
    dt["mean_se_m1"] = float(np.nanmean(se1))
    dt["mean_se_m12"] = float(np.nanmean(se12))
    write_csv(pd.DataFrame([dt]), "rq06_summary.csv")

    abs_bounce = np.abs(m12 - m1)
    vol12 = cum_n[:, 11]
    med = float(np.median(vol12))
    low = abs_bounce[vol12 <= med]
    high = abs_bounce[vol12 > med]
    w = welch_test(low, high)
    w["comparison"] = "Low-volume minus High-volume early films"
    w["median_month12_votes_split"] = med
    write_csv(pd.DataFrame([w]), "rq06_volume_test.csv")
    return dt, w


# ---------------------------------------------------------------------------
# RQ07: IMDb rating distribution, normal curve, cutoffs, and Chebyshev
# ---------------------------------------------------------------------------
def run_rq07():
    im = pd.read_csv(DATA / "imdb_movies.csv.gz")
    d = im[
        (im["titleType"] == "movie") & im["is_non_adult"].astype(bool)
        & (im["numVotes"] >= 100) & im["has_valid_year"].astype(bool)
        & im["has_genres"].astype(bool)
    ].copy()
    assert len(d) == 148173, len(d)
    r = d["averageRating"].astype(float)
    n = len(r)
    mean, sd = float(r.mean()), float(r.std(ddof=1))

    pred_le4 = stats.norm.cdf((4.0 - mean) / sd) * 100
    act_le4 = float((r <= 4.0).mean() * 100)
    pred_ge8 = (1 - stats.norm.cdf((8.0 - mean) / sd)) * 100
    act_ge8 = float((r >= 8.0).mean() * 100)
    pred_cut5 = mean + stats.norm.ppf(0.05) * sd
    pred_cut95 = mean + stats.norm.ppf(0.95) * sd
    act_cut5 = float(r.quantile(0.05))
    act_cut95 = float(r.quantile(0.95))

    rows = [
        {"item": "Mean rating", "value": mean},
        {"item": "SD rating", "value": sd},
        {"item": "Predicted <=4.0 (%)", "value": pred_le4},
        {"item": "Actual <=4.0 (%)", "value": act_le4},
        {"item": "Predicted >=8.0 (%)", "value": pred_ge8},
        {"item": "Actual >=8.0 (%)", "value": act_ge8},
        {"item": "Predicted bottom 5% cutoff", "value": pred_cut5},
        {"item": "Actual bottom 5% cutoff", "value": act_cut5},
        {"item": "Predicted top 5% cutoff", "value": pred_cut95},
        {"item": "Actual top 5% cutoff", "value": act_cut95},
    ]
    out = pd.DataFrame(rows)
    out["n"] = n
    write_csv(out, "rq07_distribution.csv")

    cheb = []
    for k, lb, nr in [(1, 0.0, 68.3), (2, 75.0, 95.4), (3, 88.9, 99.7)]:
        actual = float((np.abs(r - mean) <= k * sd).mean() * 100)
        cheb.append({"k": k, "chebyshev_min_pct": lb, "normal_rule_pct": nr,
                     "actual_pct": actual})
    write_csv(pd.DataFrame(cheb), "rq07_chebyshev.csv")

    genre_counts = d["genres"].fillna("").str.split(",").explode().str.strip()
    genre_counts = genre_counts[genre_counts != ""]
    keep = genre_counts.value_counts()
    keep = keep[keep >= 100].index
    rows_g = []
    for _, row in d.iterrows():
        val = float(row["averageRating"])
        grp = "Low (<=4.0)" if val <= 4.0 else ("High (>=8.0)" if val >= 8.0 else "Mid")
        for g in str(row["genres"]).split(","):
            if g in keep:
                rows_g.append((g, grp))
    gdf = pd.DataFrame(rows_g, columns=["genre", "tail_group"])
    tab = pd.crosstab(gdf["genre"], gdf["tail_group"])
    tab = tab.reindex(columns=["Low (<=4.0)", "Mid", "High (>=8.0)"], fill_value=0)
    c = chi_square(tab)
    c["n_genres"] = len(tab)
    c["original_films"] = n
    write_csv(pd.DataFrame([c]), "rq07_chisq.csv")
    write_csv(tab.reset_index(), "rq07_genre_tail_counts.csv")
    return d, out, cheb, c


# ---------------------------------------------------------------------------
# RQ08: most-divided and most-consistent MovieLens genres
# ---------------------------------------------------------------------------
def run_rq08():
    ml = pd.read_csv(DATA / "ml_film_metrics.csv.gz")
    b = ml[(ml["n_ratings"] >= 100) & ml["is_imdb_movie"].astype(bool)].copy()
    overall_mean_sd = float(b["std_rating"].mean())
    ex = b.assign(genre=b["genres"].str.split("|")).explode("genre")
    ex = ex[ex["genre"].notna() & (ex["genre"] != "(no genres listed)")]
    rows = []
    for g, d in ex.groupby("genre"):
        if len(d) < 100:
            continue
        ds = desc_stats(d["std_rating"])
        rows.append({"genre": g, "n": len(d), "mean_sd": ds["mean"],
                     "sd_ci_low": ds["ci_low"], "sd_ci_high": ds["ci_high"],
                     "mean_rating": d["mean_rating"].mean()})
    g = pd.DataFrame(rows).sort_values("mean_sd", ascending=False).reset_index(drop=True)
    write_csv(g, "rq08_genre_sd.csv")
    top5 = g.head(5)
    bot5 = g.tail(5)

    top_genre = g.iloc[0]["genre"]
    bot_genre = g.iloc[-1]["genre"]
    top_vals = ex.loc[ex["genre"] == top_genre, "std_rating"]
    bot_vals = ex.loc[ex["genre"] == bot_genre, "std_rating"]
    tests = []
    t_top = one_sample_test(top_vals, overall_mean_sd)
    t_top["test"] = f"{top_genre} vs catalog mean SD"
    t_top["catalog_mean_sd"] = overall_mean_sd
    tests.append(t_top)
    t_bot = one_sample_test(bot_vals, overall_mean_sd)
    t_bot["test"] = f"{bot_genre} vs catalog mean SD"
    t_bot["catalog_mean_sd"] = overall_mean_sd
    tests.append(t_bot)
    w = welch_test(top_vals, bot_vals)
    w["test"] = f"{top_genre} minus {bot_genre}"
    w["catalog_mean_sd"] = overall_mean_sd
    tests.append(w)
    write_csv(pd.DataFrame(tests), "rq08_tests.csv")

    lr = stats.linregress(b["mean_rating"].astype(float), b["std_rating"].astype(float))
    link = pd.DataFrame([{
        "n": len(b), "r": lr.rvalue, "r2": lr.rvalue ** 2,
        "slope": lr.slope, "intercept": lr.intercept, "p": lr.pvalue,
    }])
    write_csv(link, "rq08_rating_sd_link.csv")
    return g, top5, bot5, tests, link


# ---------------------------------------------------------------------------
# RQ09: runtime and IMDb ratings
# ---------------------------------------------------------------------------
def run_rq09():
    im = pd.read_csv(DATA / "imdb_movies.csv.gz")
    d = im[
        (im["titleType"] == "movie") & im["is_non_adult"].astype(bool)
        & (im["numVotes"] >= 1000) & im["valid_runtime_40_240"].astype(bool)
    ].copy()
    assert len(d) == 49730, len(d)
    rt = d["runtimeMinutes"].astype(float)
    rating = d["averageRating"].astype(float)
    lr = stats.linregress(rt, rating)
    link = pd.DataFrame([{"n": len(d), "r": lr.rvalue, "r2": lr.rvalue ** 2,
                          "slope": lr.slope, "intercept": lr.intercept, "p": lr.pvalue}])
    write_csv(link, "rq09_link.csv")

    bucket = pd.cut(rt, bins=[-np.inf, 90, 120, np.inf],
                    labels=["Short (<90 min)", "Standard (90-120 min)", "Long (>120 min)"],
                    right=False)
    d["bucket"] = bucket
    rows = []
    for name in ["Short (<90 min)", "Standard (90-120 min)", "Long (>120 min)"]:
        sub = d.loc[d["bucket"] == name, "averageRating"]
        ds = desc_stats(sub)
        rows.append({"bucket": name, "n": len(sub), "mean": ds["mean"],
                     "sd": ds["sd"], "ci_low": ds["ci_low"], "ci_high": ds["ci_high"]})
    b = pd.DataFrame(rows)
    write_csv(b, "rq09_buckets.csv")

    short = d.loc[d["bucket"] == "Short (<90 min)", "averageRating"]
    std = d.loc[d["bucket"] == "Standard (90-120 min)", "averageRating"]
    long = d.loc[d["bucket"] == "Long (>120 min)", "averageRating"]
    tests = []
    for label, a, bb in [("Long vs Short", long, short), ("Long vs Standard", long, std)]:
        w = welch_test(a, bb)
        w["comparison"] = label
        tests.append(w)
    write_csv(pd.DataFrame(tests), "rq09_tests.csv")

    high = d["averageRating"] >= 7.5
    tab = pd.crosstab(d["bucket"], high)
    tab = tab.reindex(index=["Short (<90 min)", "Standard (90-120 min)", "Long (>120 min)"])
    tab.columns = ["<7.5", ">=7.5"]
    c = chi_square(tab)
    c["cutoff"] = 7.5
    write_csv(pd.DataFrame([c]), "rq09_chisq.csv")
    return link, b, tests, c


# ---------------------------------------------------------------------------
# RQ10: vote volume and IMDb ratings, plus raw-vote bounds
# ---------------------------------------------------------------------------
def run_rq10():
    im = pd.read_csv(DATA / "imdb_movies.csv.gz")
    d = im[
        (im["titleType"] == "movie") & im["is_non_adult"].astype(bool)
        & (im["numVotes"] >= 100) & im["has_valid_year"].astype(bool)
        & im["has_genres"].astype(bool)
    ].copy()
    assert len(d) == 148173, len(d)
    votes = d["numVotes"].astype(float)
    rating = d["averageRating"].astype(float)

    cut = float(votes.quantile(0.90))
    top = rating[votes >= cut]
    rest = rating[votes < cut]
    w_all = welch_test(top, rest)
    w_all["comparison"] = "Top 10% most-voted vs remaining 90%"
    w_all["cutoff_votes"] = cut
    write_csv(pd.DataFrame([w_all]), "rq10_overall.csv")

    gcount = d["genres"].str.split(",").explode().str.strip()
    gcount = gcount[gcount != ""].value_counts()
    keep = sorted(gcount[gcount >= 100].index)
    assert len(keep) == 23, len(keep)
    rows = []
    for g in keep:
        mask = d["genres"].str.split(",").apply(lambda lst: g in lst)
        sub = d[mask]
        v = sub["numVotes"].astype(float)
        r = sub["averageRating"].astype(float)
        cth = float(v.quantile(0.90))
        w = welch_test(r[v >= cth], r[v < cth])
        w.update({"genre": g, "n_films": len(sub), "cutoff_votes": cth})
        rows.append(w)
    gap = pd.DataFrame(rows).sort_values("diff", ascending=False).reset_index(drop=True)
    write_csv(gap, "rq10_genre_gaps.csv")

    mean_v, sd_v = float(votes.mean()), float(votes.std(ddof=1))
    cheb = []
    for k, lb, nr in [(1, 0.0, 68.3), (2, 75.0, 95.4), (3, 88.9, 99.7)]:
        actual = float((np.abs(votes - mean_v) <= k * sd_v).mean() * 100)
        cheb.append({"k": k, "chebyshev_min_pct": lb, "normal_rule_pct": nr,
                     "actual_pct": actual})
    cheb_df = pd.DataFrame(cheb)
    write_csv(cheb_df, "rq10_chebyshev.csv")

    lr = stats.linregress(np.log10(votes), rating)
    link = pd.DataFrame([{"n": len(d), "r": lr.rvalue, "r2": lr.rvalue ** 2,
                          "slope": lr.slope, "intercept": lr.intercept, "p": lr.pvalue}])
    write_csv(link, "rq10_link.csv")
    return w_all, gap, cheb_df, link, w_all, cut, shift_stats(d, votes, rating)


def shift_stats(d, votes, rating):
    mean_v, sd_v = float(votes.mean()), float(votes.std(ddof=1))
    return {"mean_votes": mean_v, "sd_votes": sd_v,
            "median_votes": float(votes.median())}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def setup_style():
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.labelsize": 12.8,
        "ytick.labelsize": 12.8,
        "legend.fontsize": 12.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
    })


def make_fig1(gz: pd.DataFrame, rq07_dist: pd.DataFrame, imdb_ratings: pd.Series):
    setup_style()
    colors = {"IMDb": "#0072B2", "Letterboxd": "#D55E00", "RT audience": "#009E73"}
    markers = {"IMDb": "o", "Letterboxd": "s", "RT audience": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    ax = axes[0]
    gsort = gz.sort_values("z_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(gsort))
    for i, (_, row) in enumerate(gsort.iterrows()):
        ax.plot([row["imdb_z"], row["rt_z"]], [i, i], color="#bdbdbd", lw=0.9, zorder=0)
    offsets = {"imdb_z": 0.14, "letterboxd_z": 0.0, "rt_z": -0.14}
    label_to_col = {"imdb_z": "IMDb", "letterboxd_z": "Letterboxd", "rt_z": "RT audience"}
    for pref in ["imdb_z", "letterboxd_z", "rt_z"]:
        lab = label_to_col[pref]
        ax.scatter(gsort[pref], y + offsets[pref], s=34, color=colors[lab],
                   marker=markers[lab], label=lab, zorder=3, edgecolors="white", linewidths=0.5)
    ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(gsort["genre"], fontsize=12.8)
    ax.set_ylim(-0.8, len(gsort) - 0.2)
    ax.set_xlabel("Average z-score of genre ratings")
    ax.set_title("(A) Genre z-scores across 3 sites", loc="left")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95,
              borderpad=0.5, handletextpad=0.4, markerscale=1.05)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    ratings = imdb_ratings.astype(float).to_numpy()
    d = rq07_dist.set_index("item")["value"]
    mean = float(d["Mean rating"])
    sd = float(d["SD rating"])
    bins = np.arange(1.0, 10.05, 0.1)
    ax.hist(ratings, bins=bins, density=True, color="#9ecae1", edgecolor="white",
            linewidth=0.25, alpha=0.9, zorder=1)
    xs = np.linspace(1, 10, 400)
    ax.plot(xs, stats.norm.pdf(xs, mean, sd), color="#D55E00", lw=2.2, label="Normal curve", zorder=4)
    cut_pred5, cut_pred95 = float(d["Predicted bottom 5% cutoff"]), float(d["Predicted top 5% cutoff"])
    cut_act5, cut_act95 = float(d["Actual bottom 5% cutoff"]), float(d["Actual top 5% cutoff"])
    ax.axvline(4.0, color="#222222", ls="--", lw=1.1, label="4.0 / 8.0 cutoffs", zorder=3)
    ax.axvline(8.0, color="#222222", ls="--", lw=1.1, zorder=3)
    for x in [cut_pred5, cut_pred95]:
        ax.axvline(x, color="#6a3d9a", ls=":", lw=1.3, zorder=2,
                   label="Predicted 5% / 95%" if x == cut_pred5 else None)
    for x in [cut_act5, cut_act95]:
        ax.axvline(x, color="#1b7837", ls="-.", lw=1.3, zorder=2,
                   label="Real 5% / 95%" if x == cut_act5 else None)
    ax.set_xlim(1, 10)
    ax.set_ylim(0, 0.46)
    ax.set_xlabel("IMDb rating (1-10)")
    ax.set_ylabel("Density")
    ax.set_title("(B) IMDb ratings vs. normal curve", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=12.8,
              handlelength=1.8, labelspacing=0.25, borderpad=0.35)
    fig.savefig(FIG / "fig1_simple.pdf")
    plt.close(fig)
    print("wrote figures/fig1_simple.pdf")


def make_fig2(gap: pd.DataFrame, gs: pd.DataFrame):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2),
                             gridspec_kw={"wspace": 0.52}, constrained_layout=True)
    ax = axes[0]
    gd = gap.sort_values("diff", ascending=False).reset_index(drop=True)
    y = np.arange(len(gd))
    for i, row in gd.iterrows():
        ax.plot([row["mean2"], row["mean1"]], [i, i], color="#bdbdbd", lw=1.3, zorder=1)
        ax.scatter(row["mean1"], i, marker="D", s=35, color="#D55E00", zorder=3,
                   label="Top 10% most-voted" if i == 0 else None)
        ax.scatter(row["mean2"], i, marker="o", s=30, color="#8c8c8c", zorder=2,
                   label="Remaining 90%" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels(gd["genre"], fontsize=12.8)
    ax.invert_yaxis()
    ax.set_ylim(len(gd) - 0.4, -0.6)
    ax.set_xlabel("Mean IMDb rating")
    ax.set_title("(A) Top 10% most-voted vs. rest", loc="left", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
              borderaxespad=0.0, borderpad=0.0, handletextpad=0.4,
              columnspacing=1.4, fontsize=12.8)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    top5 = gs.head(5).copy()
    bot5 = gs.tail(5).copy()
    show = pd.concat([top5, bot5], ignore_index=True)
    colors = ["#D55E00"] * len(top5) + ["#0072B2"] * len(bot5)
    yy = np.arange(len(show))
    err = np.vstack([show["mean_sd"] - show["sd_ci_low"],
                     show["sd_ci_high"] - show["mean_sd"]])
    ax.barh(yy, show["mean_sd"], color=colors, alpha=0.9, height=0.68, zorder=2)
    ax.errorbar(show["mean_sd"], yy, xerr=err, fmt="none", ecolor="#222222",
                elinewidth=1.1, capsize=2.6, zorder=4)
    ax.set_yticks(yy)
    ax.set_yticklabels(show["genre"], fontsize=12.8)
    ax.invert_yaxis()
    ax.set_xlim(0.75, 1.10)
    ax.set_xlabel("Mean film rating SD (1-5 scale)")
    ax.set_title("(B) Most-divided vs. most-consistent", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "fig2_simple.pdf")
    plt.close(fig)
    print("wrote figures/fig2_simple.pdf")


def main():
    print("Building simple_paper analysis outputs...")
    plat, corr, gz = run_rq01()
    rq2_sum, rq2_gen, rq2_chi, rq2_shift = run_rq02()
    rq3_overall, rq3_groups, rq3_genre = run_rq03()
    rq4_b, rq4_dec, rq4_tests, rq4_links, rq4_hi, rq4_lo, rq4_chi = run_rq04()
    rq5_groups, rq5_tests = run_rq05()
    rq6_sum, rq6_vol = run_rq06()
    rq7_d, rq7_dist, rq7_cheb, rq7_chi = run_rq07()
    rq8_g, rq8_top5, rq8_bot5, rq8_tests, rq8_link = run_rq08()
    rq9_link, rq9_buckets, rq9_tests, rq9_chi = run_rq09()
    rq10_overall, rq10_gap, rq10_cheb, rq10_link, _, _, rq10_desc = run_rq10()

    make_fig1(gz, rq7_dist, rq7_d["averageRating"])
    make_fig2(rq10_gap, rq8_g)
    print("Done.")


if __name__ == "__main__":
    main()
