"""RQ03: Well-Known Actors & Ratings Across Genres (Phase 3 analysis)."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "04_src"))
import io_utils as io  # noqa: E402
from plot_style import apply_ieee_style, save_ieee_fig, OKABE_ITO  # noqa: E402

RQ = "RQ03_actor_prominence"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]


def build_design(df: pd.DataFrame, genre_cols: list[str], prom_col: str,
                 year_col: str = "startYear", runtime_col: str = "runtimeMinutes",
                 interaction: bool = False):
    """Return design DataFrame and metadata for RQ03 OLS models."""
    d = pd.DataFrame(index=df.index)
    d["const"] = 1.0
    d["log1p_prom"] = np.log1p(df[prom_col].to_numpy(float))
    d["log1p_runtime"] = np.log1p(df[runtime_col].to_numpy(float))
    # release-decade dummies, drop earliest observed decade
    years = df[year_col].to_numpy(float)
    dec = (np.floor(years / 10.0) * 10.0).astype(int)
    dec_s = pd.Series([f"d{int(v)}" for v in dec], index=df.index)
    dummies = pd.get_dummies(dec_s, prefix="dec", dtype=float)
    dec_cols = sorted(dummies.columns.tolist())
    dummies = dummies[dec_cols]
    if len(dec_cols) > 1:
        decade_dropped = dec_cols[0]
        dummies = dummies.drop(columns=[dec_cols[0]])
    else:
        decade_dropped = None
    d = pd.concat([d, dummies], axis=1)
    # genre indicators: choose most frequent included genre as reference
    if genre_cols:
        ref = max(genre_cols, key=lambda g: int((df[g] == 1).sum()))
        gen_keep = [g for g in genre_cols if g != ref]
        G = df[genre_cols].astype(float)
        gen_df = G[gen_keep].copy()
        gen_df.columns = [f"genre_{g}" for g in gen_keep]
        d = pd.concat([d, gen_df], axis=1)
        if interaction:
            inter = gen_df.mul(d["log1p_prom"].to_numpy(float), axis=0)
            inter.columns = [f"prom_x_{g}" for g in gen_keep]
            d = pd.concat([d, inter], axis=1)
    else:
        ref = None
    return d, {
        "reference_genre": ref,
        "decade_dropped": decade_dropped,
        "decade_columns": [c for c in d.columns if c.startswith("dec_")],
        "genre_columns": [c for c in d.columns if c.startswith("genre_")],
        "interaction_columns": [c for c in d.columns if c.startswith("prom_x_")],
    }


def fit_hc3(df: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, label: str):
    import statsmodels.api as sm
    Xc, dropped, diag = io.drop_collinear_columns(X)
    model = sm.OLS(np.asarray(y, dtype=float), Xc.to_numpy(float)).fit(cov_type="HC3")
    info = {"design": diag, "exog_names": list(Xc.columns), "n": int(len(df)), "label": label,
            "dropped": dropped}
    return model, info, Xc


def extract_ols(model, info, extra=None) -> pd.DataFrame:
    t = io.ols_coef_table(model, info)
    if extra:
        for k, v in extra.items():
            t[k] = v
    return t


def interaction_slopes(df: pd.DataFrame, genre_cols: list[str], prom_col: str,
                       predictor_label: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    X, meta = build_design(df, genre_cols, prom_col, interaction=True)
    Xc, dropped, diag = io.drop_collinear_columns(X)
    import statsmodels.api as sm
    model = sm.OLS(df["averageRating"].to_numpy(float), Xc.to_numpy(float)).fit(cov_type="HC3")
    names = list(Xc.columns)
    params = pd.Series(np.asarray(model.params), index=names)
    cov = pd.DataFrame(np.asarray(model.cov_params()), index=names, columns=names)
    df_resid = int(model.df_resid)
    ref = meta["reference_genre"]
    if "log1p_prom" not in params.index:
        raise AssertionError("log1p_prom missing from interaction model")
    rows = []
    for g in genre_cols:
        gcol = f"genre_{g}"
        icol = f"prom_x_{g}"
        if g == ref:
            vec = pd.Series(0.0, index=names); vec["log1p_prom"] = 1.0
            note = "reference genre (slope = main log1p_prom term)"
        else:
            if gcol not in params.index or icol not in params.index:
                continue
            vec = pd.Series(0.0, index=names); vec["log1p_prom"] = 1.0; vec[icol] = 1.0
            note = "main + interaction"
        slope = float(vec @ params)
        se = float(math.sqrt(max(float(vec @ cov @ vec), 0.0)))
        tval = slope / se if se > 0 else float("nan")
        p = float(2.0 * stats.t.sf(abs(tval), df_resid)) if np.isfinite(tval) else float("nan")
        crit = float(stats.t.ppf(0.975, df_resid))
        rows.append({
            "genre": g, "n_films": int((df[g] == 1).sum()), "slope_log1p_prom": slope,
            "se_hc3": se, "t": tval, "p": p, "ci_low": slope - crit * se,
            "ci_high": slope + crit * se, "term_note": note,
            "predictor": predictor_label,
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = io.holm_bonferroni(out["p"].to_numpy(float))
    out["significant_holm_0p05"] = out["p_holm"] < 0.05
    out["concave_sign"] = np.sign(out["slope_log1p_prom"])
    info = {
        "n": int(len(df)), "dropped": dropped, "design_rank_before": diag["rank_before"],
        "design_rank_after": diag["rank_after"], "n_columns_before": diag["n_columns_before"],
        "n_columns_after": diag["n_columns_after"],
        "condition_number_after": diag["condition_number_after"],
        "r2": float(model.rsquared), "adj_r2": float(model.rsquared_adj),
        "reference_genre": ref, "decade_dropped": meta["decade_dropped"],
        "genres_included": genre_cols,
    }
    coef = pd.DataFrame({
        "term": names, "coef": np.asarray(model.params), "std_err_hc3": np.asarray(model.bse),
        "t": np.asarray(model.tvalues), "p": np.asarray(model.pvalues),
        "ci_low": np.asarray(model.conf_int())[:, 0], "ci_high": np.asarray(model.conf_int())[:, 1],
    })
    coef.insert(0, "scope", predictor_label)
    return out, info, coef


def build_tiers(series: pd.Series) -> tuple[pd.Series, np.ndarray, dict]:
    v = series.astype(float).fillna(0.0).to_numpy()
    pos = v[v > 0]
    qs = np.quantile(pos, [0.25, 0.5, 0.75]) if len(pos) else np.array([0, 0, 0])
    tiers = np.zeros(len(v), dtype=int)  # 0 = Unknown/Debut (zero prior votes)
    cut1, cut2, cut3 = qs
    tiers[(v > 0) & (v <= cut1)] = 1
    tiers[(v > cut1) & (v <= cut2)] = 2
    tiers[(v > cut2) & (v <= cut3)] = 3
    tiers[v > cut3] = 4
    labels = np.array(["Debut/0", "Q1", "Q2", "Q3", "Q4"], dtype=object)
    counts = {labels[i]: int((tiers == i).sum()) for i in range(5)}
    info = {"positive_quartile_cuts": [float(x) for x in qs], "tier_counts": counts,
            "definition": "0 = zero positive prior votes (Unknown/Debut); Q1-Q4 = quartiles of positive max_prior_votes_top3 across primary scope"}
    return pd.Series(tiers, index=series.index), labels, info


def main() -> None:
    t0 = time.time()
    feats = io.load_clean_table("rq03_actor_features")
    imdb = io.load_clean_table("imdb_movies", usecols=["tconst", "genres", "runtimeMinutes", "startYear", "is_non_adult"])
    # join genres/runtime/year from imdb_movies; verify consistency with feature fields
    imdb_small = imdb[["tconst", "genres", "runtimeMinutes", "startYear"]].rename(
        columns={"genres": "imdb_genres", "runtimeMinutes": "runtimeMinutes_imdb", "startYear": "startYear_imdb"})
    df = feats.merge(imdb_small, on="tconst", how="left", validate="one_to_one")
    assert len(df) == len(feats) == 342766
    # Feature table already has startYear; use feature startYear and imdb runtime for model
    assert int(df["startYear"].isna().sum()) == 0
    # Fall back to feature valid runtime flag; runtimeMinutes is not a feature column, pull from imdb
    df["runtimeMinutes"] = df["runtimeMinutes_imdb"]
    df["valid_runtime"] = df["runtimeMinutes"].notna() & (df["runtimeMinutes"] >= 40) & (df["runtimeMinutes"] <= 240)
    assert int((df["valid_runtime"].astype(bool) != df["valid_runtime_40_240"].astype(bool)).sum()) == 0

    prim_mask = (df["is_non_adult"] & (df["count_matched_actors_top3"] > 0) & (df["numVotes"] >= 100))
    prim = df.loc[prim_mask].copy()
    assert len(prim) == 137905, len(prim)
    adult_excluded = int((df["isAdult"] == 1).sum())
    print(f"RQ03 rows={len(df):,}; non-adult={int(df['is_non_adult'].sum()):,}; adult excluded={adult_excluded:,}")
    print(f"Primary (non-adult, top3 matched, numVotes>=100) n={len(prim):,}; valid runtime={int(prim['valid_runtime'].sum()):,}")

    genre_ind, ginfo = io.parse_genres(prim["imdb_genres"], sep=",", min_count=30, return_info=True)
    genre_cols = list(genre_ind.columns)
    prim = pd.concat([prim, genre_ind], axis=1)
    print(f"Genres included ({len(genre_cols)}): {genre_cols}; sparse excluded={ginfo['excluded_sparse']}")

    # Tiers on primary max_prior_votes_top3
    tiers, tier_labels, tier_info = build_tiers(prim["max_prior_votes_top3"])
    prim["tier"] = tiers.to_numpy()
    tier_counts = tier_info["tier_counts"]
    print("Tier counts:", tier_counts)

    # Overall prominence correlations
    corr_rows = []
    for col, label in [("max_prior_votes_top3", "log1p(max_prior_votes_top3)"),
                       ("max_prior_votes_top5", "log1p(max_prior_votes_top5)"),
                       ("max_prior_credits_top3", "max_prior_credits_top3"),
                       ("lead_prior_votes", "log1p(lead_prior_votes)")]:
        x = np.log1p(prim[col].astype(float)) if col in ("max_prior_votes_top3", "max_prior_votes_top5", "lead_prior_votes") else prim[col].astype(float)
        sp = io.spearman_full(x, prim["averageRating"].to_numpy(float))
        corr_rows.append({"predictor": label, "raw_col": col, "n": sp["n"], "spearman_rho": sp["rho"],
                          "p": sp["p"], "ci_low": sp["ci_low"], "ci_high": sp["ci_high"]})
    overall_corr = pd.DataFrame(corr_rows)
    overall_corr["p_holm"] = io.holm_bonferroni(overall_corr["p"].to_numpy(float))
    io.safe_csv(overall_corr, OUT / "rq03_overall_prominence_correlations.csv")

    # Per-genre Spearman + Q4 vs Debut Mann-Whitney
    log_prom = np.log1p(prim["max_prior_votes_top3"].to_numpy(float))
    by_rows = []
    for g in genre_cols:
        mask = (prim[g].to_numpy() == 1)
        rating = prim.loc[mask, "averageRating"].to_numpy(float)
        lp = log_prom[mask]
        sp = io.spearman_full(lp, rating)
        q4 = rating[prim.loc[mask, "tier"].to_numpy() == 4]
        q0 = rating[prim.loc[mask, "tier"].to_numpy() == 0]
        q1 = rating[prim.loc[mask, "tier"].to_numpy() == 1]
        mw_q4_q0 = io.mann_whitney_full(q4, q0)
        mw_q4_q1 = io.mann_whitney_full(q4, q1)
        by_rows.append({
            "genre": g, "n_films": int(mask.sum()),
            "mean_rating": float(np.mean(rating)), "sd_rating": float(np.std(rating, ddof=1)),
            "median_rating": float(np.median(rating)),
            "spearman_rho": sp["rho"], "spearman_p": sp["p"], "spearman_ci_low": sp["ci_low"],
            "spearman_ci_high": sp["ci_high"], "spearman_n": sp["n"],
            "n_q4": int(len(q4)), "n_debut": int(len(q0)), "n_q1": int(len(q1)),
            "mean_q4": float(np.mean(q4)) if len(q4) else np.nan,
            "mean_debut": float(np.mean(q0)) if len(q0) else np.nan,
            "mean_q1": float(np.mean(q1)) if len(q1) else np.nan,
            "mw_q4_vs_debut_U": mw_q4_q0["U"], "mw_q4_vs_debut_p": mw_q4_q0["p"],
            "mw_q4_vs_debut_cliffs_delta": mw_q4_q0["cliffs_delta"],
            "mw_q4_vs_debut_rank_biserial": mw_q4_q0["rank_biserial"],
            "mw_q4_vs_debut_mean_diff": mw_q4_q0["mean_diff"],
            "mw_q4_vs_debut_median_diff": mw_q4_q0["median_diff"],
            "mw_q4_vs_q1_U": mw_q4_q1["U"], "mw_q4_vs_q1_p": mw_q4_q1["p"],
            "mw_q4_vs_q1_cliffs_delta": mw_q4_q1["cliffs_delta"],
        })
    by_genre = pd.DataFrame(by_rows)
    by_genre["spearman_p_holm"] = io.holm_bonferroni(by_genre["spearman_p"].to_numpy(float))
    by_genre["mw_q4_vs_debut_p_holm"] = io.holm_bonferroni(by_genre["mw_q4_vs_debut_p"].to_numpy(float))
    by_genre["mw_q4_vs_q1_p_holm"] = io.holm_bonferroni(by_genre["mw_q4_vs_q1_p"].to_numpy(float))
    by_genre["spearman_significant_holm"] = by_genre["spearman_p_holm"] < 0.05
    io.safe_csv(by_genre, OUT / "rq03_by_genre_prominence.csv")

    # Overall OLS (HC3) on valid runtime subset
    model_df = prim.loc[prim["valid_runtime"]].copy()
    model_genres = model_df[[g for g in genre_cols]]
    X, meta = build_design(model_df, genre_cols, "max_prior_votes_top3", interaction=False)
    # build_design expects genre indicator columns already in df; model_df has them
    model, info, Xc = fit_hc3(model_df, X, model_df["averageRating"].to_numpy(float), "overall")
    ols_overall = extract_ols(model, info, {"scope": "primary_top3_votes100_valid_runtime"})
    ols_overall["p_holm_genre_terms"] = np.nan
    # Holm-adjust genre indicator terms separately
    gmask = ols_overall["term"].str.startswith("genre_")
    if gmask.any():
        ols_overall.loc[gmask, "p_holm_genre_terms"] = io.holm_bonferroni(
            ols_overall.loc[gmask, "p"].to_numpy(float))
    ols_overall["r2"] = float(model.rsquared)
    ols_overall["adj_r2"] = float(model.rsquared_adj)
    ols_overall["model_n"] = int(info["n"])
    io.safe_csv(ols_overall, OUT / "rq03_ols_overall.csv")

    # Interaction model with per-genre slopes
    slopes_primary, inter_info, inter_coef = interaction_slopes(
        model_df, genre_cols, "max_prior_votes_top3", "primary_top3_votes100")
    io.safe_csv(slopes_primary, OUT / "rq03_genre_prominence_slopes.csv")
    io.safe_csv(inter_coef, OUT / "rq03_ols_interaction_coefficients.csv")

    # Binned mean rating by tier for major genres (top 6 by primary film count)
    major = sorted(genre_cols, key=lambda g: int((prim[g] == 1).sum()), reverse=True)[:6]
    tier_rows = []
    for g in major:
        mask = prim[g].to_numpy() == 1
        sub = prim.loc[mask]
        for ti in range(5):
            vals = sub.loc[sub["tier"] == ti, "averageRating"].to_numpy(float)
            if len(vals) == 0:
                continue
            se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else np.nan
            ci = io.bootstrap_ci_1d(vals, stat="mean", n_boot=1000, seed=io.SEED + ti)
            tier_rows.append({
                "genre": g, "tier_code": ti, "tier_label": tier_labels[ti], "n_films": int(len(vals)),
                "mean_rating": float(np.mean(vals)), "sd_rating": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "sem": se, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            })
    tier_tbl = pd.DataFrame(tier_rows)
    io.safe_csv(tier_tbl, OUT / "rq03_tier_means_major_genres.csv")

    # Sensitivity 1: numVotes >= 1000 (top3)
    sens1000 = prim.loc[prim["valid_runtime"] & (prim["numVotes"] >= 1000)].copy()
    slopes_s1000, info_s1000, _ = interaction_slopes(
        sens1000, genre_cols, "max_prior_votes_top3", "sens_top3_votes1000")
    io.safe_csv(slopes_s1000, OUT / "rq03_sensitivity_top3_votes1000_slopes.csv")

    def compare_slopes(a: pd.DataFrame, b: pd.DataFrame, label: str) -> dict:
        m = a[["genre", "slope_log1p_prom", "significant_holm_0p05", "p_holm"]].merge(
            b[["genre", "slope_log1p_prom", "significant_holm_0p05", "p_holm"]],
            on="genre", suffixes=("_primary", "_sens"))
        sp = io.spearman_full(m["slope_log1p_prom_primary"], m["slope_log1p_prom_sens"])
        top3_p = a.sort_values("slope_log1p_prom", ascending=False)["genre"].head(3).tolist()
        top3_s = b.sort_values("slope_log1p_prom", ascending=False)["genre"].head(3).tolist()
        sign_flips = m.loc[np.sign(m["slope_log1p_prom_primary"]) != np.sign(m["slope_log1p_prom_sens"]), "genre"].tolist()
        sig_p = set(m.loc[m["significant_holm_0p05_primary"], "genre"])
        sig_s = set(m.loc[m["significant_holm_0p05_sens"], "genre"])
        return {
            "comparison": label, "n_genres_common": int(len(m)),
            "spearman_slope_rank_vs_primary": sp["rho"], "p": sp["p"],
            "top3_primary": "; ".join(top3_p), "top3_sensitivity": "; ".join(top3_s),
            "top3_changed": bool(top3_p != top3_s), "sign_flips": "; ".join(sign_flips),
            "significant_primary": sorted(sig_p), "significant_sensitivity": sorted(sig_s),
            "significance_changed_genres": sorted(list(sig_p.symmetric_difference(sig_s))),
        }

    comp_s1000 = compare_slopes(slopes_primary, slopes_s1000, "top3 numVotes>=1000")

    # Sensitivity 2: top-5 billed actors
    prim5 = df.loc[df["is_non_adult"] & df["valid_runtime"] & (df["count_matched_actors_top5"] > 0) & (df["numVotes"] >= 100)].copy()
    ind5, info_g5 = io.parse_genres(prim5["imdb_genres"], sep=",", min_count=30, return_info=True)
    prim5 = pd.concat([prim5, ind5], axis=1)
    genre_cols5 = [g for g in genre_cols if g in ind5.columns]
    slopes_top5, info_top5, _ = interaction_slopes(prim5, genre_cols5, "max_prior_votes_top5", "sens_top5_votes100")
    io.safe_csv(slopes_top5, OUT / "rq03_sensitivity_top5_slopes.csv")
    sp_top5_overall = io.spearman_full(np.log1p(prim5["max_prior_votes_top5"].astype(float)), prim5["averageRating"].to_numpy(float))
    # compare on common genres
    common_top5 = slopes_primary[slopes_primary["genre"].isin(slopes_top5["genre"])].reset_index(drop=True)
    comp_top5 = compare_slopes(common_top5, slopes_top5, "top5 billed actors (common genres)")

    # Sensitivity 3: MovieLens cross-check via tconst
    ml = io.load_clean_table("ml_film_metrics", usecols=[
        "tconst", "movieId", "mean_rating", "n_ratings", "shannon_entropy_normalized",
        "is_imdb_non_adult_movie", "imdb_genres"])
    mlp = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)].copy()
    mlp = mlp.rename(columns={"mean_rating": "ml_mean_rating", "n_ratings": "ml_n_ratings",
                              "shannon_entropy_normalized": "ml_entropy"})
    cross = prim.merge(mlp[["tconst", "movieId", "ml_mean_rating", "ml_n_ratings", "ml_entropy"]],
                       on="tconst", how="inner", validate="one_to_one")
    sp_ml = io.spearman_full(np.log1p(cross["max_prior_votes_top3"].astype(float)),
                             cross["ml_mean_rating"].to_numpy(float))
    ml_rows = []
    for g in genre_cols:
        mask = cross[g].to_numpy() == 1
        if mask.sum() < 30:
            continue
        sp = io.spearman_full(np.log1p(cross.loc[mask, "max_prior_votes_top3"].astype(float)),
                              cross.loc[mask, "ml_mean_rating"].to_numpy(float))
        sp_ent = io.spearman_full(np.log1p(cross.loc[mask, "max_prior_votes_top3"].astype(float)),
                                  cross.loc[mask, "ml_entropy"].to_numpy(float))
        ml_rows.append({"genre": g, "n_films": int(mask.sum()),
                        "ml_spearman_rho": sp["rho"], "ml_spearman_p": sp["p"],
                        "ml_spearman_ci_low": sp["ci_low"], "ml_spearman_ci_high": sp["ci_high"],
                        "ml_entropy_spearman_rho": sp_ent["rho"], "ml_entropy_p": sp_ent["p"]})
    ml_by_genre = pd.DataFrame(ml_rows)
    if len(ml_by_genre):
        ml_by_genre["ml_spearman_p_holm"] = io.holm_bonferroni(ml_by_genre["ml_spearman_p"].to_numpy(float))
        ml_by_genre["imdb_spearman_rho"] = ml_by_genre["genre"].map(
            by_genre.set_index("genre")["spearman_rho"])
        sp_cross_genre = io.spearman_full(ml_by_genre["imdb_spearman_rho"], ml_by_genre["ml_spearman_rho"])
    else:
        sp_cross_genre = {"rho": np.nan, "p": np.nan, "n": 0}
    io.safe_csv(ml_by_genre, OUT / "rq03_sensitivity_ml_by_genre.csv")
    ml_overall = {
        "n_matched_ml_primary": int(len(cross)),
        "overall_spearman_rho": sp_ml["rho"], "overall_spearman_p": sp_ml["p"],
        "overall_ci_low": sp_ml["ci_low"], "overall_ci_high": sp_ml["ci_high"],
        "cross_genre_rho_imdb_vs_ml": sp_cross_genre["rho"],
        "cross_genre_p": sp_cross_genre["p"], "n_genres": int(sp_cross_genre.get("n", 0) or 0),
    }

    # Figure
    apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    sp_plot = slopes_primary.sort_values("slope_log1p_prom", ascending=True).reset_index(drop=True)
    ypos = np.arange(len(sp_plot))
    colors = []
    for _, r in sp_plot.iterrows():
        if r["p_holm"] < 0.05 and r["slope_log1p_prom"] > 0:
            colors.append(OKABE_ITO["blue"])
        elif r["p_holm"] < 0.05 and r["slope_log1p_prom"] < 0:
            colors.append(OKABE_ITO["vermillion"])
        else:
            colors.append(OKABE_ITO["grey"])
    ax1.errorbar(sp_plot["slope_log1p_prom"], ypos,
                 xerr=[sp_plot["slope_log1p_prom"] - sp_plot["ci_low"],
                       sp_plot["ci_high"] - sp_plot["slope_log1p_prom"]],
                 fmt="none", ecolor="#444444", elinewidth=0.7, capsize=1.8, zorder=2)
    ax1.scatter(sp_plot["slope_log1p_prom"], ypos, c=colors, s=18, zorder=3, edgecolor="white", linewidth=0.3)
    ax1.axvline(0, color="#333333", lw=0.7, ls="--")
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(sp_plot["genre"], fontsize=7)
    ax1.set_xlabel("Per-genre OLS slope on log1p(max prior votes)\n(1-10 rating points; 95% HC3 CI)")
    ax1.set_title("(A) Actor-prominence slope by genre", loc="left", fontweight="bold")
    ax1.text(0.02, 0.02, "blue = Holm-significant positive; red = negative; grey = n.s.",
             transform=ax1.transAxes, fontsize=6.5, va="bottom", ha="left", color="#333333")
    ax1.margins(y=0.02)

    ax2 = fig.add_subplot(gs[0, 1])
    palette = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"],
               OKABE_ITO["vermillion"], OKABE_ITO["sky_blue"], OKABE_ITO["reddish_purple"]]
    for ci, g in enumerate(major):
        sub = tier_tbl[tier_tbl["genre"] == g].sort_values("tier_code")
        ax2.errorbar(sub["tier_code"], sub["mean_rating"], yerr=1.96 * sub["sem"],
                     marker="o", ms=3.0, lw=1.0, capsize=1.7, color=palette[ci % len(palette)], label=g)
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(["Debut/\n0", "Q1", "Q2", "Q3", "Q4"])
    ax2.set_xlabel("Prior-vote tier (Debut/0 vs positive quartiles)")
    ax2.set_ylabel("Mean IMDb rating (1-10) +/- 95% CI")
    ax2.set_title("(B) Rating vs prior-vote tier, major genres", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=0.8)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.90, bottom=0.16)
    save_ieee_fig(fig, FIG / "fig_rq03_actors")
    plt.close(fig)

    # Headline summary
    pos_sig = slopes_primary.loc[(slopes_primary["p_holm"] < 0.05) & (slopes_primary["slope_log1p_prom"] > 0), "genre"].tolist()
    neg_sig = slopes_primary.loc[(slopes_primary["p_holm"] < 0.05) & (slopes_primary["slope_log1p_prom"] < 0), "genre"].tolist()
    top_slopes = slopes_primary.sort_values("slope_log1p_prom", ascending=False).head(5)[
        ["genre", "n_films", "slope_log1p_prom", "ci_low", "ci_high", "p", "p_holm"]].to_dict("records")
    sens_flips = {
        "top3_votes1000": {
            "top3_changed": comp_s1000["top3_changed"], "sign_flips": comp_s1000["sign_flips"],
            "significance_changed_genres": comp_s1000["significance_changed_genres"],
            "spearman_slope_rank": comp_s1000["spearman_slope_rank_vs_primary"],
        },
        "top5_billed": {
            "top3_changed": comp_top5["top3_changed"], "sign_flips": comp_top5["sign_flips"],
            "significance_changed_genres": comp_top5["significance_changed_genres"],
            "spearman_slope_rank": comp_top5["spearman_slope_rank_vs_primary"],
            "overall_spearman_rho": sp_top5_overall["rho"], "overall_p": sp_top5_overall["p"],
            "n": int(len(prim5)),
        },
        "movielens_crosscheck": ml_overall,
    }
    summary = {
        "rq": "RQ03", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "features_rows": int(len(df)), "non_adult_rows": int(df["is_non_adult"].sum()),
            "adult_excluded": adult_excluded,
            "primary_definition": "is_non_adult == True AND count_matched_actors_top3 > 0 AND numVotes >= 100",
            "primary_n": int(len(prim)), "primary_valid_runtime_n": int(len(model_df)),
            "primary_runtime_excluded": int(len(prim) - len(model_df)),
            "genres_included": genre_cols, "n_genres_included": len(genre_cols),
            "sparse_excluded": ginfo["excluded_sparse"],
            "tier_definition": tier_info,
            "retrospective_vote_caveat": "prior_votes is computed from a current (2026) snapshot restricted to release years strictly before each film's startYear; votes accumulate after release, so prior_votes is a retrospective proxy for pre-release fame.",
            "multi_genre_note": "Genre indicators are non-mutually-exclusive; films can contribute to multiple genre rows/tests and genre indicator columns do not sum to 1.",
        },
        "overall_prominence_correlations": overall_corr.to_dict("records"),
        "by_genre_prominence": by_genre.to_dict("records"),
        "ols_overall": {
            "n": int(info["n"]), "r2": float(model.rsquared), "adj_r2": float(model.rsquared_adj),
            "design_rank_before": info["design"]["rank_before"], "design_rank_after": info["design"]["rank_after"],
            "condition_number_after": info["design"]["condition_number_after"],
            "dropped_columns": info["dropped"], "reference_genre": meta["reference_genre"],
            "decade_dropped": meta["decade_dropped"], "coefficients": ols_overall.to_dict("records"),
        },
        "interaction_model": {
            "n": inter_info["n"], "r2": inter_info["r2"], "adj_r2": inter_info["adj_r2"],
            "dropped_columns": inter_info["dropped"],
            "condition_number_after": inter_info["condition_number_after"],
            "reference_genre": inter_info["reference_genre"],
            "positive_holm_significant_genres": pos_sig,
            "negative_holm_significant_genres": neg_sig,
            "null_or_ns_genres": [g for g in genre_cols if g not in pos_sig and g not in neg_sig],
            "top5_slopes": top_slopes,
        },
        "tier_means_major_genres": tier_tbl.to_dict("records"),
        "sensitivity": {
            "votes1000_comparison": comp_s1000,
            "top5_comparison": comp_top5, "top5_n": int(len(prim5)),
            "top5_genres_excluded": info_g5.get("excluded_sparse", {}),
            "movielens_crosscheck": ml_overall,
            "movielens_by_genre": ml_by_genre.to_dict("records"),
        },
        "sensitivity_flips": sens_flips,
        "figures": ["fig_rq03_actors.pdf", "fig_rq03_actors.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq03_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq03_summary.json", summary)

    print(f"RQ03 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(prim):,}; valid runtime OLS n={len(model_df):,}; genres={len(genre_cols)}")
    print(f"Overall Spearman log1p(max_prior_votes_top3) vs rating: rho={overall_corr.iloc[0]['spearman_rho']:.4f}, p={io.fmt_p(overall_corr.iloc[0]['p'])}")
    print(f"Interaction OLS n={inter_info['n']:,}; R2={inter_info['r2']:.4f}; adjR2={inter_info['adj_r2']:.4f}; cond={inter_info['condition_number_after']:.1f}; dropped={inter_info['dropped']}")
    print("Top slopes:")
    print(slopes_primary.sort_values("slope_log1p_prom", ascending=False)[
        ["genre", "n_films", "slope_log1p_prom", "ci_low", "ci_high", "p", "p_holm"]].head(8).to_string(index=False))
    print("Significant positive:", pos_sig)
    print("Significant negative:", neg_sig)
    print("Sensitivity comparisons:")
    print(comp_s1000)
    print(comp_top5)
    print("MovieLens crosscheck:", ml_overall)


if __name__ == "__main__":
    main()
