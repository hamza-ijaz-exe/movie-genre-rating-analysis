"""RQ10: Most-Voted Titles vs. Genre Baseline (Phase 3 analysis)."""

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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "04_src"))
import io_utils as io  # noqa: E402
from plot_style import apply_ieee_style, save_ieee_fig, OKABE_ITO  # noqa: E402

RQ = "RQ10_vote_volume_vs_rating"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]


def bootstrap_mean_diff_ci(x_top: np.ndarray, x_rest: np.ndarray, n_boot: int = 1000,
                           seed: int = io.SEED) -> tuple[float, float, float, float]:
    """Percentile bootstrap 95% CI for mean(top) - mean(rest); returns (diff, lo, hi, se)."""
    rng = np.random.default_rng(seed)
    nt, nr = len(x_top), len(x_rest)
    if nt == 0 or nr == 0:
        return (float("nan"),) * 4
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        it = rng.integers(0, nt, size=nt)
        ir = rng.integers(0, nr, size=nr)
        diffs[b] = x_top[it].mean() - x_rest[ir].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(x_top.mean() - x_rest.mean()), float(lo), float(hi), float(np.std(diffs, ddof=1))


def partial_corr_and_ols(df: pd.DataFrame, rating_col: str, logvotes_col: str,
                         year_col: str) -> dict:
    """OLS rating ~ log1p(votes) + decade dummies (HC3) and partial correlation."""
    import statsmodels.api as sm
    d = df.copy()
    yrs = d[year_col].astype(float)
    dec = (np.floor(yrs / 10.0) * 10.0)
    dec_lbl = pd.Series(dec, index=d.index).map(lambda v: "missing" if not np.isfinite(v) else f"d{int(v)}")
    dm = pd.get_dummies(dec_lbl, prefix="dec", dtype=float)
    if "dec_missing" in dm.columns:
        dm = dm.drop(columns=["dec_missing"])
    dm = dm[sorted(dm.columns)]
    if dm.shape[1] > 1:
        dm = dm[dm.columns[1:]]
    lv = np.log1p(d[logvotes_col].astype(float).to_numpy())
    lv_c = lv - lv.mean()
    X_ols = pd.DataFrame({"const": 1.0, "log1p_votes_c": lv_c}, index=d.index)
    for c in dm.columns:
        X_ols[c] = dm[c].to_numpy(float)
    y = d[rating_col].astype(float).to_numpy()
    mod, info = io.fit_ols_hc3(y, X_ols)
    ct = io.ols_coef_table(mod, info)
    row_lv = ct.loc[ct["term"] == "log1p_votes_c"].iloc[0]
    # Pearson partial correlation via residualization (controlling decade dummies)
    Z = np.column_stack([np.ones(len(d)), dm.to_numpy(float)]) if dm.shape[1] else np.ones((len(d), 1))
    if Z.shape[1] >= len(d):
        pr = np.nan
        pp = np.nan
    else:
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        rx = lv - Z @ np.linalg.lstsq(Z, lv, rcond=None)[0]
        if np.std(ry) == 0 or np.std(rx) == 0:
            pr, pp = np.nan, np.nan
        else:
            pr = float(np.corrcoef(rx, ry)[0, 1])
            dfree = len(d) - Z.shape[1] - 1
            t = pr * math.sqrt(dfree / max(1e-15, 1 - pr * pr))
            from scipy import stats
            pp = float(2 * stats.t.sf(abs(t), dfree))
    return {
        "n": int(len(d)), "ols_beta_log1p_votes_hc3": float(row_lv["coef"]),
        "ols_se_hc3": float(row_lv["std_err_hc3"]), "ols_p_hc3": float(row_lv["p"]),
        "ols_ci_low": float(row_lv["ci_low"]), "ols_ci_high": float(row_lv["ci_high"]),
        "partial_corr_controlling_decade": pr, "partial_corr_p": pp,
        "condition_number": info["design"]["condition_number_after"],
        "rank": info["design"]["rank_after"], "n_design_cols": info["design"]["n_columns_after"],
    }


def genre_top_metrics(df: pd.DataFrame, ind: pd.DataFrame, rating_col: str,
                      votes_col: str, year_col: str, top_frac: float = 0.10,
                      seed_offset: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    top100_rows = []
    all_top100 = {}
    for gi, g in enumerate(ind.columns):
        mask = ind[g].astype(bool).to_numpy()
        sub = df.loc[mask].copy()
        n = len(sub)
        if n < 30:
            continue
        # Exact top 10% by numVotes (ceil), stable tie-break by tconst / title
        sort_cols = [votes_col] + (["tconst"] if "tconst" in sub.columns else [])
        sub_sorted = sub.sort_values(sort_cols, ascending=[False] * len(sort_cols), kind="mergesort")
        n_top = int(math.ceil(top_frac * n))
        top = sub_sorted.iloc[:n_top]
        rest = sub_sorted.iloc[n_top:]
        xt = top[rating_col].to_numpy(float)
        xr = rest[rating_col].to_numpy(float)
        mw = io.mann_whitney_full(xt, xr)
        diff = float(np.mean(xt) - np.mean(xr))
        med_diff = float(np.median(xt) - np.median(xr))
        bdiff, blo, bhi, bse = bootstrap_mean_diff_ci(xt, xr, n_boot=1000, seed=io.SEED + gi + seed_offset)
        sp = io.spearman_full(sub[votes_col].astype(float), sub[rating_col].astype(float))
        ols = partial_corr_and_ols(sub, rating_col, votes_col, year_col) if n > 40 else {}
        rows.append({
            "genre": g, "n_films": int(n), "n_top10": int(n_top), "n_rest90": int(len(rest)),
            "top10_mean_rating": float(np.mean(xt)), "rest90_mean_rating": float(np.mean(xr)),
            "mean_diff_top10_minus_rest90": diff, "mean_diff_boot_ci_low": blo,
            "mean_diff_boot_ci_high": bhi, "mean_diff_boot_se": bse,
            "top10_median_rating": float(np.median(xt)), "rest90_median_rating": float(np.median(xr)),
            "median_diff_top10_minus_rest90": med_diff,
            "top10_sd_rating": float(np.std(xt, ddof=1)) if len(xt) > 1 else np.nan,
            "rest90_sd_rating": float(np.std(xr, ddof=1)) if len(xr) > 1 else np.nan,
            "top10_iqr_rating": float(np.percentile(xt, 75) - np.percentile(xt, 25)) if len(xt) else np.nan,
            "rest90_iqr_rating": float(np.percentile(xr, 75) - np.percentile(xr, 25)) if len(xr) else np.nan,
            "mannwhitney_U": mw["U"], "mannwhitney_p": mw["p"],
            "cliffs_delta": mw["cliffs_delta"], "rank_biserial_r": mw["rank_biserial"],
            "spearman_rho_votes_rating": sp["rho"], "spearman_p": sp["p"],
            "spearman_ci_low": sp["ci_low"], "spearman_ci_high": sp["ci_high"],
            "ols_beta_log1p_votes_hc3": ols.get("ols_beta_log1p_votes_hc3", np.nan),
            "ols_p_hc3": ols.get("ols_p_hc3", np.nan),
            "partial_corr_controlling_decade": ols.get("partial_corr_controlling_decade", np.nan),
            "partial_corr_p": ols.get("partial_corr_p", np.nan),
        })
        # Top 100 most-voted titles within genre vs rest
        if n > 100:
            top100 = sub_sorted.iloc[:100]
            rest100 = sub_sorted.iloc[100:]
            mw100 = io.mann_whitney_full(top100[rating_col].to_numpy(float), rest100[rating_col].to_numpy(float))
            rows[-1]["top100_mean_rating"] = float(top100[rating_col].mean())
            rows[-1]["rest_after_top100_mean_rating"] = float(rest100[rating_col].mean())
            rows[-1]["mean_diff_top100_minus_rest"] = float(top100[rating_col].mean() - rest100[rating_col].mean())
            rows[-1]["mannwhitney_p_top100"] = mw100["p"]
            rows[-1]["cliffs_delta_top100"] = mw100["cliffs_delta"]
        else:
            top100 = sub_sorted.iloc[:0]
            rows[-1]["top100_mean_rating"] = np.nan
            rows[-1]["rest_after_top100_mean_rating"] = np.nan
            rows[-1]["mean_diff_top100_minus_rest"] = np.nan
            rows[-1]["mannwhitney_p_top100"] = np.nan
            rows[-1]["cliffs_delta_top100"] = np.nan
        for _, r in top100.iterrows():
            top100_rows.append({
                "genre": g, "rank_in_genre_by_votes": int(len(top100_rows) * 0 + (list(top100.index).index(r.name) + 1)),
                "tconst": r.get("tconst", ""), "primaryTitle": r.get("primaryTitle", ""),
                "startYear": r.get("startYear", np.nan), "numVotes": r.get(votes_col, np.nan),
                "rating": r.get(rating_col, np.nan),
            })
        all_top100[g] = set(top100["tconst"].astype(str).tolist()) if "tconst" in top100.columns else set()
    out = pd.DataFrame(rows)
    if len(out):
        out["mannwhitney_p_holm"] = io.holm_bonferroni(out["mannwhitney_p"].fillna(1.0).to_numpy(float))
        out["top100_p_holm"] = io.holm_bonferroni(out["mannwhitney_p_top100"].fillna(1.0).to_numpy(float))
    t100 = pd.DataFrame(top100_rows)
    # Cross-genre overlap: same title appearing in top 100 of multiple genres
    if len(t100):
        counts = t100.groupby("tconst")["genre"].nunique()
        overlap = {
            "n_genre_top100_lists": int(t100["genre"].nunique()),
            "n_rows_top100": int(len(t100)),
            "n_unique_titles_in_any_top100": int(t100["tconst"].nunique()),
            "n_titles_in_multiple_genre_top100": int((counts > 1).sum()),
            "max_genres_for_one_title": int(counts.max()),
            "top_multi_genre_titles": [
                {"tconst": k, "n_genres": int(v), "genres": "; ".join(t100.loc[t100["tconst"] == k, "genre"].tolist())}
                for k, v in counts.sort_values(ascending=False).head(10).items()
            ],
        }
    else:
        overlap = {}
    return out, t100, overlap


def overall_top_metrics(df: pd.DataFrame, rating_col: str, votes_col: str) -> dict:
    d = df.sort_values(votes_col, ascending=False, kind="mergesort")
    n_top = int(math.ceil(0.10 * len(d)))
    top = d.iloc[:n_top]; rest = d.iloc[n_top:]
    mw = io.mann_whitney_full(top[rating_col].to_numpy(float), rest[rating_col].to_numpy(float))
    sp = io.spearman_full(df[votes_col].astype(float), df[rating_col].astype(float))
    bdiff, blo, bhi, bse = bootstrap_mean_diff_ci(top[rating_col].to_numpy(float), rest[rating_col].to_numpy(float))
    return {
        "n_films": int(len(d)), "n_top10": int(n_top),
        "top10_mean_rating": float(top[rating_col].mean()), "rest90_mean_rating": float(rest[rating_col].mean()),
        "mean_diff": float(top[rating_col].mean() - rest[rating_col].mean()),
        "mean_diff_boot_ci_low": blo, "mean_diff_boot_ci_high": bhi,
        "top10_median_rating": float(top[rating_col].median()), "rest90_median_rating": float(rest[rating_col].median()),
        "mannwhitney_U": mw["U"], "mannwhitney_p": mw["p"], "cliffs_delta": mw["cliffs_delta"],
        "spearman_rho": sp["rho"], "spearman_p": sp["p"], "spearman_ci_low": sp["ci_low"], "spearman_ci_high": sp["ci_high"],
    }


def main() -> None:
    t0 = time.time()
    imdb = io.load_clean_table("imdb_movies")
    prim = imdb.loc[imdb["is_non_adult"] & imdb["has_valid_year"] & imdb["has_genres"] & (imdb["numVotes"] >= 100)].copy()
    assert len(prim) == 148173, len(prim)
    ind, ginfo = io.parse_genres(prim["genres"], sep=",", min_count=30, return_info=True)
    prim = pd.concat([prim, ind], axis=1)
    print(f"RQ10 primary n={len(prim):,}; genres={ind.shape[1]} excluded={ginfo['excluded_sparse']}")

    g10, t100, overlap = genre_top_metrics(prim, ind, "averageRating", "numVotes", "startYear")
    io.safe_csv(g10, OUT / "rq10_genre_top10_vs_rest.csv")
    io.safe_csv(t100, OUT / "rq10_top100_titles_by_genre.csv")
    io.safe_csv(pd.DataFrame([overlap]), OUT / "rq10_top100_crossgenre_overlap_summary.csv")

    ov = overall_top_metrics(prim, "averageRating", "numVotes")
    ov_ols = partial_corr_and_ols(prim, "averageRating", "numVotes", "startYear")
    io.safe_csv(pd.DataFrame([{**ov, **ov_ols}]), OUT / "rq10_overall_top10_and_ols.csv")

    # Sensitivity thresholds overall + rank/top3 comparison per genre
    sens_rows = []
    sens_genre_frames = []
    for nmin in [50, 100, 500, 1000]:
        d = imdb.loc[imdb["is_non_adult"] & imdb["has_valid_year"] & imdb["has_genres"] & (imdb["numVotes"] >= nmin)].copy()
        ind_s, info_s = io.parse_genres(d["genres"], sep=",", min_count=30, return_info=True)
        d = pd.concat([d, ind_s], axis=1)
        gs, _, _ = genre_top_metrics(d, ind_s, "averageRating", "numVotes", "startYear", seed_offset=nmin)
        gs.insert(0, "scope", f"imdb_n{nmin}")
        sens_genre_frames.append(gs)
        o = overall_top_metrics(d, "averageRating", "numVotes")
        o.update({"scope": f"imdb_n{nmin}", "n_genres_included": int(ind_s.shape[1]),
                  "sparse_excluded": str(info_s["excluded_sparse"])})
        sens_rows.append(o)
    sens_tbl = pd.DataFrame(sens_rows)
    io.safe_csv(sens_tbl, OUT / "rq10_sensitivity_thresholds_overall.csv")
    sens_genre = pd.concat(sens_genre_frames, ignore_index=True)
    io.safe_csv(sens_genre, OUT / "rq10_sensitivity_by_genre.csv")

    base = g10.set_index("genre")
    sens_comp = []
    for nmin in [50, 500, 1000]:
        s = sens_genre.loc[sens_genre["scope"] == f"imdb_n{nmin}"].set_index("genre")
        common = base.index.intersection(s.index)
        sp_gap = io.spearman_full(base.loc[common, "mean_diff_top10_minus_rest90"], s.loc[common, "mean_diff_top10_minus_rest90"])
        sp_rho = io.spearman_full(base.loc[common, "spearman_rho_votes_rating"], s.loc[common, "spearman_rho_votes_rating"])
        top3_p = base.loc[common, "mean_diff_top10_minus_rest90"].sort_values(ascending=False).head(3).index.tolist()
        top3_s = s.loc[common, "mean_diff_top10_minus_rest90"].sort_values(ascending=False).head(3).index.tolist()
        sens_comp.append({
            "comparison": f"imdb_n{nmin}_vs_primary", "n_genres_common": int(len(common)),
            "spearman_gap": sp_gap["rho"], "p_gap": sp_gap["p"],
            "spearman_rho_correlation": sp_rho["rho"], "p_rho": sp_rho["p"],
            "top3_gap_primary": "; ".join(top3_p), "top3_gap_sensitivity": "; ".join(top3_s),
            "top3_gap_changed": bool(top3_p != top3_s),
        })
    sens_comp_df = pd.DataFrame(sens_comp)
    io.safe_csv(sens_comp_df, OUT / "rq10_sensitivity_comparison.csv")

    # MovieLens cross-check: unweighted ML mean & entropy vs n_ratings
    ml = io.load_clean_table("ml_film_metrics")
    ml_rows = []
    ml_genre_frames = []
    for nmin in [50, 100]:
        d = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= nmin)].copy()
        ind_ml, info_ml = io.parse_genres(d["imdb_genres"], sep=",", min_count=30, return_info=True)
        d = pd.concat([d, ind_ml], axis=1)
        sp_mean = io.spearman_full(d["n_ratings"].astype(float), d["mean_rating"].astype(float))
        sp_ent = io.spearman_full(d["n_ratings"].astype(float), d["shannon_entropy_normalized"].astype(float))
        # top10 vs rest mean and entropy
        gm, _, _ = genre_top_metrics(d, ind_ml, "mean_rating", "n_ratings", "imdb_startYear", seed_offset=nmin)
        gm.insert(0, "scope", f"ml_n{nmin}")
        ml_genre_frames.append(gm)
        ge, _, _ = genre_top_metrics(d, ind_ml, "shannon_entropy_normalized", "n_ratings", "imdb_startYear", seed_offset=nmin + 1000)
        ge.insert(0, "scope", f"ml_n{nmin}")
        ml_genre_frames.append(ge)
        ov_mean = overall_top_metrics(d, "mean_rating", "n_ratings")
        ov_ent = overall_top_metrics(d, "shannon_entropy_normalized", "n_ratings")
        ml_rows.append({
            "scope": f"ml_n{nmin}", "n_films": int(len(d)),
            "n_genres_included": int(ind_ml.shape[1]), "sparse_excluded": str(info_ml["excluded_sparse"]),
            "spearman_nratings_mean_rating": sp_mean["rho"], "p_mean": sp_mean["p"],
            "ci_mean_low": sp_mean["ci_low"], "ci_mean_high": sp_mean["ci_high"],
            "spearman_nratings_entropy": sp_ent["rho"], "p_entropy": sp_ent["p"],
            "ci_entropy_low": sp_ent["ci_low"], "ci_entropy_high": sp_ent["ci_high"],
            "overall_top10_minus_rest_mean_rating": ov_mean["mean_diff"],
            "overall_top10_minus_rest_entropy": ov_ent["mean_diff"],
        })
    ml_tbl = pd.DataFrame(ml_rows)
    io.safe_csv(ml_tbl, OUT / "rq10_ml_crosscheck_overall.csv")
    io.safe_csv(pd.concat(ml_genre_frames, ignore_index=True), OUT / "rq10_ml_crosscheck_by_genre.csv")

    # Figure
    apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    gp = g10.sort_values("mean_diff_top10_minus_rest90", ascending=True).reset_index(drop=True)
    y = np.arange(len(gp))
    for i, r in gp.iterrows():
        ax.plot([r["rest90_mean_rating"], r["top10_mean_rating"]], [i, i], color="#BBBBBB", lw=1.1, zorder=1)
    ax.scatter(gp["rest90_mean_rating"], y, color=OKABE_ITO["grey"], s=18, label="Remaining 90%", zorder=3, edgecolor="white", linewidth=0.3)
    ax.scatter(gp["top10_mean_rating"], y, color=OKABE_ITO["vermillion"], s=20, marker="D", label="Top 10% most-voted", zorder=4, edgecolor="white", linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(gp["genre"].tolist(), fontsize=6.6)
    ax.set_xlabel("IMDb mean rating (1-10)")
    ax.set_title("(A) Top 10% most-voted vs. remaining 90%", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.0, borderaxespad=0.3)
    ax.axvline(float(prim["averageRating"].mean()), color="#777777", ls=":", lw=0.6)
    ax.text(0.01, 0.99, f"Primary IMDb n={len(prim):,}; dotted line = overall mean", transform=ax.transAxes,
            fontsize=6.5, va="top", ha="left", color="#333333")

    ax2 = fig.add_subplot(gs[0, 1])
    gh = g10.sort_values("spearman_rho_votes_rating", ascending=True).reset_index(drop=True)
    y2 = np.arange(len(gh))
    colors = [OKABE_ITO["blue"] if v >= 0 else OKABE_ITO["vermillion"] for v in gh["spearman_rho_votes_rating"]]
    vals = gh["spearman_rho_votes_rating"].to_numpy(float)
    lo = gh["spearman_ci_low"].to_numpy(float)
    hi = gh["spearman_ci_high"].to_numpy(float)
    ax2.barh(y2, vals, color=colors, height=0.70, edgecolor="white", linewidth=0.4)
    ax2.errorbar(vals, y2, xerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)],
                 fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.6)
    ax2.axvline(0, color="#333333", lw=0.7)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(gh["genre"].tolist(), fontsize=6.5)
    ax2.set_xlabel("Spearman $\\rho$ (numVotes, averageRating)")
    ax2.set_title("(B) Within-genre vote-rating correlation", loc="left", fontweight="bold")
    fig.subplots_adjust(left=0.11, right=0.985, top=0.92, bottom=0.15)
    save_ieee_fig(fig, FIG / "fig_rq10_popularity")
    plt.close(fig)

    # Rank order summary for report / writing
    g10_sorted = g10.sort_values("mean_diff_top10_minus_rest90", ascending=False)
    top3_positive = g10_sorted.head(5)[["genre", "n_films", "mean_diff_top10_minus_rest90", "cliffs_delta", "mannwhitney_p_holm"]].to_dict("records")
    top3_negative = g10_sorted.tail(5)[["genre", "n_films", "mean_diff_top10_minus_rest90", "cliffs_delta", "mannwhitney_p_holm"]].to_dict("records")
    summary = {
        "rq": "RQ10", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "is_non_adult == True AND has_valid_year == True AND has_genres == True AND numVotes >= 100",
            "primary_n": int(len(prim)),
            "genres_included": list(ind.columns), "n_genres_included": int(ind.shape[1]),
            "sparse_excluded": ginfo["excluded_sparse"],
            "top10_definition": "within each genre, ceiling(10% of genre n) titles with highest numVotes vs remaining 90%",
            "top100_definition": "within each genre with n>100, top 100 by numVotes vs remaining titles",
            "multi_genre_note": "Genres overlap: films can belong to multiple genres; each genre-specific top 10% is computed within genre membership.",
        },
        "overall_top10_vs_rest": {**ov, **ov_ols},
        "primary_by_genre": g10.to_dict("records"),
        "top_gap_genres": top3_positive,
        "bottom_gap_genres": top3_negative,
        "top100_crossgenre_overlap": overlap,
        "sensitivity_thresholds_overall": sens_tbl.to_dict("records"),
        "sensitivity_comparison": sens_comp_df.to_dict("records"),
        "movielens_crosscheck_overall": ml_tbl.to_dict("records"),
        "figures": ["fig_rq10_popularity.pdf", "fig_rq10_popularity.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq10_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq10_summary.json", summary)

    print(f"RQ10 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(prim):,}; genres={ind.shape[1]} excluded={ginfo['excluded_sparse']}")
    print("Overall top10 vs rest:", {k: ov[k] for k in ["n_films", "n_top10", "top10_mean_rating", "rest90_mean_rating", "mean_diff", "cliffs_delta", "spearman_rho", "spearman_p"]})
    print("Overall OLS/partial:", {k: ov_ols[k] for k in ["ols_beta_log1p_votes_hc3", "ols_p_hc3", "partial_corr_controlling_decade", "partial_corr_p", "condition_number"]})
    print("By genre sorted by gap:")
    print(g10_sorted[["genre", "n_films", "n_top10", "top10_mean_rating", "rest90_mean_rating", "mean_diff_top10_minus_rest90", "cliffs_delta", "mannwhitney_p_holm", "spearman_rho_votes_rating", "spearman_ci_low", "spearman_ci_high"]].to_string(index=False))
    print("Overlap:", overlap)
    print("Sensitivity overall:\n", sens_tbl[["scope", "n_films", "mean_diff", "cliffs_delta", "spearman_rho", "spearman_p"]].to_string(index=False))
    print("ML crosscheck:\n", ml_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
