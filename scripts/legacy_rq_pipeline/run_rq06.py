"""RQ06: First 12 Months Rating Stabilization (Phase 3 analysis).

Critical zero-month handling: for every surviving movie, months 1..24 are
reindexed strictly before cumulative histogram sums are computed.
"""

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

RQ = "RQ06_12mo_stabilization"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]
BIN_VALUES = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=float)
JSD_BASE_NOTE = "JS divergence uses base-2 logarithms (bits), as implemented in 04_src/metrics.py js_divergence(); range [0,1]."


def cumulative_entropy_norm(cum_bins: np.ndarray, cum_votes: np.ndarray) -> np.ndarray:
    """Vectorized normalized Shannon entropy (base e / ln(10)) for cumulative bins."""
    n_m, n_t, _ = cum_bins.shape
    out = np.full((n_m, n_t), np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = cum_bins / cum_votes[..., None]
        mask = p > 0
        plogp = np.zeros_like(p)
        plogp[mask] = p[mask] * np.log(p[mask])
        h = -plogp.sum(axis=2) / math.log(10.0)
    out = np.where(cum_votes > 0, h, np.nan)
    out = np.where(np.abs(out) < 1e-15, 0.0, out)
    return out


def js_divergence_matrix(p_bins: np.ndarray, p_n: np.ndarray,
                         q_bins: np.ndarray, q_n: np.ndarray) -> np.ndarray:
    """Vectorized JS divergence (base 2) between P (N,T,10) and Q (N,10)."""
    n_m, n_t, _ = p_bins.shape
    out = np.full((n_m, n_t), np.nan, dtype=float)
    q = q_bins / q_n[:, None]
    for t in range(n_t):
        valid = p_n[:, t] > 0
        if not valid.any():
            continue
        p = np.zeros((valid.sum(), 10), dtype=float)
        p[:] = p_bins[valid, t, :] / p_n[valid, t, None]
        qq = q[valid]
        m = 0.5 * (p + qq)
        with np.errstate(divide="ignore", invalid="ignore"):
            term_p = np.where(p > 0, p * np.log2(p / m), 0.0)
            term_q = np.where(qq > 0, qq * np.log2(qq / m), 0.0)
            val = 0.5 * term_p.sum(axis=1) + 0.5 * term_q.sum(axis=1)
        out[valid, t] = np.maximum(val, 0.0)
    return out


def compute_t_stab(abs_drift: np.ndarray, valid_m: np.ndarray, tol: float) -> np.ndarray:
    """First m in 1..12 with valid_m(m) and all abs_drift[m':12] <= tol; else 13."""
    n_m, n_t = abs_drift.shape
    ok = (abs_drift <= tol) & valid_m
    # suffix all-true: ok_suffix[:, t] = all(ok[:, t:])
    suffix = np.ones((n_m, n_t), dtype=bool)
    running = np.ones(n_m, dtype=bool)
    for t in range(n_t - 1, -1, -1):
        running = running & ok[:, t]
        suffix[:, t] = running
    eligible = suffix & valid_m
    any_elig = eligible.any(axis=1)
    first = np.argmax(eligible, axis=1) + 1  # 1-based month
    out = np.where(any_elig, first, 13).astype(int)
    return out


def main() -> None:
    t0 = time.time()
    rh = io.load_clean_table("rq06_monthly_hists")
    joined = io.load_clean_table("ml_movies_joined", usecols=[
        "movieId", "title", "imdb_genres", "imdb_startYear", "imdb_isAdult", "imdb_titleType"])
    cohort_mask = rh["tmdb_eligible_rq06_24mo"] & rh["is_imdb_non_adult_movie"]
    coh = rh.loc[cohort_mask].copy()
    movie_ids = np.sort(coh["movieId"].unique().astype(np.int64))
    n_m = len(movie_ids)
    assert n_m == 7942, n_m
    print(f"RQ06 cohort movies={n_m:,}; rows in cohort={len(coh):,}")

    # Metadata aligned to sorted movie_ids
    meta = joined.set_index("movieId").reindex(movie_ids).reset_index()
    assert meta["movieId"].nunique() == n_m
    blank_genres = int((meta["imdb_genres"].fillna("").str.strip() == "").sum())

    # Build fixed (N,24) grid and (N,24,10) histograms; missing months stay 0.
    month_idx = coh["month"].to_numpy(int) - 1
    assert month_idx.min() >= 0 and month_idx.max() <= 23
    row_idx = pd.Series(np.arange(n_m), index=movie_ids).reindex(coh["movieId"].to_numpy(int)).to_numpy(int)
    bins_vals = coh[io.BIN_COLS].to_numpy(dtype=float)
    votes_vals = coh["n_votes"].to_numpy(dtype=float)
    bins_3d = np.zeros((n_m, 24, 10), dtype=float)
    votes_2d = np.zeros((n_m, 24), dtype=float)
    np.add.at(bins_3d, (row_idx, month_idx), bins_vals)
    np.add.at(votes_2d, (row_idx, month_idx), votes_vals)
    # Consistency checks against raw row sums
    assert np.isclose(votes_2d.sum(), coh["n_votes"].sum())
    assert np.isclose(bins_3d.sum(), coh[io.BIN_COLS].to_numpy(float).sum())

    cum_bins = np.cumsum(bins_3d, axis=1)
    cum_votes = np.cumsum(votes_2d, axis=1)
    assert np.all(cum_votes[:, 23] >= 10), "anchor cum_n(24) must be >=10"
    anchor_bins = cum_bins[:, 23, :]
    anchor_votes = cum_votes[:, 23]
    mean_cum = np.full((n_m, 24), np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_cum = (cum_bins * BIN_VALUES[None, None, :]).sum(axis=2) / cum_votes
    entropy_cum = cumulative_entropy_norm(cum_bins, cum_votes)
    anchor_mean = mean_cum[:, 23]
    anchor_entropy = entropy_cum[:, 23]

    valid_m = cum_votes[:, :12] >= 5.0
    drift = mean_cum[:, :12] - anchor_mean[:, None]
    abs_drift = np.abs(drift)
    jsd_m = js_divergence_matrix(cum_bins[:, :12, :], cum_votes[:, :12], anchor_bins, anchor_votes)
    t10 = compute_t_stab(abs_drift, valid_m, 0.10)
    t05 = compute_t_stab(abs_drift, valid_m, 0.05)

    # Guards and drop reporting
    anchor_dropped = int((cum_votes[:, 23] < 10).sum())
    m1_valid = cum_votes[:, 0] >= 5.0
    valid_all12 = valid_m.all(axis=1)  # equivalent to cum_n(1)>=5
    print(f"Anchor guard drops (<10): {anchor_dropped}; Delta valid (cum_n1>=5): {int(m1_valid.sum()):,}; all 12 months valid: {int(valid_all12.sum()):,}")
    print(f"cum_n1 thresholds: >=5 {int((cum_votes[:,0]>=5).sum()):,}, >=10 {int((cum_votes[:,0]>=10).sum()):,}, >=20 {int((cum_votes[:,0]>=20).sum()):,}, >=30 {int((cum_votes[:,0]>=30).sum()):,}; cum12>=100 {int((cum_votes[:,11]>=100).sum()):,}")

    # Genres associated with cohort movies
    ind, ginfo = io.parse_genres(meta["imdb_genres"], sep=",", min_count=30, return_info=True)
    genre_cols = list(ind.columns)
    assert len(ind) == n_m
    print(f"Genres included ({len(genre_cols)}): {genre_cols}; sparse excluded={ginfo['excluded_sparse']}; blank genre movies={blank_genres}")

    delta_r = mean_cum[:, 11] - mean_cum[:, 0]  # only valid where m1_valid
    delta_valid = m1_valid & (cum_votes[:, 11] >= 5.0)
    assert np.all(delta_valid == m1_valid)

    # Overall monthly table
    month_rows = []
    for mi in range(12):
        valid = valid_m[:, mi]
        d = drift[valid, mi]
        month_rows.append({
            "month": mi + 1, "n_films_valid_cum_n_ge5": int(valid.sum()),
            "n_excluded_cum_n_lt5": int((~valid).sum()),
            "median_drift_vs_anchor": float(np.median(d)),
            "mean_drift_vs_anchor": float(np.mean(d)),
            "median_abs_drift_vs_anchor": float(np.median(abs_drift[valid, mi])),
            "mean_abs_drift_vs_anchor": float(np.mean(abs_drift[valid, mi])),
            "median_jsd_vs_anchor": float(np.nanmedian(jsd_m[valid, mi])),
            "mean_jsd_vs_anchor": float(np.nanmean(jsd_m[valid, mi])),
            "median_cum_mean_rating": float(np.nanmedian(mean_cum[valid, mi])),
            "median_cum_entropy_norm": float(np.nanmedian(entropy_cum[valid, mi])),
        })
    overall_month = pd.DataFrame(month_rows)
    io.safe_csv(overall_month, OUT / "rq06_monthly_overall.csv")

    # Monthly drift by genre
    drift_rows = []
    for g in genre_cols:
        gmask = ind[g].to_numpy(bool)
        for mi in range(12):
            mask = gmask & valid_m[:, mi]
            if mask.sum() == 0:
                continue
            drift_rows.append({
                "genre": g, "month": mi + 1, "n_films_valid": int(mask.sum()),
                "median_drift_vs_anchor": float(np.median(drift[mask, mi])),
                "mean_drift_vs_anchor": float(np.mean(drift[mask, mi])),
                "q1_abs_drift": float(np.quantile(abs_drift[mask, mi], 0.25)),
                "median_abs_drift": float(np.median(abs_drift[mask, mi])),
                "median_jsd_vs_anchor": float(np.nanmedian(jsd_m[mask, mi])),
            })
    drift_by_genre = pd.DataFrame(drift_rows)
    io.safe_csv(drift_by_genre, OUT / "rq06_monthly_drift_by_genre.csv")

    # Delta and T_stab by genre
    delta_rows = []
    for g in genre_cols:
        gmask = ind[g].to_numpy(bool)
        dmask = gmask & delta_valid
        vals = delta_r[dmask]
        n = int(len(vals))
        n_total = int(gmask.sum())
        t10_g = t10[gmask]
        t05_g = t05[gmask]
        w = io.matched_wilcoxon(vals, np.zeros(n))
        stab10 = t10_g[t10_g <= 12]
        delta_rows.append({
            "genre": g, "n_total_genre": n_total,
            "n_delta_cum_n1_ge5": n,
            "mean_delta_r_1_to_12": float(np.mean(vals)) if n else np.nan,
            "sd_delta_r_1_to_12": float(np.std(vals, ddof=1)) if n > 1 else np.nan,
            "median_delta_r_1_to_12": float(np.median(vals)) if n else np.nan,
            "q1_delta": float(np.quantile(vals, 0.25)) if n else np.nan,
            "q3_delta": float(np.quantile(vals, 0.75)) if n else np.nan,
            "iqr_delta": float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)) if n else np.nan,
            "wilcoxon_statistic": w["statistic"], "wilcoxon_p": w["p"],
            "wilcoxon_effect_matched_rank_biserial": w["matched_rank_biserial"],
            "wilcoxon_effect_r_z_over_sqrt_n": w["r_z_over_sqrt_n"],
            "wilcoxon_n_nonzero": w["n_nonzero"],
            "n_tstab_valid": int(len(t10_g)),
            "pct_stabilized_by_m12_tol010": float(100.0 * np.mean(t10_g <= 12)),
            "pct_stabilized_by_m12_tol005": float(100.0 * np.mean(t05_g <= 12)),
            "median_tstab_tol010_all_incl_13": float(np.median(t10_g)),
            "median_tstab_tol010_stabilized_only": float(np.median(stab10)) if len(stab10) else np.nan,
            "median_tstab_tol005_all_incl_13": float(np.median(t05_g)),
        })
    delta_tbl = pd.DataFrame(delta_rows)
    delta_tbl["wilcoxon_p_holm"] = io.holm_bonferroni(delta_tbl["wilcoxon_p"].to_numpy(float))
    io.safe_csv(delta_tbl, OUT / "rq06_delta_by_genre.csv")

    # Overall cohort delta and T_stab summary
    overall = {
        "cohort_n": n_m,
        "anchor_guard_cum24_ge10": int((cum_votes[:, 23] >= 10).sum()),
        "anchor_guard_dropped_cum24_lt10": anchor_dropped,
        "delta_valid_n_cum1_ge5": int(delta_valid.sum()),
        "delta_excluded_n_cum1_lt5": int(n_m - delta_valid.sum()),
        "delta_mean": float(np.mean(delta_r[delta_valid])),
        "delta_median": float(np.median(delta_r[delta_valid])),
        "delta_q1": float(np.quantile(delta_r[delta_valid], 0.25)),
        "delta_q3": float(np.quantile(delta_r[delta_valid], 0.75)),
        "delta_wilcoxon_vs_zero": io.matched_wilcoxon(delta_r[delta_valid], np.zeros(int(delta_valid.sum()))),
        "tstab_tol010_pct_by_m12": float(100.0 * np.mean(t10 <= 12)),
        "tstab_tol010_median_all_incl_13": float(np.median(t10)),
        "tstab_tol010_median_stabilized_only": float(np.median(t10[t10 <= 12])) if np.any(t10 <= 12) else np.nan,
        "tstab_tol010_n_did_not_stabilize": int((t10 > 12).sum()),
        "tstab_tol005_pct_by_m12": float(100.0 * np.mean(t05 <= 12)),
        "tstab_tol005_median_all_incl_13": float(np.median(t05)),
        "tstab_tol005_median_stabilized_only": float(np.median(t05[t05 <= 12])) if np.any(t05 <= 12) else np.nan,
        "anchor_mean_rating_mean": float(np.nanmean(anchor_mean)),
        "anchor_entropy_norm_mean": float(np.nanmean(anchor_entropy)),
        "tstab_tol010_counts": {str(k): int((t10 == k).sum()) for k in range(1, 14)},
        "jsd_base_note": JSD_BASE_NOTE,
    }

    # Kruskal-Wallis across genres on delta and T_stab (overlapping memberships)
    delta_groups = [delta_r[ind[g].to_numpy(bool) & delta_valid] for g in genre_cols]
    t10_groups = [t10[ind[g].to_numpy(bool)] for g in genre_cols]
    kw_delta = io.kruskal_full(delta_groups)
    kw_t10 = io.kruskal_full(t10_groups)

    # Sensitivity thresholds
    scopes = [
        ("primary_cohort", np.ones(n_m, dtype=bool), "Primary tmdb_eligible_rq06_24mo & is_imdb_non_adult_movie"),
        ("month1_ge20", cum_votes[:, 0] >= 20, "Month 1 cumulative ratings >= 20"),
        ("month1_ge30", cum_votes[:, 0] >= 30, "Month 1 cumulative ratings >= 30"),
        ("cum12_ge100", cum_votes[:, 11] >= 100, "Cumulative Months 1-12 ratings >= 100"),
        ("delta_month1_ge10", cum_votes[:, 0] >= 10, "Delta subset: Month 1 >= 10"),
        ("delta_month1_ge20", cum_votes[:, 0] >= 20, "Delta subset: Month 1 >= 20"),
        ("delta_month1_ge30", cum_votes[:, 0] >= 30, "Delta subset: Month 1 >= 30"),
    ]
    thresh_rows = []
    genre_thresh_rows = []
    for name, mask, desc in scopes:
        dvals = delta_r[mask & delta_valid]
        tvals = t10[mask]
        t05vals = t05[mask]
        thresh_rows.append({
            "scope": name, "description": desc, "n_movies": int(mask.sum()),
            "n_delta_valid": int((mask & delta_valid).sum()),
            "delta_mean": float(np.mean(dvals)) if len(dvals) else np.nan,
            "delta_median": float(np.median(dvals)) if len(dvals) else np.nan,
            "pct_stabilized_tol010": float(100.0 * np.mean(tvals <= 12)) if len(tvals) else np.nan,
            "median_tstab_tol010_incl_13": float(np.median(tvals)) if len(tvals) else np.nan,
            "pct_stabilized_tol005": float(100.0 * np.mean(t05vals <= 12)) if len(t05vals) else np.nan,
        })
        for g in genre_cols:
            gm = mask & ind[g].to_numpy(bool)
            gd = delta_r[gm & delta_valid]
            gt = t10[gm]
            genre_thresh_rows.append({
                "scope": name, "genre": g, "n_total_genre": int(gm.sum()),
                "n_delta_valid": int(len(gd)),
                "delta_mean": float(np.mean(gd)) if len(gd) else np.nan,
                "delta_median": float(np.median(gd)) if len(gd) else np.nan,
                "pct_stabilized_tol010": float(100.0 * np.mean(gt <= 12)) if len(gt) else np.nan,
                "median_tstab_tol010_incl_13": float(np.median(gt)) if len(gt) else np.nan,
            })
    sens_overall = pd.DataFrame(thresh_rows)
    sens_genre = pd.DataFrame(genre_thresh_rows)
    io.safe_csv(sens_overall, OUT / "rq06_sensitivity_thresholds_overall.csv")
    io.safe_csv(sens_genre, OUT / "rq06_sensitivity_thresholds_by_genre.csv")

    # Verify pre-flight intersection counts
    assert int((cum_votes[:, 0] >= 20).sum()) == 2097
    assert int((cum_votes[:, 0] >= 30).sum()) == 1597
    assert int((cum_votes[:, 11] >= 100).sum()) == 3552

    # Figure
    apply_ieee_style()
    major = sorted(genre_cols, key=lambda g: int(ind[g].sum()), reverse=True)[:7]
    palette = [OKABE_ITO[k] for k in ["blue", "orange", "bluish_green", "vermillion", "sky_blue", "reddish_purple", "black"]]
    fig = plt.figure(figsize=(7.16, 5.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.36)
    ax1 = fig.add_subplot(gs[0, 0])
    for ci, g in enumerate(major):
        sub = drift_by_genre[drift_by_genre["genre"] == g].sort_values("month")
        ax1.plot(sub["month"], sub["median_drift_vs_anchor"], marker="o", ms=2.6, lw=1.0,
                 color=palette[ci], label=g)
    ax1.axhline(0, color="#222222", lw=0.8, ls="--")
    ax1.set_xticks(range(1, 13))
    ax1.set_xlabel("Months since release (cumulative window 1..m)")
    ax1.set_ylabel("Median cumulative mean minus Month-24 anchor")
    ax1.set_title("(A) Monthly cumulative drift vs anchor", loc="left", fontweight="bold")
    ax1.legend(loc="best", fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=0.6)

    ax2 = fig.add_subplot(gs[0, 1])
    dplot = delta_tbl.sort_values("median_delta_r_1_to_12", ascending=True).reset_index(drop=True)
    ypos = np.arange(len(dplot))
    for yi, r in dplot.iterrows():
        ax2.plot([r["q1_delta"], r["q3_delta"]], [yi, yi], color="#888888", lw=0.8, zorder=1)
        ax2.plot([r["median_delta_r_1_to_12"]], [yi], marker="o", ms=3.2,
                 color=OKABE_ITO["blue"], zorder=3)
    ax2.axvline(0, color="#222222", lw=0.8, ls="--")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([f"{r['genre']} ({r['pct_stabilized_by_m12_tol010']:.0f}%)" for _, r in dplot.iterrows()], fontsize=6.5)
    ax2.set_xlabel("Delta mean rating: Month 12 minus Month 1\n(dot = median, bar = IQR; label = % stabilized by M12 at +/-0.10)")
    ax2.set_title("(B) First-year rating shift by genre", loc="left", fontweight="bold")
    ax2.margins(y=0.02)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.91, bottom=0.17)
    save_ieee_fig(fig, FIG / "fig_rq06_stabilization")
    plt.close(fig)

    # Headline results sorted
    top_shift = delta_tbl.sort_values("median_delta_r_1_to_12", ascending=False).head(5)[
        ["genre", "n_delta_cum_n1_ge5", "median_delta_r_1_to_12", "mean_delta_r_1_to_12",
         "pct_stabilized_by_m12_tol010", "wilcoxon_p", "wilcoxon_p_holm"]].to_dict("records")
    bottom_shift = delta_tbl.sort_values("median_delta_r_1_to_12", ascending=True).head(5)[
        ["genre", "n_delta_cum_n1_ge5", "median_delta_r_1_to_12", "mean_delta_r_1_to_12",
         "pct_stabilized_by_m12_tol010", "wilcoxon_p", "wilcoxon_p_holm"]].to_dict("records")

    summary = {
        "rq": "RQ06", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "tmdb_eligible_rq06_24mo == True AND is_imdb_non_adult_movie == True",
            "cohort_n_movies": n_m,
            "rows_in_cohort": int(len(coh)),
            "zero_month_reindexing": "Every movie reindexed strictly months 1..24 before cumulative bin sums; missing months count as 0 votes.",
            "genre_source": "imdb_genres comma-separated from ml_movies_joined",
            "genres_included": genre_cols, "n_genres_included": len(genre_cols),
            "sparse_excluded": ginfo["excluded_sparse"],
            "movies_with_blank_genre": blank_genres,
            "anchor_guard_cum24_ge10": "verified for all cohort movies" if anchor_dropped == 0 else f"{n_m - anchor_dropped} passed; {anchor_dropped} dropped",
            "monthly_guard_cum_n_ge5": "Per-month stats require cumulative n>=5; Delta_r requires cum_n(1)>=5. T_stab uses months with cum_n>=5.",
            "js_divergence_base": JSD_BASE_NOTE,
            "multi_genre_note": "Genres are non-mutually-exclusive; per-genre samples overlap and tests use overlapping film membership.",
        },
        "overall": overall,
        "monthly_overall": overall_month.to_dict("records"),
        "monthly_drift_by_genre": drift_by_genre.to_dict("records"),
        "delta_by_genre": delta_tbl.to_dict("records"),
        "kruskal_delta_across_genres": kw_delta,
        "kruskal_tstab_tol010_across_genres": kw_t10,
        "sensitivity_overall": sens_overall.to_dict("records"),
        "sensitivity_by_genre": sens_genre.to_dict("records"),
        "headline": {
            "top5_positive_delta_genres": top_shift,
            "top5_negative_delta_genres": bottom_shift,
            "wilcoxon_delta_holm_significant_genres": delta_tbl.loc[delta_tbl["wilcoxon_p_holm"] < 0.05, "genre"].tolist(),
        },
        "figures": ["fig_rq06_stabilization.pdf", "fig_rq06_stabilization.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq06_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq06_summary.json", summary)

    print(f"RQ06 complete in {summary['runtime_seconds']}s")
    print("Overall cohort summary:")
    for k in ["cohort_n", "delta_valid_n_cum1_ge5", "delta_mean", "delta_median", "delta_q1", "delta_q3",
              "tstab_tol010_pct_by_m12", "tstab_tol010_median_all_incl_13",
              "tstab_tol010_median_stabilized_only", "tstab_tol010_n_did_not_stabilize",
              "tstab_tol005_pct_by_m12", "tstab_tol005_median_all_incl_13",
              "anchor_mean_rating_mean", "anchor_entropy_norm_mean"]:
        print(f"  {k}: {overall[k]}")
    print("Overall delta Wilcoxon vs 0:", overall["delta_wilcoxon_vs_zero"])
    print(f"KW delta across genres: H={kw_delta['H']:.2f}, p={io.fmt_p(kw_delta['p'])}, eps2={kw_delta['epsilon_squared']:.4f}; KW Tstab: H={kw_t10['H']:.2f}, p={io.fmt_p(kw_t10['p'])}, eps2={kw_t10['epsilon_squared']:.4f}")
    print("Sensitivity overall:")
    print(sens_overall.to_string(index=False))
    print("Top delta genres:")
    print(delta_tbl.sort_values("median_delta_r_1_to_12", ascending=False)[
        ["genre", "n_delta_cum_n1_ge5", "median_delta_r_1_to_12", "mean_delta_r_1_to_12",
         "pct_stabilized_by_m12_tol010", "median_tstab_tol010_all_incl_13", "wilcoxon_p_holm"]].head(10).to_string(index=False))
    print("Bottom delta genres:")
    print(delta_tbl.sort_values("median_delta_r_1_to_12", ascending=True)[
        ["genre", "n_delta_cum_n1_ge5", "median_delta_r_1_to_12", "mean_delta_r_1_to_12",
         "pct_stabilized_by_m12_tol010", "median_tstab_tol010_all_incl_13", "wilcoxon_p_holm"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
