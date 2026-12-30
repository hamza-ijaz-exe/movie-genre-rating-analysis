"""RQ07: Extreme High (>=8.0) vs. Extreme Low (<=4.0) Share (Phase 3)."""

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

RQ = "RQ07_high_vs_low_share"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]
LOW_CUT = 4.0
HIGH_CUT = 8.0


def genre_stats(df: pd.DataFrame, genre_cols: list[str], y_low: np.ndarray, y_high: np.ndarray,
                scope: str) -> pd.DataFrame:
    rows = []
    n_total = len(df)
    c_low = int(y_low.sum()); c_high = int(y_high.sum())
    for g in genre_cols:
        mask = df[g].to_numpy() == 1
        n = int(mask.sum())
        kl = int(y_low[mask].sum()); kh = int(y_high[mask].sum())
        sl = kl / n if n else np.nan; sh = kh / n if n else np.nan
        lci = io.wilson_ci(kl, n); hci = io.wilson_ci(kh, n)
        ratio = (sl / sh) if (np.isfinite(sh) and sh > 0) else np.nan
        # per-genre chi-square vs rest for low and high (multi-genre membership -> interpret as association, not independent partition)
        def chi2_p(a_in: int, n_in: int, a_all: int, n_all: int) -> float:
            a_out = a_all - a_in; n_out = n_all - n_in
            if n_out <= 0:
                return np.nan
            table = np.array([[a_in, n_in - a_in], [a_out, n_out - a_out]], dtype=float)
            if table.sum(axis=0).min() == 0 or table.sum(axis=1).min() == 0:
                return np.nan
            try:
                return float(stats.chi2_contingency(table, correction=False).pvalue)
            except Exception:
                return np.nan
        rows.append({
            "scope": scope, "genre": g, "n": n,
            "count_le_4_0": kl, "share_le_4_0": sl,
            "share_le_4_0_ci_low": lci[0], "share_le_4_0_ci_high": lci[1],
            "count_ge_8_0": kh, "share_ge_8_0": sh,
            "share_ge_8_0_ci_low": hci[0], "share_ge_8_0_ci_high": hci[1],
            "low_to_high_ratio": ratio,
            "chi2_low_p": chi2_p(kl, n, c_low, n_total),
            "chi2_high_p": chi2_p(kh, n, c_high, n_total),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["chi2_low_p_holm"] = io.holm_bonferroni(out["chi2_low_p"].fillna(1.0).to_numpy(float))
        out["chi2_high_p_holm"] = io.holm_bonferroni(out["chi2_high_p"].fillna(1.0).to_numpy(float))
    return out


def fit_logit(df: pd.DataFrame, genre_cols: list[str], y: np.ndarray, outcome_label: str):
    """Logistic y ~ genre indicators + release decade + log1p(numVotes), HC3 robust SE."""
    import statsmodels.api as sm
    d = df.loc[np.isfinite(df["startYear"].to_numpy(float))].copy()
    yy = y[np.isfinite(df["startYear"].to_numpy(float))]
    n_total = len(d)
    dropped_sep = []
    kept_genres = []
    for g in genre_cols:
        mask = d[g].to_numpy() == 1
        c1 = int(yy[mask].sum()); n1 = int(mask.sum())
        if c1 == 0 or c1 == n1:
            dropped_sep.append({"genre": g, "count_outcome": c1, "n_genre": n1, "reason": "zero variation / separation"})
        else:
            kept_genres.append(g)
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    # decade dummies, drop earliest
    dec = (np.floor(d["startYear"].to_numpy(float) / 10.0) * 10.0).astype(int)
    dec_s = pd.Series([f"d{v}" for v in dec], index=d.index)
    dm = pd.get_dummies(dec_s, prefix="dec", dtype=float)
    dm_cols = sorted(dm.columns.tolist())
    dm = dm[dm_cols]
    decade_dropped = dm_cols[0]
    if len(dm_cols) > 1:
        X = pd.concat([X, dm[dm_cols[1:]]], axis=1)
    # genre indicators excluding a reference (most frequent among kept genres)
    ref = max(kept_genres, key=lambda g: int((d[g] == 1).sum())) if kept_genres else None
    for g in kept_genres:
        if g == ref:
            continue
        X[f"genre_{g}"] = d[g].astype(float)
    X["log1p_numVotes"] = np.log1p(d["numVotes"].astype(float))
    Xc, dropped_col, diag = io.drop_collinear_columns(X)
    fit_ok = True
    error_msg = None
    try:
        # Newton-Raphson hits maxiter on this near-flat, high-condition design;
        # L-BFGS converges to the same MLE (verified llf delta < 1e-4 vs BFGS).
        model = sm.Logit(yy.astype(float), Xc.to_numpy(float)).fit(
            disp=0, cov_type="HC3", method="lbfgs", maxiter=1000, pgtol=1e-6)
        if not bool(getattr(model, "mle_retvals", {}).get("converged", True)):
            model = sm.Logit(yy.astype(float), Xc.to_numpy(float)).fit(
                disp=0, cov_type="HC3", method="bfgs", maxiter=1000, gtol=1e-6)
    except Exception as exc:  # separation fallback: drop problem genres if any, then retry; log exact error
        fit_ok = False
        error_msg = str(exc)
        model = None
    if model is None:
        # fallback without genre indicators (still logs)
        X2 = Xc[[c for c in Xc.columns if not c.startswith("genre_")]]
        model = sm.Logit(yy.astype(float), X2.to_numpy(float)).fit(
            disp=0, cov_type="HC3", method="lbfgs", maxiter=1000, pgtol=1e-6)
        Xc = X2
        dropped_sep.append({"note": "all genre indicators dropped after Logit failure", "error": error_msg})
    names = list(Xc.columns)
    params = np.asarray(model.params, dtype=float)
    bse = np.asarray(model.bse, dtype=float)
    conf = np.asarray(model.conf_int(alpha=0.05), dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    coef = pd.DataFrame({
        "outcome": outcome_label, "term": names, "coef_logit": params,
        "std_err_hc3": bse, "z": params / bse, "p": pvals,
        "odds_ratio": np.exp(params), "or_ci_low": np.exp(conf[:, 0]),
        "or_ci_high": np.exp(conf[:, 1]), "n_model": n_total,
    })
    gm = coef["term"].str.startswith("genre_")
    coef["p_holm_genre_terms"] = np.nan
    if gm.any():
        coef.loc[gm, "p_holm_genre_terms"] = io.holm_bonferroni(coef.loc[gm, "p"].to_numpy(float))
    info = {
        "outcome": outcome_label, "n": n_total, "n_outcome_events": int(yy.sum()),
        "converged": bool(getattr(model, "mle_retvals", {}).get("converged", True)),
        "fit_ok_with_all_requested_genres": fit_ok, "error_if_any": error_msg,
        "genre_reference": ref, "genres_entered": [g for g in kept_genres if g != ref],
        "separation_dropped": dropped_sep, "collinear_dropped": dropped_col,
        "decade_reference_dropped": decade_dropped, "design_rank_before": diag["rank_before"],
        "design_rank_after": diag["rank_after"], "condition_number": diag["condition_number_after"],
        "pseudo_r2_mcfadden": float(model.prsquared),
        "llr_p": float(model.llr_pvalue),
    }
    return coef, info


def build_primary_scope(imdb: pd.DataFrame, n_min: int):
    d = imdb.loc[imdb["is_non_adult"] & imdb["has_valid_year"] & imdb["has_genres"] & (imdb["numVotes"] >= n_min)].copy()
    return d


def main() -> None:
    t0 = time.time()
    imdb = io.load_clean_table("imdb_movies")
    prim = build_primary_scope(imdb, 1000).copy()
    assert len(prim) == 49744, len(prim)
    ind, ginfo = io.parse_genres(prim["genres"], sep=",", min_count=30, return_info=True)
    genre_cols = list(ind.columns)
    prim = pd.concat([prim, ind], axis=1)
    y_low = (prim["averageRating"] <= LOW_CUT).to_numpy(bool)
    y_high = (prim["averageRating"] >= HIGH_CUT).to_numpy(bool)
    print(f"RQ07 primary n={len(prim):,}; low<=4.0={int(y_low.sum()):,} ({100*y_low.mean():.2f}%); high>=8.0={int(y_high.sum()):,} ({100*y_high.mean():.2f}%); genres={len(genre_cols)} excluded={ginfo['excluded_sparse']}")

    prim_stats = genre_stats(prim, genre_cols, y_low, y_high, "primary_imdb_n1000")
    io.safe_csv(prim_stats, OUT / "rq07_primary_by_genre.csv")

    # Omnibus Kruskal-Wallis across genre groups on binary outcomes (multi-genre-aware; per-genre chi2 also reported)
    kw_low = io.kruskal_full([y_low[ind[g].to_numpy(bool)] for g in genre_cols])
    kw_high = io.kruskal_full([y_high[ind[g].to_numpy(bool)] for g in genre_cols])

    # Logistic models
    coef_low, info_low = fit_logit(prim, genre_cols, y_low, "low_rating_le_4_0")
    coef_high, info_high = fit_logit(prim, genre_cols, y_high, "high_rating_ge_8_0")
    io.safe_csv(coef_low, OUT / "rq07_logit_low_le4.csv")
    io.safe_csv(coef_high, OUT / "rq07_logit_high_ge8.csv")

    # Sensitivity numVotes thresholds
    sens_rows = []
    sens_by_genre_frames = []
    for n_min in [100, 500, 1000, 5000]:
        d = build_primary_scope(imdb, n_min).copy()
        ind_s, info_s = io.parse_genres(d["genres"], sep=",", min_count=30, return_info=True)
        d = pd.concat([d, ind_s], axis=1)
        gcols_s = list(ind_s.columns)
        yl = (d["averageRating"] <= LOW_CUT).to_numpy(bool); yh = (d["averageRating"] >= HIGH_CUT).to_numpy(bool)
        st = genre_stats(d, gcols_s, yl, yh, f"imdb_n{n_min}")
        sens_by_genre_frames.append(st)
        sens_rows.append({
            "scope": f"imdb_n{n_min}", "n_movies": int(len(d)),
            "n_genres_included": len(gcols_s),
            "sparse_excluded": str(info_s["excluded_sparse"]),
            "count_low": int(yl.sum()), "share_low": float(yl.mean()),
            "count_high": int(yh.sum()), "share_high": float(yh.mean()),
            "low_to_high_ratio": float(yl.mean() / yh.mean()) if yh.mean() > 0 else np.nan,
        })
    sens_tbl = pd.DataFrame(sens_rows)
    io.safe_csv(sens_tbl, OUT / "rq07_sensitivity_thresholds_overall.csv")
    sens_genre = pd.concat(sens_by_genre_frames, ignore_index=True)
    io.safe_csv(sens_genre, OUT / "rq07_sensitivity_by_genre.csv")

    # Compare sensitivity vs primary top extremes / rank
    base = prim_stats.set_index("genre")
    sens_comp = []
    for n_min in [100, 500, 5000]:
        s = sens_genre[sens_genre["scope"] == f"imdb_n{n_min}"].set_index("genre")
        common = base.index.intersection(s.index)
        sp_low = io.spearman_full(base.loc[common, "share_le_4_0"], s.loc[common, "share_le_4_0"])
        sp_high = io.spearman_full(base.loc[common, "share_ge_8_0"], s.loc[common, "share_ge_8_0"])
        top3_low_p = base["share_le_4_0"].sort_values(ascending=False).head(3).index.tolist()
        top3_low_s = s["share_le_4_0"].sort_values(ascending=False).head(3).index.tolist()
        top3_high_p = base["share_ge_8_0"].sort_values(ascending=False).head(3).index.tolist()
        top3_high_s = s["share_ge_8_0"].sort_values(ascending=False).head(3).index.tolist()
        sens_comp.append({
            "comparison": f"imdb_n{n_min}_vs_primary", "n_genres_common": int(len(common)),
            "spearman_low_share": sp_low["rho"], "p_low": sp_low["p"],
            "spearman_high_share": sp_high["rho"], "p_high": sp_high["p"],
            "top3_low_primary": "; ".join(top3_low_p), "top3_low_sens": "; ".join(top3_low_s),
            "top3_low_changed": bool(top3_low_p != top3_low_s),
            "top3_high_primary": "; ".join(top3_high_p), "top3_high_sens": "; ".join(top3_high_s),
            "top3_high_changed": bool(top3_high_p != top3_high_s),
        })
    sens_comp_df = pd.DataFrame(sens_comp)
    io.safe_csv(sens_comp_df, OUT / "rq07_sensitivity_comparison.csv")

    # MovieLens cross-check: mean * 2 scaled to 1-10
    ml = io.load_clean_table("ml_film_metrics", usecols=[
        "movieId", "mean_rating", "n_ratings", "is_imdb_non_adult_movie", "imdb_genres"])
    mlp = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)].copy()
    assert len(mlp) == 11621, len(mlp)
    mlp["ml_mean_scaled_1_10"] = mlp["mean_rating"] * 2.0
    yl_ml = (mlp["ml_mean_scaled_1_10"] <= LOW_CUT).to_numpy(bool)
    yh_ml = (mlp["ml_mean_scaled_1_10"] >= HIGH_CUT).to_numpy(bool)
    ind_ml, info_ml = io.parse_genres(mlp["imdb_genres"], sep=",", min_count=30, return_info=True)
    gcols_ml = list(ind_ml.columns)
    mlp = pd.concat([mlp, ind_ml], axis=1)
    ml_stats = genre_stats(mlp, gcols_ml, yl_ml, yh_ml, "movielens_n100_scaled_x2")
    io.safe_csv(ml_stats, OUT / "rq07_ml_crosscheck_by_genre.csv")
    # compare ML per-genre shares to IMDb primary
    m = prim_stats[["genre", "share_le_4_0", "share_ge_8_0"]].merge(
        ml_stats[["genre", "share_le_4_0", "share_ge_8_0"]], on="genre", suffixes=("_imdb", "_ml"))
    sp_ml_low = io.spearman_full(m["share_le_4_0_imdb"], m["share_le_4_0_ml"])
    sp_ml_high = io.spearman_full(m["share_ge_8_0_imdb"], m["share_ge_8_0_ml"])
    ml_cross = {
        "n_movies_ml": int(len(mlp)),
        "ml_sparse_excluded": info_ml["excluded_sparse"],
        "ml_count_low": int(yl_ml.sum()), "ml_share_low": float(yl_ml.mean()),
        "ml_count_high": int(yh_ml.sum()), "ml_share_high": float(yh_ml.mean()),
        "genre_share_corr_low": sp_ml_low, "genre_share_corr_high": sp_ml_high,
        "n_genres_common": int(len(m)),
        "note": "MovieLens mean rating (0.5-5.0) multiplied by 2 to place on the 1-10 scale; thresholds <=4.0 / >=8.0 applied to scaled mean.",
    }

    # Figure: butterfly back-to-back bars with Wilson 95% CI, sorted by <=4.0 risk descending
    apply_ieee_style()
    fp = prim_stats.sort_values("share_le_4_0", ascending=False).reset_index(drop=True)
    # Plot top-to-bottom sorted: highest low risk at top
    fp_plot = fp.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(fp_plot))
    fig, ax = plt.subplots(figsize=(7.16, 5.8))
    low_pct = fp_plot["share_le_4_0"].to_numpy(float) * 100
    low_lo = fp_plot["share_le_4_0_ci_low"].to_numpy(float) * 100
    low_hi = fp_plot["share_le_4_0_ci_high"].to_numpy(float) * 100
    high_pct = fp_plot["share_ge_8_0"].to_numpy(float) * 100
    high_lo = fp_plot["share_ge_8_0_ci_low"].to_numpy(float) * 100
    high_hi = fp_plot["share_ge_8_0_ci_high"].to_numpy(float) * 100
    ax.barh(y, -low_pct, color=OKABE_ITO["vermillion"], height=0.70, label="Low: rating <= 4.0", edgecolor="white", linewidth=0.4)
    ax.barh(y, high_pct, color=OKABE_ITO["blue"], height=0.70, label="High: rating >= 8.0", edgecolor="white", linewidth=0.4)
    ax.errorbar(-low_pct, y, xerr=[low_hi - low_pct, np.maximum(low_pct - low_lo, 0)], fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.6)
    ax.errorbar(high_pct, y, xerr=[np.maximum(high_pct - high_lo, 0), high_hi - high_pct], fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.6)
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g} (n={int(n):,})" for g, n in zip(fp_plot["genre"], fp_plot["n"])], fontsize=6.5)
    maxval = max(low_hi.max(), high_hi.max()) * 1.08
    ax.set_xlim(-maxval, maxval)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{abs(t):.0f}" for t in ticks])
    ax.set_xlabel("Share of films (%)    <- Low (<=4.0)    |    High (>=8.0) ->")
    ax.set_title("Extreme low vs. extreme high rating share by genre (IMDb n>=1,000)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.2, borderaxespad=0.3)
    ax.text(0.01, 0.01, "Bars: share; whiskers: Wilson 95% CI; sorted by low (<=4.0) share.", transform=ax.transAxes,
            fontsize=6.5, va="bottom", ha="left", color="#333333")
    ax.margins(y=0.01)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.93, bottom=0.12)
    save_ieee_fig(fig, FIG / "fig_rq07_high_low_tiers")
    plt.close(fig)

    # Headline summaries
    lowest_risk = fp.sort_values("share_le_4_0", ascending=True).head(5)[
        ["genre", "n", "share_le_4_0", "share_le_4_0_ci_low", "share_le_4_0_ci_high",
         "share_ge_8_0", "low_to_high_ratio"]].to_dict("records")
    highest_low_risk = fp.sort_values("share_le_4_0", ascending=False).head(5)[
        ["genre", "n", "share_le_4_0", "share_ge_8_0", "low_to_high_ratio", "chi2_low_p_holm"]].to_dict("records")
    highest_high = fp.sort_values("share_ge_8_0", ascending=False).head(5)[
        ["genre", "n", "share_ge_8_0", "share_le_4_0", "low_to_high_ratio"]].to_dict("records")
    highest_ratio = fp.replace([np.inf, -np.inf], np.nan).dropna(subset=["low_to_high_ratio"]).sort_values("low_to_high_ratio", ascending=False).head(5)[
        ["genre", "n", "share_le_4_0", "share_ge_8_0", "low_to_high_ratio"]].to_dict("records")

    summary = {
        "rq": "RQ07", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "is_non_adult == True AND has_valid_year == True AND has_genres == True AND numVotes >= 1,000",
            "primary_n": int(len(prim)),
            "outcome_definitions": {"low": "averageRating <= 4.0", "high": "averageRating >= 8.0"},
            "primary_count_low": int(y_low.sum()), "primary_share_low": float(y_low.mean()),
            "primary_count_high": int(y_high.sum()), "primary_share_high": float(y_high.mean()),
            "genres_included": genre_cols, "n_genres_included": len(genre_cols),
            "sparse_excluded": ginfo["excluded_sparse"],
            "multi_genre_note": "Genre indicators are non-mutually-exclusive; per-genre n overlap, so standard global chi-square independence across genre rows is not valid; per-genre 2x2 chi-square associations and multi-genre-aware Kruskal-Wallis omnibus tests are reported.",
        },
        "primary_by_genre": prim_stats.to_dict("records"),
        "omnibus_kw_low": kw_low, "omnibus_kw_high": kw_high,
        "logit_low": info_low, "logit_high": info_high,
        "sensitivity_thresholds": sens_tbl.to_dict("records"),
        "sensitivity_comparison": sens_comp_df.to_dict("records"),
        "movielens_crosscheck": ml_cross,
        "headline": {
            "lowest_low_share_genres": lowest_risk,
            "highest_low_share_genres": highest_low_risk,
            "highest_high_share_genres": highest_high,
            "highest_low_to_high_ratio_genres": highest_ratio,
        },
        "figures": ["fig_rq07_high_low_tiers.pdf", "fig_rq07_high_low_tiers.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq07_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq07_summary.json", summary)

    print(f"RQ07 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(prim):,}; low={int(y_low.sum()):,} ({100*y_low.mean():.2f}%), high={int(y_high.sum()):,} ({100*y_high.mean():.2f}%)")
    print(f"KW low: H={kw_low['H']:.2f}, p={io.fmt_p(kw_low['p'])}, eps2={kw_low['epsilon_squared']:.4f}; KW high: H={kw_high['H']:.2f}, p={io.fmt_p(kw_high['p'])}, eps2={kw_high['epsilon_squared']:.4f}")
    print("Logit low:", info_low["n"], "events", info_low["n_outcome_events"], "dropped separation", info_low["separation_dropped"], "converged", info_low["converged"])
    print("Logit high:", info_high["n"], "events", info_high["n_outcome_events"], "dropped separation", info_high["separation_dropped"], "converged", info_high["converged"])
    print("Logit low genre terms (top OR):")
    gl = coef_low[coef_low["term"].str.startswith("genre_")].sort_values("odds_ratio", ascending=False)
    print(gl[["term", "odds_ratio", "or_ci_low", "or_ci_high", "p", "p_holm_genre_terms"]].head(8).to_string(index=False))
    print("Logit high genre terms (top OR):")
    gh = coef_high[coef_high["term"].str.startswith("genre_")].sort_values("odds_ratio", ascending=False)
    print(gh[["term", "odds_ratio", "or_ci_low", "or_ci_high", "p", "p_holm_genre_terms"]].head(8).to_string(index=False))
    print("Sensitivity:")
    print(sens_tbl.to_string(index=False))
    print(sens_comp_df.to_string(index=False))
    print("ML crosscheck:", ml_cross)


if __name__ == "__main__":
    main()
