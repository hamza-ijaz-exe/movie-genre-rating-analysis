"""RQ09: Movie Runtime vs. Average Rating & Skewness (Phase 3 analysis)."""

from __future__ import annotations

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

RQ = "RQ09_runtime_skewness"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]

BIN_LABELS = ["40-75", "76-90", "91-105", "106-120", "121-135", "136-150", "151-180", "181-240"]
BIN_EDGES = [39.999, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0, 180.0, 240.0]
RUNTIME_CENTER = 120.0
RUNTIME_SCALE = 10.0  # predictor = (runtime - 120) / 10, i.e., per 10 minutes


def add_bin(df: pd.DataFrame, col: str = "runtime") -> pd.Series:
    return pd.cut(df[col].astype(float), bins=BIN_EDGES, labels=BIN_LABELS, ordered=True)


def binned_overall(df: pd.DataFrame, rating_col: str, runtime_col: str, label: str,
                   skew_col: str | None = "skewness_adj_fp",
                   entropy_col: str | None = "shannon_entropy_normalized") -> pd.DataFrame:
    d = df.copy()
    d["runtime_bin"] = add_bin(d, runtime_col)
    rows = []
    for b in BIN_LABELS:
        sub = d.loc[d["runtime_bin"].astype(str) == b]
        r = {
            "scope": label, "runtime_bin": b, "n_films": int(len(sub)),
            "mean_rating": float(sub[rating_col].mean()) if len(sub) else np.nan,
            "median_rating": float(sub[rating_col].median()) if len(sub) else np.nan,
            "sd_rating": float(sub[rating_col].std(ddof=1)) if len(sub) > 1 else np.nan,
        }
        if skew_col and skew_col in sub.columns:
            r["mean_skewness"] = float(sub[skew_col].mean(skipna=True)) if len(sub) else np.nan
            r["median_skewness"] = float(sub[skew_col].median(skipna=True)) if len(sub) else np.nan
            r["n_skewness_valid"] = int(sub[skew_col].notna().sum())
        if entropy_col and entropy_col in sub.columns:
            r["mean_entropy_norm"] = float(sub[entropy_col].mean(skipna=True)) if len(sub) else np.nan
            r["median_entropy_norm"] = float(sub[entropy_col].median(skipna=True)) if len(sub) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def binned_by_genre(df: pd.DataFrame, ind: pd.DataFrame, rating_col: str, runtime_col: str,
                    skew_col: str = "skewness_adj_fp", entropy_col: str = "shannon_entropy_normalized") -> pd.DataFrame:
    rows = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        sub = df.loc[mask].copy()
        sub["runtime_bin"] = add_bin(sub, runtime_col)
        for b in BIN_LABELS:
            s = sub.loc[sub["runtime_bin"].astype(str) == b]
            rows.append({
                "genre": g, "runtime_bin": b, "n_films": int(len(s)),
                "mean_rating": float(s[rating_col].mean()) if len(s) else np.nan,
                "median_rating": float(s[rating_col].median()) if len(s) else np.nan,
                "sd_rating": float(s[rating_col].std(ddof=1)) if len(s) > 1 else np.nan,
                "mean_skewness": float(s[skew_col].mean(skipna=True)) if len(s) else np.nan,
                "median_skewness": float(s[skew_col].median(skipna=True)) if len(s) else np.nan,
                "mean_entropy_norm": float(s[entropy_col].mean(skipna=True)) if len(s) else np.nan,
                "median_entropy_norm": float(s[entropy_col].median(skipna=True)) if len(s) else np.nan,
            })
    return pd.DataFrame(rows)


def build_design(d: pd.DataFrame, runtime_col: str, log_votes_col: str) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    rc = (d[runtime_col].astype(float).to_numpy() - RUNTIME_CENTER) / RUNTIME_SCALE
    X["runtime_c"] = rc
    X["runtime_c2"] = rc ** 2
    lv = np.log1p(d[log_votes_col].astype(float).to_numpy())
    X["log1p_votes_c"] = lv - float(np.mean(lv))
    yrs = d["release_year"].astype(float).to_numpy()
    dec = np.floor(yrs / 10.0) * 10.0
    dec_lbl = pd.Series(dec, index=d.index).map(lambda v: "missing" if not np.isfinite(v) else f"d{int(v)}")
    dm = pd.get_dummies(dec_lbl, prefix="dec", dtype=float)
    if "dec_missing" in dm.columns:
        dm = dm.drop(columns=["dec_missing"])
    dm = dm[sorted(dm.columns)]
    if dm.shape[1] > 1:
        dm = dm[dm.columns[1:]]  # earliest decade reference
    X = pd.concat([X, dm], axis=1)
    return X


def fit_quadratic_genre(d: pd.DataFrame, y_col: str, runtime_col: str, log_votes_col: str,
                        year_col: str, n_boot: int = 1000) -> tuple[dict, pd.DataFrame]:
    dd = d.copy()
    dd["release_year"] = dd[year_col]
    X = build_design(dd, runtime_col, log_votes_col)
    y = dd[y_col].to_numpy(float)
    Xc, dropped, diag = io.drop_collinear_columns(X)
    model, info = io.fit_ols_hc3(y, Xc)
    ct = io.ols_coef_table(model, info)
    names = list(info["exog_names"])
    b1 = float(ct.loc[ct["term"] == "runtime_c", "coef"].iloc[0])
    b2 = float(ct.loc[ct["term"] == "runtime_c2", "coef"].iloc[0])
    p2 = float(ct.loc[ct["term"] == "runtime_c2", "p"].iloc[0])
    se2 = float(ct.loc[ct["term"] == "runtime_c2", "std_err_hc3"].iloc[0])
    raw_vertex = RUNTIME_CENTER + RUNTIME_SCALE * (-b1 / (2.0 * b2)) if b2 != 0 else np.nan
    clipped_vertex = float(np.clip(raw_vertex, 40.0, 240.0)) if np.isfinite(raw_vertex) else np.nan
    # Vectorized row-resampling bootstrap via numpy.linalg.lstsq.
    Xm = Xc.to_numpy(float)
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    rng = np.random.default_rng(io.SEED)
    n = len(y)
    b1_boot = np.empty(n_boot, dtype=float)
    b2_boot = np.empty(n_boot, dtype=float)
    b1_idx = names.index("runtime_c")
    b2_idx = names.index("runtime_c2")
    # Chunked residual/weighted bootstrap avoids repeating large matrix factorizations
    # while still using numpy.linalg.lstsq on each resample (per spec).
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        beta = np.linalg.lstsq(Xm[idx], y[idx], rcond=None)[0]
        b1_boot[b] = beta[b1_idx]
        b2_boot[b] = beta[b2_idx]
    concave_boot = b2_boot < 0
    v_boot = np.full(n_boot, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_boot[concave_boot] = RUNTIME_CENTER + RUNTIME_SCALE * (-b1_boot[concave_boot] / (2.0 * b2_boot[concave_boot]))
    v_clip = np.clip(v_boot[concave_boot & np.isfinite(v_boot)], 40.0, 240.0)
    if len(v_clip) >= 20:
        ci_low, ci_high = np.percentile(v_clip, [2.5, 97.5])
    else:
        ci_low, ci_high = np.nan, np.nan
    boundary = bool(np.isfinite(raw_vertex) and (raw_vertex < 40.0 or raw_vertex > 240.0))
    concave_sig = bool(b2 < 0 and p2 < 0.05)
    if concave_sig and not boundary:
        flag = "concave_interior"
    elif concave_sig and boundary:
        flag = "concave_boundary_clipped"
    elif b2 < 0 and p2 >= 0.05:
        flag = "concave_not_significant"
    else:
        flag = "non_concave_convex_or_linear"
    row = {
        "n": int(len(dd)), "coef_runtime_c": b1, "se_runtime_c_hc3": float(ct.loc[ct["term"] == "runtime_c", "std_err_hc3"].iloc[0]),
        "p_runtime_c": float(ct.loc[ct["term"] == "runtime_c", "p"].iloc[0]),
        "coef_runtime_c2": b2, "se_runtime_c2_hc3": se2, "p_runtime_c2_hc3": p2,
        "concave_beta2_negative": bool(b2 < 0), "concave_sig_0p05": concave_sig,
        "raw_vertex_runtime": float(raw_vertex) if np.isfinite(raw_vertex) else np.nan,
        "clipped_peak_runtime": clipped_vertex,
        "boundary_peak": boundary, "curve_flag": flag,
        "boot_n": int(n_boot), "boot_concave_fraction": float(concave_boot.mean()),
        "boot_valid_vertex_n": int(len(v_clip)),
        "boot_peak_ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "boot_peak_ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "R2": float(model.rsquared), "adj_R2": float(model.rsquared_adj),
        "condition_number": diag["condition_number_after"], "rank": diag["rank_after"],
        "n_design_cols": diag["n_columns_after"], "collinear_dropped": "; ".join(dropped),
    }
    return row, ct


def main() -> None:
    t0 = time.time()
    ml = io.load_clean_table("ml_film_metrics")
    prim_mask = ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100) & ml["imdb_valid_runtime_40_240"]
    prim = ml.loc[prim_mask].copy()
    print(f"RQ09 primary candidate n={len(prim):,} (expected around 11,000)")
    # Use IMDb runtime as canonical runtime; keep check that runtime exists.
    prim["runtime"] = prim["imdb_runtimeMinutes"].astype(float)
    prim["release_year"] = prim["imdb_startYear"].astype(float)
    prim["log_votes"] = prim["n_ratings"].astype(float)

    ind, ginfo = io.parse_genres(prim["imdb_genres"], sep=",", min_count=30, return_info=True)
    prim = pd.concat([prim, ind], axis=1)

    # Overall binned tables
    binned_prim = binned_overall(prim, "mean_rating", "runtime", "primary_ml_n100_valid_runtime")
    io.safe_csv(binned_prim, OUT / "rq09_binned_overall_primary.csv")

    imdb = io.load_clean_table("imdb_movies")
    broad_mask = imdb["is_non_adult"] & (imdb["numVotes"] >= 1000) & imdb["valid_runtime_40_240"]
    broad = imdb.loc[broad_mask].copy()
    broad["runtime"] = broad["runtimeMinutes"].astype(float)
    broad["release_year"] = broad["startYear"].astype(float)
    broad["log_votes"] = broad["numVotes"].astype(float)
    print(f"RQ09 broad IMDb n={len(broad):,}")
    binned_broad = binned_overall(broad, "averageRating", "runtime", "broad_imdb_nonadult_n1000_valid_runtime",
                                  skew_col=None, entropy_col=None)
    io.safe_csv(binned_broad, OUT / "rq09_binned_overall_imdb_broad.csv")

    # Overall quadratic model (primary)
    Xall = build_design(prim, "runtime", "log_votes")
    yield_ = prim["mean_rating"].to_numpy(float)
    Xc, dropped, diag = io.drop_collinear_columns(Xall)
    mod_all, info_all = io.fit_ols_hc3(yield_, Xc)
    ct_all = io.ols_coef_table(mod_all, info_all)
    io.safe_csv(ct_all, OUT / "rq09_overall_quadratic_coefficients.csv")
    b1 = float(ct_all.loc[ct_all["term"] == "runtime_c", "coef"].iloc[0])
    b2 = float(ct_all.loc[ct_all["term"] == "runtime_c2", "coef"].iloc[0])
    raw_v = RUNTIME_CENTER + RUNTIME_SCALE * (-b1 / (2 * b2)) if b2 != 0 else np.nan
    overall_quad = {
        "scope": "primary_ml_n100_valid_runtime", "n": int(len(prim)),
        "coef_runtime_c": b1, "p_runtime_c": float(ct_all.loc[ct_all["term"] == "runtime_c", "p"].iloc[0]),
        "coef_runtime_c2": b2, "p_runtime_c2_hc3": float(ct_all.loc[ct_all["term"] == "runtime_c2", "p"].iloc[0]),
        "concave_beta2_negative": bool(b2 < 0), "raw_vertex_runtime": float(raw_v) if np.isfinite(raw_v) else np.nan,
        "clipped_peak_runtime": float(np.clip(raw_v, 40, 240)) if np.isfinite(raw_v) else np.nan,
        "R2": float(mod_all.rsquared), "adj_R2": float(mod_all.rsquared_adj),
        "condition_number": diag["condition_number_after"], "rank": diag["rank_after"],
        "n_design_cols": diag["n_columns_after"],
    }
    io.safe_csv(pd.DataFrame([overall_quad]), OUT / "rq09_overall_quadratic_summary.csv")

    # Broad IMDb overall quadratic check (different rating scale 1-10).
    broad["release_year"] = broad["startYear"].astype(float)
    Xbroad = build_design(broad, "runtime", "log_votes")
    mod_b, info_b = io.fit_ols_hc3(broad["averageRating"].to_numpy(float), Xbroad)
    ct_b = io.ols_coef_table(mod_b, info_b)
    b1b = float(ct_b.loc[ct_b["term"] == "runtime_c", "coef"].iloc[0])
    b2b = float(ct_b.loc[ct_b["term"] == "runtime_c2", "coef"].iloc[0])
    raw_vb = RUNTIME_CENTER + RUNTIME_SCALE * (-b1b / (2 * b2b)) if b2b != 0 else np.nan
    broad_overall = {
        "scope": "broad_imdb_nonadult_n1000_valid_runtime", "n": int(len(broad)),
        "coef_runtime_c": b1b, "p_runtime_c": float(ct_b.loc[ct_b["term"] == "runtime_c", "p"].iloc[0]),
        "coef_runtime_c2": b2b, "p_runtime_c2_hc3": float(ct_b.loc[ct_b["term"] == "runtime_c2", "p"].iloc[0]),
        "concave_beta2_negative": bool(b2b < 0), "raw_vertex_runtime": float(raw_vb) if np.isfinite(raw_vb) else np.nan,
        "clipped_peak_runtime": float(np.clip(raw_vb, 40, 240)) if np.isfinite(raw_vb) else np.nan,
        "R2": float(mod_b.rsquared), "adj_R2": float(mod_b.rsquared_adj),
        "condition_number": info_b["design"]["condition_number_after"], "rank": info_b["design"]["rank_after"],
    }
    io.safe_csv(pd.DataFrame([broad_overall]), OUT / "rq09_imdb_broad_quadratic_summary.csv")

    # Per-genre binned stats and quadratic curves with bootstrap peak CIs
    by_genre_bins = binned_by_genre(prim, ind, "mean_rating", "runtime")
    io.safe_csv(by_genre_bins, OUT / "rq09_binned_by_genre_primary.csv")

    genre_rows = []
    all_coefs = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        d = prim.loc[mask].copy()
        if len(d) < 30:
            continue
        row, ct = fit_quadratic_genre(d, "mean_rating", "runtime", "log_votes", "release_year", n_boot=1000)
        row = {"genre": g, **row}
        genre_rows.append(row)
        ct.insert(0, "genre", g)
        all_coefs.append(ct)
    genre_quad = pd.DataFrame(genre_rows)
    genre_quad = genre_quad.sort_values("clipped_peak_runtime", ascending=False, na_position="last").reset_index(drop=True)
    io.safe_csv(genre_quad, OUT / "rq09_genre_quadratic_slopes.csv")
    io.safe_csv(pd.concat(all_coefs, ignore_index=True), OUT / "rq09_genre_quadratic_all_coefficients.csv")

    # Overall natural cubic spline (4 df) robustness
    from patsy import dmatrix
    spl = dmatrix("cr(x, df=4)", {"x": prim["runtime"].to_numpy(float)}, return_type="dataframe")
    spl.columns = [f"spline_{i}" for i in range(spl.shape[1])]
    Xsp = pd.concat([Xall.drop(columns=["runtime_c", "runtime_c2"]), spl.set_index(prim.index)], axis=1)
    mod_sp, info_sp = io.fit_ols_hc3(yield_, Xsp)
    ct_sp = io.ols_coef_table(mod_sp, info_sp)
    io.safe_csv(ct_sp, OUT / "rq09_overall_spline4_coefficients.csv")
    # Generate predictions on a grid for quadratic and spline at reference controls: use median/means.
    grid = np.linspace(40, 240, 201)
    # For plotting/prediction, recenter controls at sample mean; use full model matrix with reference rows.
    ref = prim.iloc[[0]].copy()
    # Build grid design for quadratic using constant control row (median decade reference)
    dec_ref = sorted(prim["imdb_startYear"].dropna().astype(float).apply(lambda v: int(np.floor(v / 10) * 10)).unique())[0]
    grid_df = pd.DataFrame({
        "const": 1.0,
        "runtime_c": (grid - RUNTIME_CENTER) / RUNTIME_SCALE,
        "runtime_c2": ((grid - RUNTIME_CENTER) / RUNTIME_SCALE) ** 2,
        "log1p_votes_c": 0.0,
    })
    # Add decade dummy columns as reference (all 0 = earliest decade reference)
    for c in Xc.columns:
        if c.startswith("dec_") and c not in grid_df.columns:
            grid_df[c] = 0.0
    grid_df = grid_df[Xc.columns]
    quad_pred = (grid_df.to_numpy(float) @ np.asarray(mod_all.params, dtype=float))
    # spline grid with same controls
    spl_grid = dmatrix("cr(x, df=4)", {"x": grid}, return_type="dataframe")
    spl_grid.columns = [f"spline_{i}" for i in range(spl_grid.shape[1])]
    grid_sp = pd.concat([pd.DataFrame({"const": np.ones(len(grid)), "log1p_votes_c": np.zeros(len(grid))}), spl_grid.reset_index(drop=True),
                         pd.DataFrame(0.0, index=range(len(grid)), columns=[c for c in Xsp.columns if c.startswith("dec_")])], axis=1)
    grid_sp = grid_sp[[c for c in info_sp["exog_names"]]]
    spl_pred = grid_sp.to_numpy(float) @ np.asarray(mod_sp.params, dtype=float)
    pred_tbl = pd.DataFrame({"runtime": grid, "quad_predicted_mean_rating": quad_pred, "spline4_predicted_mean_rating": spl_pred})
    io.safe_csv(pred_tbl, OUT / "rq09_overall_spline4_predictions.csv")
    spline_summary = {
        "scope": "primary_ml_n100_valid_runtime", "n": int(len(prim)),
        "R2": float(mod_sp.rsquared), "adj_R2": float(mod_sp.rsquared_adj),
        "RMSE": float(np.sqrt(np.mean((yield_ - np.asarray(mod_sp.fittedvalues, dtype=float)) ** 2))),
        "condition_number": info_sp["design"]["condition_number_after"],
        "rank": info_sp["design"]["rank_after"], "n_design_cols": info_sp["design"]["n_columns_after"],
    }
    io.safe_csv(pd.DataFrame([spline_summary]), OUT / "rq09_overall_spline4_summary.csv")

    # Sensitivity: n_ratings >= 500 primary-like for overall quadratic & per-genre peak maybe just overall summary + genre slopes
    sens500 = prim.loc[prim["n_ratings"] >= 500].copy()
    X500 = build_design(sens500, "runtime", "log_votes")
    mod500, info500 = io.fit_ols_hc3(sens500["mean_rating"].to_numpy(float), X500)
    ct500 = io.ols_coef_table(mod500, info500)
    b1s = float(ct500.loc[ct500["term"] == "runtime_c", "coef"].iloc[0])
    b2s = float(ct500.loc[ct500["term"] == "runtime_c2", "coef"].iloc[0])
    raw_vs = RUNTIME_CENTER + RUNTIME_SCALE * (-b1s / (2 * b2s)) if b2s != 0 else np.nan
    sens500_row = {
        "scope": "primary_n500_valid_runtime", "n": int(len(sens500)),
        "coef_runtime_c": b1s, "p_runtime_c": float(ct500.loc[ct500["term"] == "runtime_c", "p"].iloc[0]),
        "coef_runtime_c2": b2s, "p_runtime_c2_hc3": float(ct500.loc[ct500["term"] == "runtime_c2", "p"].iloc[0]),
        "concave_beta2_negative": bool(b2s < 0), "raw_vertex_runtime": float(raw_vs) if np.isfinite(raw_vs) else np.nan,
        "clipped_peak_runtime": float(np.clip(raw_vs, 40, 240)) if np.isfinite(raw_vs) else np.nan,
        "R2": float(mod500.rsquared), "adj_R2": float(mod500.rsquared_adj),
    }
    io.safe_csv(pd.DataFrame([sens500_row]), OUT / "rq09_sensitivity_n500_overall.csv")

    # Figure
    apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    # Panel A: stacked two mini-axes: rating vs runtime bins + quadratic/spline; skewness vs bins
    gs_a = gs[0, 0].subgridspec(2, 1, hspace=0.48)
    ax1 = fig.add_subplot(gs_a[0, 0])
    ax2 = fig.add_subplot(gs_a[1, 0])
    bplot = binned_prim.copy()
    x = np.arange(len(bplot))
    # Plot against midpoint of bins (and show labels as bin category)
    ax1.plot(grid, quad_pred, color=OKABE_ITO["blue"], lw=1.4, label="Quadratic fit")
    ax1.plot(grid, spl_pred, color=OKABE_ITO["vermillion"], lw=1.3, ls="--", label="4-df natural spline")
    ax1.scatter(x, bplot["mean_rating"].to_numpy(float), color=OKABE_ITO["black"], s=18, zorder=4, label="Binned mean", marker="o")
    ax1.set_xticks(x)
    ax1.set_xticklabels(BIN_LABELS, rotation=35, ha="right", fontsize=6.5)
    ax1.set_ylabel("Mean rating (0.5-5.0)", fontsize=7)
    ax1.set_title("(A) Runtime vs. mean rating & skewness (primary)", loc="left", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=6.5, ncol=3, handlelength=1.0, columnspacing=0.7, borderaxespad=0.2)
    ax1.set_ylim(float(min(bplot["mean_rating"].min(), quad_pred.min(), spl_pred.min())) - 0.05,
                 float(max(bplot["mean_rating"].max(), quad_pred.max(), spl_pred.max())) + 0.06)
    ax2.plot(x, bplot["mean_skewness"].to_numpy(float), color=OKABE_ITO["bluish_green"], marker="s", ms=3.2, lw=1.2, label="Mean adj. skewness")
    ax2.plot(x, bplot["median_skewness"].to_numpy(float), color=OKABE_ITO["orange"], marker="^", ms=3.2, lw=1.1, ls="--", label="Median adj. skewness")
    ax2.axhline(0, color="#555555", lw=0.5, ls=":")
    ax2.set_xticks(x)
    ax2.set_xticklabels(BIN_LABELS, rotation=35, ha="right", fontsize=6.5)
    ax2.set_ylabel("Adjusted skewness", fontsize=7)
    ax2.set_xlabel("Runtime bin (minutes)", fontsize=7)
    ax2.legend(loc="upper right", fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=0.6, borderaxespad=0.2)

    ax_b = fig.add_subplot(gs[0, 1])
    gq = genre_quad.sort_values("clipped_peak_runtime", ascending=True).reset_index(drop=True)
    # If peak nan, place at 40 for visibility? Keep drop for plotting; plot non-concave at clipped raw vertex if available.
    gg = gq.dropna(subset=["clipped_peak_runtime"]).sort_values("clipped_peak_runtime", ascending=True).reset_index(drop=True)
    yv = np.arange(len(gg))
    colors = []
    for _, r in gg.iterrows():
        if r["concave_sig_0p05"] and not bool(r["boundary_peak"]):
            colors.append(OKABE_ITO["blue"])
        elif bool(r["boundary_peak"]):
            colors.append(OKABE_ITO["orange"])
        else:
            colors.append(OKABE_ITO["grey"])
    ax_b.hlines(yv, gg["boot_peak_ci_low"].fillna(gg["clipped_peak_runtime"]), gg["boot_peak_ci_high"].fillna(gg["clipped_peak_runtime"]),
                color="#777777", lw=1.0)
    for i, (_, r) in enumerate(gg.iterrows()):
        marker = "o" if (r["concave_sig_0p05"] and not bool(r["boundary_peak"])) else ("D" if bool(r["boundary_peak"]) else "s")
        ax_b.scatter(r["clipped_peak_runtime"], i, color=colors[i], marker=marker, s=20, zorder=4, edgecolor="white", linewidth=0.3)
    ax_b.axvline(RUNTIME_CENTER, color="#999999", ls=":", lw=0.7)
    ax_b.set_yticks(yv)
    ax_b.set_yticklabels(gg["genre"].tolist(), fontsize=6.5)
    ax_b.set_xlabel("Peak-rated runtime (minutes, clipped 40-240)")
    ax_b.set_title("(B) Per-genre quadratic peak (95% bootstrap CI)", loc="left", fontweight="bold")
    ax_b.set_xlim(35, 245)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OKABE_ITO["blue"], markersize=4, label="Concave, interior peak"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OKABE_ITO["orange"], markersize=4, label="Boundary peak (clipped)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=OKABE_ITO["grey"], markersize=4, label="Non-concave / n.s."),
    ]
    ax_b.legend(handles=handles, loc="lower right", fontsize=6.5, handlelength=1.2, borderaxespad=0.3)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.93, bottom=0.17)
    save_ieee_fig(fig, FIG / "fig_rq09_runtime")
    plt.close(fig)

    summary = {
        "rq": "RQ09", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "is_imdb_non_adult_movie == True AND n_ratings >= 100 AND imdb_valid_runtime_40_240 == True",
            "primary_n": int(len(prim)),
            "broad_imdb_definition": "is_non_adult == True AND numVotes >= 1000 AND valid_runtime_40_240 == True",
            "broad_imdb_n": int(len(broad)),
            "runtime_bin_edges": BIN_EDGES, "runtime_bin_labels": BIN_LABELS,
            "genres_included": list(ind.columns), "n_genres_included": int(ind.shape[1]),
            "sparse_excluded": ginfo["excluded_sparse"],
            "runtime_source_primary": "imdb_runtimeMinutes (valid_runtime_40_240 == True)",
            "rating_source_primary": "MovieLens mean_rating (0.5-5.0)",
            "skewness_source_primary": "skewness_adj_fp (stored adjusted Fisher-Pearson)",
            "runtime_source_broad": "IMDb runtimeMinutes; rating IMDb averageRating (1-10)",
            "predictor_scaling": "runtime_c = (runtime - 120) / 10 (per 10 minutes); runtime_c2 = runtime_c^2; vertex = 120 + 10*(-b1/(2*b2))",
        },
        "binned_overall_primary": binned_prim.to_dict("records"),
        "binned_overall_broad_imdb": binned_broad.to_dict("records"),
        "overall_quadratic_primary": overall_quad,
        "overall_quadratic_imdb_broad": broad_overall,
        "overall_spline4_model": spline_summary,
        "sensitivity_n500_overall": sens500_row,
        "per_genre_quadratic": genre_quad.to_dict("records"),
        "genre_flags_counts": genre_quad["curve_flag"].value_counts().to_dict(),
        "n_genres_concave_interior_sig": int(((genre_quad["concave_sig_0p05"]) & (~genre_quad["boundary_peak"])).sum()),
        "n_genres_boundary_peak": int(genre_quad["boundary_peak"].sum()),
        "n_genres_non_concave_or_ns": int((~(genre_quad["concave_sig_0p05"]) & (~genre_quad["boundary_peak"])).sum()),
        "figures": ["fig_rq09_runtime.pdf", "fig_rq09_runtime.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq09_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq09_summary.json", summary)

    print(f"RQ09 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(prim):,}; broad IMDb n={len(broad):,}; genres={ind.shape[1]} excluded={ginfo['excluded_sparse']}")
    print("Overall primary quadratic:", overall_quad)
    print("Overall broad IMDb quadratic:", broad_overall)
    print("Spline model:", spline_summary)
    print("Per-genre quadratic flags:\n", genre_quad[["genre", "n", "coef_runtime_c2", "p_runtime_c2_hc3", "clipped_peak_runtime", "boot_peak_ci_low", "boot_peak_ci_high", "curve_flag"]].to_string(index=False))
    print("Flag counts:", genre_quad["curve_flag"].value_counts().to_dict())


if __name__ == "__main__":
    main()
