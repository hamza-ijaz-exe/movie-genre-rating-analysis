"""RQ02: Extreme Ratings & Distribution Shift (Phase 3 analysis)."""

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
import metrics as M  # noqa: E402
from plot_style import apply_ieee_style, save_ieee_fig, OKABE_ITO  # noqa: E402

RQ = "RQ02_extreme_ratings"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]
BIN_VALUES = M.BIN_VALUES


def compute_per_film(df: pd.DataFrame) -> pd.DataFrame:
    bins = df[io.BIN_COLS].to_numpy(dtype=float)
    n = bins.sum(axis=1)
    vals = BIN_VALUES[None, :]
    mean = (bins * vals).sum(axis=1) / n
    ss = (bins * (vals - mean[:, None]) ** 2).sum(axis=1)
    std = np.sqrt(np.maximum(ss, 0) / (n - 1))
    # Trimmed: drop bins 0,1 (0.5,1.0) and bin 9 (5.0), leaving 1.5..4.5
    tb = bins.copy()
    tb[:, [0, 1, 9]] = 0.0
    nt = tb.sum(axis=1)
    tmean = np.full(len(df), np.nan)
    tstd = np.full(len(df), np.nan)
    tskew = np.full(len(df), np.nan)
    ok_mean = nt > 0
    tmean[ok_mean] = (tb[ok_mean] * vals).sum(axis=1) / nt[ok_mean]
    ok_std = nt > 1
    tss = (tb * (vals - np.where(ok_mean, tmean, 0.0)[:, None]) ** 2).sum(axis=1)
    tstd[ok_std] = np.sqrt(np.maximum(tss[ok_std], 0) / (nt[ok_std] - 1))
    # adjusted Fisher-Pearson skewness where nt>=3 and m2>0 and std>0
    ok_sk = (nt >= 3) & (tstd > 0) & np.isfinite(tstd)
    if ok_sk.any():
        nn = nt[ok_sk]
        mu = tmean[ok_sk]
        d = vals - mu[:, None]
        m2 = (tb[ok_sk] * d ** 2).sum(axis=1) / nn
        m3 = (tb[ok_sk] * d ** 3).sum(axis=1) / nn
        good2 = m2 > 0
        g1 = np.full(nn.shape, np.nan)
        g1[good2] = (m3[good2] / m2[good2] ** 1.5) * np.sqrt(nn[good2] * (nn[good2] - 1)) / (nn[good2] - 2)
        tskew[np.where(ok_sk)[0][good2]] = g1[good2]
    low_share = (bins[:, 0] + bins[:, 1]) / n
    high_share = bins[:, 9] / n
    total_ext = low_share + high_share
    low_strict = bins[:, 0] / n
    total_ext_strict = low_strict + high_share
    # Strict trimmed (drop only bin 0 and bin 9) for sensitivity
    tb2 = bins.copy(); tb2[:, [0, 9]] = 0.0
    nt2 = tb2.sum(axis=1)
    tmean2 = np.full(len(df), np.nan)
    ok2 = nt2 > 0
    tmean2[ok2] = (tb2[ok2] * vals).sum(axis=1) / nt2[ok2]
    out = pd.DataFrame({
        "movieId": df["movieId"].to_numpy(),
        "n_ratings": n,
        "raw_mean": mean,
        "trimmed_mean": tmean,
        "delta_mean_raw_minus_trimmed": mean - tmean,
        "raw_std": std,
        "trimmed_std": tstd,
        "sd_shift_raw_minus_trimmed": std - tstd,
        "raw_skewness": df["skewness_adj_fp"].to_numpy(dtype=float),
        "trimmed_skewness": tskew,
        "skew_shift_raw_minus_trimmed": df["skewness_adj_fp"].to_numpy(dtype=float) - tskew,
        "n_trimmed": nt,
        "low_share": low_share,
        "high_share": high_share,
        "total_extreme_share": total_ext,
        "net_asymmetry_high_minus_low": high_share - low_share,
        "low_share_strict_0p5_only": low_strict,
        "total_extreme_share_strict_0p5_only": total_ext_strict,
        "net_asymmetry_strict": high_share - low_strict,
        "delta_mean_strict_drop_0p5_and_5p0": mean - tmean2,
    })
    return out


def pooled_from_bins(bins: np.ndarray) -> dict:
    m = M.mean_from_hist(bins)
    sd = M.std_from_hist(bins, ddof=1)
    sk = M.skewness_adj_fp_from_hist(bins)
    tr = M.trimmed_stats_from_hist(bins)
    ext = M.extreme_share_from_hist(bins)
    strict = M.extreme_share_from_hist(bins, low_bins=(0,), high_bins=(9,))
    tr_strict = M.trimmed_stats_from_hist(bins, low_bins=(0,), high_bins=(9,))
    n = float(np.sum(bins))
    return {
        "n_votes_pooled": n,
        "raw_mean_pooled": m, "raw_std_pooled": sd, "raw_skewness_pooled": sk,
        "trimmed_mean_pooled": tr["mean"], "trimmed_std_pooled": tr["std"],
        "trimmed_skewness_pooled": tr["skewness"], "n_trimmed_pooled": tr["n_trimmed"],
        "delta_mean_pooled": m - tr["mean"] if np.isfinite(tr["mean"]) else np.nan,
        "sd_shift_pooled": sd - tr["std"] if np.isfinite(tr["std"]) else np.nan,
        "skew_shift_pooled": sk - tr["skewness"] if np.isfinite(sk) and np.isfinite(tr["skewness"]) else np.nan,
        "low_share_pooled": ext["low_share"], "high_share_pooled": ext["high_share"],
        "total_extreme_share_pooled": ext["total_extreme_share"],
        "net_asymmetry_pooled": ext["high_share"] - ext["low_share"],
        "low_share_strict_pooled": strict["low_share"],
        "total_extreme_share_strict_pooled": strict["total_extreme_share"],
        "delta_mean_strict_pooled": m - tr_strict["mean"] if np.isfinite(tr_strict["mean"]) else np.nan,
    }


def by_genre_flags(df: pd.DataFrame, genre_col: str, sep: str, min_count: int = 30):
    ind, info = io.parse_genres(df[genre_col], sep=sep, min_count=min_count, return_info=True)
    return ind, info


def film_level_table(per_film: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        sub = per_film.loc[mask]
        n = len(sub)
        row = {"genre": g, "n_films": n}
        for col, out_name in [
            ("raw_mean", "raw_mean_mean"), ("trimmed_mean", "trimmed_mean_mean"),
            ("delta_mean_raw_minus_trimmed", "delta_mean_mean"),
            ("raw_std", "raw_std_mean"), ("trimmed_std", "trimmed_std_mean"),
            ("sd_shift_raw_minus_trimmed", "sd_shift_mean"),
            ("raw_skewness", "raw_skewness_mean"), ("trimmed_skewness", "trimmed_skewness_mean"),
            ("skew_shift_raw_minus_trimmed", "skew_shift_mean"),
            ("low_share", "low_share_mean"), ("high_share", "high_share_mean"),
            ("total_extreme_share", "total_extreme_share_mean"),
            ("net_asymmetry_high_minus_low", "net_asymmetry_mean"),
            ("low_share_strict_0p5_only", "low_share_strict_mean"),
            ("total_extreme_share_strict_0p5_only", "total_extreme_share_strict_mean"),
            ("net_asymmetry_strict", "net_asymmetry_strict_mean"),
            ("delta_mean_strict_drop_0p5_and_5p0", "delta_mean_strict_mean"),
        ]:
            row[out_name] = float(sub[col].mean(skipna=True))
        row["n_skew_trimmed_valid"] = int(sub["trimmed_skewness"].notna().sum())
        row["n_skew_trimmed_skipped"] = int(n - row["n_skew_trimmed_valid"])
        row["median_delta_mean"] = float(sub["delta_mean_raw_minus_trimmed"].median())
        row["median_total_extreme_share"] = float(sub["total_extreme_share"].median())
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_table(df: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    bins_all = df[io.BIN_COLS].to_numpy(dtype=float)
    rows = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        pooled_bins = bins_all[mask].sum(axis=0)
        d = {"genre": g, "n_films": int(mask.sum())}
        d.update(pooled_from_bins(pooled_bins))
        rows.append(d)
    return pd.DataFrame(rows)


def add_tests(film_tbl: pd.DataFrame, per_film: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    film_tbl = film_tbl.copy()
    mean_p = []; mean_eff = []; mean_n = []
    skew_p = []; skew_eff = []; skew_n = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        sub = per_film.loc[mask]
        wm = io.matched_wilcoxon(sub["raw_mean"], sub["trimmed_mean"])
        ws = io.matched_wilcoxon(sub["raw_skewness"], sub["trimmed_skewness"])
        mean_p.append(wm["p"]); mean_eff.append(wm["matched_rank_biserial"]); mean_n.append(wm["n_pairs"])
        skew_p.append(ws["p"]); skew_eff.append(ws["matched_rank_biserial"]); skew_n.append(ws["n_pairs"])
    film_tbl["wilcoxon_mean_p"] = mean_p
    film_tbl["wilcoxon_mean_p_holm"] = io.holm_bonferroni(np.array(mean_p, dtype=float))
    film_tbl["wilcoxon_mean_effect_r"] = mean_eff
    film_tbl["wilcoxon_mean_n_pairs"] = mean_n
    film_tbl["wilcoxon_skew_p"] = skew_p
    film_tbl["wilcoxon_skew_p_holm"] = io.holm_bonferroni(np.array(skew_p, dtype=float))
    film_tbl["wilcoxon_skew_effect_r"] = skew_eff
    film_tbl["wilcoxon_skew_n_pairs"] = skew_n
    # Kruskal-Wallis across genres on film-level total_extreme_share (overlapping memberships)
    groups = [per_film.loc[ind[g].astype(bool).to_numpy(), "total_extreme_share"].to_numpy(float)
              for g in ind.columns]
    kw = io.kruskal_full(groups)
    kw["n_genres"] = int(len(groups))
    return film_tbl, kw


def run_scope(df: pd.DataFrame, label: str, genre_col="imdb_genres", sep=",", min_count=30):
    per_film = compute_per_film(df)
    ind, ginfo = by_genre_flags(df, genre_col, sep, min_count)
    ft = film_level_table(per_film, ind)
    pt = pooled_table(df, ind)
    ft, kw = add_tests(ft, per_film, ind)
    ft.insert(0, "scope", label)
    pt.insert(0, "scope", label)
    return per_film, ft, pt, kw, ginfo


def make_figure(ft_primary: pd.DataFrame) -> None:
    apply_ieee_style()
    dfp = ft_primary.sort_values("delta_mean_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(dfp))
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 5.2), sharey=True)
    ax1, ax2 = axes
    colors = [OKABE_ITO["blue"] if v >= 0 else OKABE_ITO["vermillion"] for v in dfp["delta_mean_mean"]]
    ax1.barh(y, dfp["delta_mean_mean"].to_numpy(float), color=colors, height=0.72, edgecolor="white", linewidth=0.4)
    ax1.axvline(0, color="#333333", lw=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(dfp["genre"].tolist(), fontsize=7)
    ax1.set_xlabel("Raw minus trimmed mean rating (stars)")
    ax1.set_title("(A) Extreme-trim mean shift", loc="left", fontweight="bold")
    ax1.text(0.02, 0.02, "Positive = extremes pull mean up", transform=ax1.transAxes,
             fontsize=6.5, va="bottom", ha="left", color="#333333")
    low = 100 * dfp["low_share_mean"].to_numpy(float)
    high = 100 * dfp["high_share_mean"].to_numpy(float)
    ax2.barh(y, low, color=OKABE_ITO["vermillion"], height=0.72, label="Low: 0.5-1.0 stars",
             edgecolor="white", linewidth=0.4)
    ax2.barh(y, high, left=low, color=OKABE_ITO["blue"], height=0.72, label="High: 5.0 stars",
             edgecolor="white", linewidth=0.4)
    ax2.set_xlabel("Share of ratings (%)")
    ax2.set_title("(B) Extreme-rating share", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.6, handlelength=1.2)
    fig.subplots_adjust(left=0.155, right=0.985, top=0.90, bottom=0.13, wspace=0.12)
    save_ieee_fig(fig, FIG / "fig_rq02_extremes")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ml = io.load_clean_table("ml_film_metrics")
    prim_mask = ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)
    ml_primary = ml.loc[prim_mask].copy()
    assert len(ml_primary) == 11621, len(ml_primary)
    all_ml_100 = ml.loc[ml["n_ratings"] >= 100].copy()
    assert len(all_ml_100) == 12191
    ml_500 = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 500)].copy()
    assert len(ml_500) == 6113

    per_film, ft_primary, pt_primary, kw_primary, ginfo_primary = run_scope(ml_primary, "primary_nonadult_n100")
    io.safe_csv(per_film, OUT / "rq02_per_film_stats_primary.csv")
    io.safe_csv(ft_primary, OUT / "rq02_film_level_by_genre.csv")
    io.safe_csv(pt_primary, OUT / "rq02_pooled_hist_by_genre.csv")

    # Sensitivity scopes
    per_a, ft_a, pt_a, kw_a, ginfo_a = run_scope(all_ml_100, "all_ml_n100")
    per_b, ft_b, pt_b, kw_b, ginfo_b = run_scope(ml_500, "nonadult_n500")
    # Strict extreme-definition sensitivity on primary (drop only 0.5 and 5.0)
    ft_strict = ft_primary.copy()
    ft_strict["scope"] = "primary_strict_low_0p5_only"
    # replace primary columns with strict columns for clarity in sensitivity table
    for base in ["low_share", "total_extreme_share", "net_asymmetry", "delta_mean"]:
        ft_strict[f"{base}_mean"] = ft_primary[f"{base}_strict_mean"] if f"{base}_strict_mean" in ft_primary else ft_primary[f"{base}_strict_mean"]
    # Build compact sensitivity-by-genre table
    cols_sens = ["scope", "genre", "n_films", "delta_mean_mean", "raw_mean_mean", "trimmed_mean_mean",
                 "low_share_mean", "high_share_mean", "total_extreme_share_mean", "net_asymmetry_mean",
                 "skew_shift_mean", "low_share_strict_mean", "total_extreme_share_strict_mean",
                 "delta_mean_strict_mean"]
    sens_long = pd.concat([
        ft_primary[cols_sens], ft_a[cols_sens], ft_b[cols_sens]
    ], ignore_index=True)
    io.safe_csv(sens_long, OUT / "rq02_sensitivity_by_genre.csv")

    # Sensitivity summary
    def overall_film_metrics(d: pd.DataFrame, ft: pd.DataFrame, kw: dict, label: str) -> dict:
        return {
            "scope": label, "n_films": int(len(d)),
            "n_genres_included": int(len(ft)),
            "delta_mean_mean": float(ft["delta_mean_mean"].mean()),
            "delta_mean_range_min": float(ft["delta_mean_mean"].min()),
            "delta_mean_range_max": float(ft["delta_mean_mean"].max()),
            "total_extreme_share_mean": float(ft["total_extreme_share_mean"].mean()),
            "low_share_mean": float(ft["low_share_mean"].mean()),
            "high_share_mean": float(ft["high_share_mean"].mean()),
            "kw_H_total_extreme_share": kw["H"], "kw_p": kw["p"], "kw_epsilon_squared": kw["epsilon_squared"],
            "kw_n": kw["n"], "kw_k": kw["k"],
            "sparse_excluded": ginfo_primary.get("excluded_sparse", {}) if label.startswith("primary") else ginfo_a.get("excluded_sparse", {}),
        }
    sens_summary = pd.DataFrame([
        overall_film_metrics(ml_primary, ft_primary, kw_primary, "primary_nonadult_n100"),
        overall_film_metrics(all_ml_100, ft_a, kw_a, "all_ml_n100"),
        overall_film_metrics(ml_500, ft_b, kw_b, "nonadult_n500"),
    ])
    io.safe_csv(sens_summary, OUT / "rq02_sensitivity_summary.csv")

    # Compare per-genre delta_mean rank vs primary
    rank_rows = []
    for scope_name, ft_s in [("all_ml_n100", ft_a), ("nonadult_n500", ft_b)]:
        merged = ft_primary[["genre", "delta_mean_mean"]].merge(
            ft_s[["genre", "delta_mean_mean"]], on="genre", suffixes=("_primary", "_sens"))
        sp = io.spearman_full(merged["delta_mean_mean_primary"], merged["delta_mean_mean_sens"])
        top3_p = ft_primary.sort_values("delta_mean_mean", ascending=False)["genre"].head(3).tolist()
        top3_s = ft_s.sort_values("delta_mean_mean", ascending=False)["genre"].head(3).tolist()
        rank_rows.append({"scope": scope_name, "n_genres_common": len(merged),
                          "spearman_delta_mean_vs_primary": sp["rho"], "p": sp["p"],
                          "top3_primary": "; ".join(top3_p), "top3_sensitivity": "; ".join(top3_s),
                          "top3_changed": bool(top3_p != top3_s)})
    io.safe_csv(pd.DataFrame(rank_rows), OUT / "rq02_sensitivity_rank_comparison.csv")

    # Overall cohort pooled + film-level summary
    bins_all = ml_primary[io.BIN_COLS].to_numpy(dtype=float)
    overall_pooled = pooled_from_bins(bins_all.sum(axis=0))
    skip_count = int(per_film["trimmed_skewness"].isna().sum())
    trimmed_n_lt3 = int((per_film["n_trimmed"] < 3).sum())
    trimmed_std_zero = int((per_film["trimmed_std"] <= 0).sum())

    make_figure(ft_primary)

    summary = {
        "rq": "RQ02", "script": Path(__file__).name,
        "scopes": {
            "primary": {"definition": "is_imdb_non_adult_movie == True AND n_ratings >= 100",
                        "n_films": int(len(ml_primary))},
            "sensitivity_all_ml_n100": {"n_films": int(len(all_ml_100))},
            "sensitivity_nonadult_n500": {"n_films": int(len(ml_500))},
        },
        "extreme_definitions": {
            "primary": "low bins {0.5, 1.0}; high bin {5.0}; trimmed removes bins 0.5, 1.0, 5.0 (remaining 1.5-4.5)",
            "sensitivity": "low bin {0.5} only; high bin {5.0}; trimmed removes 0.5 and 5.0 only",
        },
        "overall_film_level": {
            "delta_mean_mean": float(per_film["delta_mean_raw_minus_trimmed"].mean()),
            "delta_mean_median": float(per_film["delta_mean_raw_minus_trimmed"].median()),
            "sd_shift_mean": float(per_film["sd_shift_raw_minus_trimmed"].mean()),
            "skew_shift_mean": float(per_film["skew_shift_raw_minus_trimmed"].mean(skipna=True)),
            "low_share_mean": float(per_film["low_share"].mean()),
            "high_share_mean": float(per_film["high_share"].mean()),
            "total_extreme_share_mean": float(per_film["total_extreme_share"].mean()),
            "net_asymmetry_mean": float(per_film["net_asymmetry_high_minus_low"].mean()),
        },
        "overall_pooled": overall_pooled,
        "trimmed_skew_guard": {
            "n_films_primary": int(len(per_film)),
            "n_trimmed_lt3": trimmed_n_lt3,
            "n_trimmed_std_zero": trimmed_std_zero,
            "n_trimmed_skew_skipped": skip_count,
            "note": "Trimmed skewness computed only where n_trimmed >= 3 and std_trimmed > 0; skipped cells remain NaN and are excluded from paired tests.",
        },
        "primary_genres_included": ginfo_primary["included_counts"],
        "primary_sparse_excluded": ginfo_primary["excluded_sparse"],
        "kw_total_extreme_share_primary": kw_primary,
        "film_level_by_genre_primary": ft_primary.to_dict("records"),
        "pooled_by_genre_primary": pt_primary.to_dict("records"),
        "sensitivity_summary": sens_summary.to_dict("records"),
        "sensitivity_rank_comparison": rank_rows,
        "figures": ["fig_rq02_extremes.pdf", "fig_rq02_extremes.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq02_*")]),
        "runtime_seconds": None,
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq02_summary.json", summary)

    print(f"RQ02 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(ml_primary):,}; n_genres included={len(ft_primary)}; sparse excluded={ginfo_primary['excluded_sparse']}")
    print(f"Trimmed skewness guard: n_trimmed<3={trimmed_n_lt3}, std=0={trimmed_std_zero}, skipped={skip_count}")
    print(f"KW across genres on total_extreme_share: H={kw_primary['H']:.2f}, p={io.fmt_p(kw_primary['p'])}, eps^2={kw_primary['epsilon_squared']:.4f}, n={kw_primary['n']:,}, k={kw_primary['k']}")
    print("\nPrimary film-level by genre (sorted by delta mean):")
    show = ft_primary.sort_values("delta_mean_mean", ascending=False)[
        ["genre", "n_films", "delta_mean_mean", "sd_shift_mean", "skew_shift_mean",
         "low_share_mean", "high_share_mean", "total_extreme_share_mean", "net_asymmetry_mean",
         "wilcoxon_mean_p_holm", "wilcoxon_mean_effect_r"]].copy()
    show["wilcoxon_mean_p_holm_fmt"] = show["wilcoxon_mean_p_holm"].map(io.fmt_p)
    print(show.drop(columns=["wilcoxon_mean_p_holm"]).to_string(index=False))
    print("\nSensitivity summary:")
    print(sens_summary.to_string(index=False))
    print("\nSensitivity rank comparison:", rank_rows)


if __name__ == "__main__":
    main()
