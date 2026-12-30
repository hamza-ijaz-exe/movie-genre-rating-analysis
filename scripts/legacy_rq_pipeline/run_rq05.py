"""RQ05: Genre Hybridization & Rating Dispersion (Phase 3 analysis)."""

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

RQ = "RQ05_genre_hybridization"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]

METRICS = [
    ("mean_rating", "Mean rating"),
    ("std_rating", "SD of rating"),
    ("shannon_entropy_normalized", "Normalized Shannon entropy"),
    ("gini_simpson_unrescaled", "Gini-Simpson (unrescaled)"),
    ("total_extreme_share", "Total extreme share"),
]


def group_summary(df: pd.DataFrame, group_col: str, scope: str) -> pd.DataFrame:
    rows = []
    for grp in sorted(df[group_col].dropna().unique().tolist()):
        sub = df.loc[df[group_col] == grp]
        row = {
            "scope": scope, "grouping": group_col, "group": str(grp), "n_films": int(len(sub)),
            "mean_rating_mean": float(sub["mean_rating"].mean()),
            "mean_rating_sd_across_films": float(sub["mean_rating"].std(ddof=1)),
            "mean_rating_median": float(sub["mean_rating"].median()),
            "mean_std_rating": float(sub["std_rating"].mean()),
            "mean_entropy_norm": float(sub["shannon_entropy_normalized"].mean()),
            "median_entropy_norm": float(sub["shannon_entropy_normalized"].median()),
            "mean_gini_simpson_unrescaled": float(sub["gini_simpson_unrescaled"].mean()),
            "mean_total_extreme_share": float(sub["total_extreme_share"].mean()),
            "median_total_extreme_share": float(sub["total_extreme_share"].median()),
            "mean_n_ratings": float(sub["n_ratings"].mean()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def single_vs_multi_tests(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    single = df.loc[df["imdb_genre_count"] == 1]
    multi = df.loc[df["imdb_genre_count"] >= 2]
    rows = []
    for col, label in METRICS:
        res = io.mann_whitney_full(multi[col].to_numpy(float), single[col].to_numpy(float))
        rows.append({
            "scope": scope, "metric": col, "metric_label": label,
            "group1": "multi (k>=2)", "group2": "single (k=1)",
            "n1": res["n1"], "n2": res["n2"], "U": res["U"], "p": res["p"],
            "cliffs_delta": res["cliffs_delta"], "rank_biserial": res["rank_biserial"],
            "median_diff_multi_minus_single": res["median_diff"],
            "mean_diff_multi_minus_single": res["mean_diff"],
            "mean_single": float(single[col].mean()), "mean_multi": float(multi[col].mean()),
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = io.holm_bonferroni(out["p"].to_numpy(float))
    return out


def kruskal_by_k(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    ks = sorted(df["imdb_genre_count"].dropna().unique().tolist())
    for col, label in METRICS:
        groups = [df.loc[df["imdb_genre_count"] == k, col].to_numpy(float) for k in ks]
        kw = io.kruskal_full(groups)
        row = {"scope": scope, "metric": col, "metric_label": label, "n": kw["n"], "k_groups": kw["k"],
               "H": kw["H"], "p": kw["p"], "epsilon_squared": kw["epsilon_squared"]}
        for k, arr in zip(ks, groups):
            row[f"n_k{int(k)}"] = int(len(arr))
            row[f"mean_k{int(k)}"] = float(np.mean(arr))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = io.holm_bonferroni(out["p"].to_numpy(float))
    return out


def pairwise_k_tests(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    ks = sorted(df["imdb_genre_count"].dropna().unique().tolist())
    for col, label in METRICS:
        metric_rows = []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a = df.loc[df["imdb_genre_count"] == ks[i], col].to_numpy(float)
                b = df.loc[df["imdb_genre_count"] == ks[j], col].to_numpy(float)
                res = io.mann_whitney_full(b, a)  # group1 higher k
                metric_rows.append({
                    "scope": scope, "metric": col, "metric_label": label,
                    "group_a": f"k={int(ks[i])}", "group_b": f"k={int(ks[j])}",
                    "n_a": res["n2"], "n_b": res["n1"], "U_b_vs_a": res["U"], "p": res["p"],
                    "cliffs_delta_b_minus_a": res["cliffs_delta"],
                    "median_diff_b_minus_a": res["median_diff"],
                })
        m = pd.DataFrame(metric_rows)
        if len(m):
            m["p_holm"] = io.holm_bonferroni(m["p"].to_numpy(float))
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def build_ols(df: pd.DataFrame, outcome: str, mode: str, label: str):
    import statsmodels.api as sm
    d = df.loc[df["imdb_startYear"].notna()].copy()
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    if mode == "is_multi":
        X["is_multi_genre"] = (d["imdb_genre_count"] >= 2).astype(float)
    elif mode == "k_dummies":
        X["k2"] = (d["imdb_genre_count"] == 2).astype(float)
        X["k3"] = (d["imdb_genre_count"] == 3).astype(float)
    else:
        raise ValueError(mode)
    X["mean_rating"] = d["mean_rating"].astype(float)
    X["mean_rating_sq"] = d["mean_rating"].astype(float) ** 2
    X["log1p_n_ratings"] = np.log1p(d["n_ratings"].astype(float))
    dec = (np.floor(d["imdb_startYear"].to_numpy(float) / 10.0) * 10.0).astype(int)
    dec_s = pd.Series([f"d{int(v)}" for v in dec], index=d.index)
    dm = pd.get_dummies(dec_s, prefix="dec", dtype=float)
    dm_cols = sorted(dm.columns.tolist())
    dm = dm[dm_cols]
    dropped_ref = dm_cols[0]
    if len(dm_cols) > 1:
        X = pd.concat([X, dm[dm_cols[1:]]], axis=1)
    Xc, dropped, diag = io.drop_collinear_columns(X)
    model = sm.OLS(d[outcome].to_numpy(float), Xc.to_numpy(float)).fit(cov_type="HC3")
    # focus terms' Holm p if is_multi or k dummies
    coef = io.ols_coef_table(model, {"exog_names": list(Xc.columns), "n": int(len(d))})
    term_mask = coef["term"].isin(["is_multi_genre", "k2", "k3"])
    coef["p_holm_focus"] = np.nan
    if term_mask.any():
        coef.loc[term_mask, "p_holm_focus"] = io.holm_bonferroni(coef.loc[term_mask, "p"].to_numpy(float))
    coef.insert(0, "scope", label)
    coef.insert(1, "outcome", outcome)
    coef.insert(2, "mode", mode)
    info = {
        "scope": label, "outcome": outcome, "mode": mode, "n": int(len(d)),
        "r2": float(model.rsquared), "adj_r2": float(model.rsquared_adj),
        "f_stat": float(model.fvalue) if model.fvalue is not None else np.nan,
        "dropped_columns": dropped, "rank_before": diag["rank_before"],
        "rank_after": diag["rank_after"], "condition_number": diag["condition_number_after"],
        "n_columns": int(Xc.shape[1]), "decade_reference_dropped": dropped_ref,
    }
    return coef, info


def hybrid_pairs(df: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    d = df.loc[df["imdb_genre_count"] == 2].copy()
    def pair_key(s: str) -> str:
        toks = sorted([t.strip() for t in str(s).split(",") if t.strip()])
        return " + ".join(toks) if len(toks) == 2 else ""
    d["pair"] = [pair_key(s) for s in d["imdb_genres"]]
    d = d.loc[d["pair"] != ""]
    rows = []
    for pair, sub in d.groupby("pair", observed=True):
        if len(sub) < min_n:
            continue
        rows.append({
            "pair": pair, "n_films": int(len(sub)),
            "mean_entropy_norm": float(sub["shannon_entropy_normalized"].mean()),
            "sd_entropy_norm": float(sub["shannon_entropy_normalized"].std(ddof=1)),
            "median_entropy_norm": float(sub["shannon_entropy_normalized"].median()),
            "mean_gini_simpson_unrescaled": float(sub["gini_simpson_unrescaled"].mean()),
            "mean_std_rating": float(sub["std_rating"].mean()),
            "mean_rating": float(sub["mean_rating"].mean()),
            "mean_total_extreme_share": float(sub["total_extreme_share"].mean()),
            "mean_n_ratings": float(sub["n_ratings"].mean()),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["entropy_rank_desc"] = out["mean_entropy_norm"].rank(ascending=False, method="min").astype(int)
        out["sd_rank_desc"] = out["sd_entropy_norm"].rank(ascending=False, method="min").astype(int)
        out = out.sort_values(["n_films", "pair"], ascending=[False, True]).reset_index(drop=True)
    return out


def main() -> None:
    t0 = time.time()
    ml = io.load_clean_table("ml_film_metrics")
    prim = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)].copy()
    assert len(prim) == 11621, len(prim)
    prim["imdb_genre_count"] = prim["imdb_genre_count"].astype(int)
    prim["ml_genre_count_int"] = prim["ml_genre_count"].astype(int)
    prim["ml_k_group"] = prim["ml_genre_count_int"].map(lambda k: str(k) if k <= 3 else "4+")

    n500 = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 500)].copy()
    n500["imdb_genre_count"] = n500["imdb_genre_count"].astype(int)
    all_ml100 = ml.loc[ml["n_ratings"] >= 100].copy()
    all_ml100["imdb_genre_count"] = all_ml100["imdb_genre_count"].astype(float)
    all_ml100["ml_genre_count_int"] = all_ml100["ml_genre_count"].astype(int)
    all_ml100["ml_k_group"] = all_ml100["ml_genre_count_int"].map(lambda k: str(k) if k <= 3 else "4+")
    all_ml100_imdb_avail = all_ml100.loc[all_ml100["imdb_genre_count"].notna()].copy()
    all_ml100_imdb_avail["imdb_genre_count"] = all_ml100_imdb_avail["imdb_genre_count"].astype(int)

    # Summaries across scopes/groupings
    sum_frames = [
        group_summary(prim, "imdb_genre_count", "primary_nonadult_n100_IMDb_k"),
        group_summary(prim, "ml_k_group", "primary_nonadult_n100_ML_uncapped_k"),
        group_summary(n500, "imdb_genre_count", "sens_nonadult_n500_IMDb_k"),
        group_summary(all_ml100_imdb_avail, "imdb_genre_count", "sens_all_ml_n100_IMDb_k_available"),
        group_summary(all_ml100, "ml_k_group", "sens_all_ml_n100_ML_uncapped_k"),
    ]
    summary_tbl = pd.concat(sum_frames, ignore_index=True)
    io.safe_csv(summary_tbl, OUT / "rq05_dispersion_by_genre_count.csv")

    # Primary tests
    svm = single_vs_multi_tests(prim, "primary_nonadult_n100")
    io.safe_csv(svm, OUT / "rq05_single_vs_multi_tests.csv")
    kw = kruskal_by_k(prim, "primary_nonadult_n100")
    io.safe_csv(kw, OUT / "rq05_kruskal_by_k.csv")
    pair = pairwise_k_tests(prim, "primary_nonadult_n100")
    io.safe_csv(pair, OUT / "rq05_pairwise_k_tests.csv")

    # Sensitivity tests for k>=500 and all ML
    svm_500 = single_vs_multi_tests(n500, "sens_nonadult_n500")
    kw_500 = kruskal_by_k(n500, "sens_nonadult_n500")
    svm_all = single_vs_multi_tests(all_ml100_imdb_avail, "sens_all_ml_n100_IMDb_available")
    kw_all = kruskal_by_k(all_ml100_imdb_avail, "sens_all_ml_n100_IMDb_available")
    io.safe_csv(pd.concat([svm, svm_500, svm_all], ignore_index=True), OUT / "rq05_sensitivity_single_vs_multi.csv")
    io.safe_csv(pd.concat([kw, kw_500, kw_all], ignore_index=True), OUT / "rq05_sensitivity_kruskal.csv")

    # OLS models: entropy & std rating ~ is_multi / k dummies + controls
    ols_models = {}
    coef_frames = []
    for outcome in ["shannon_entropy_normalized", "std_rating"]:
        for mode in ["is_multi", "k_dummies"]:
            coef, info = build_ols(prim, outcome, mode, "primary_nonadult_n100")
            key = f"{outcome}_{mode}"
            ols_models[key] = info
            ols_models[key]["focus_terms"] = coef.loc[coef["term"].isin(["is_multi_genre", "k2", "k3"])].to_dict("records")
            coef_frames.append(coef)
            io.safe_csv(coef, OUT / f"rq05_ols_{outcome}_{mode}.csv")
    # sensitivity OLS on n500 and all-ML for entropy is_multi
    coef_s500, info_s500 = build_ols(n500, "shannon_entropy_normalized", "is_multi", "sens_nonadult_n500")
    coef_sall, info_sall = build_ols(all_ml100_imdb_avail, "shannon_entropy_normalized", "is_multi", "sens_all_ml_n100_IMDb_available")
    io.safe_csv(pd.concat([coef_s500, coef_sall], ignore_index=True), OUT / "rq05_sensitivity_ols_entropy_is_multi.csv")
    ols_models["sensitivity_n500_entropy_is_multi"] = info_s500
    ols_models["sensitivity_all_ml_n100_entropy_is_multi"] = info_sall

    # Hybrid pairs
    pairs_prim = hybrid_pairs(prim, min_n=30)
    pairs_prim.insert(0, "scope", "primary_nonadult_n100")
    top_down = pairs_prim.sort_values("n_films", ascending=False).head(15).copy()
    top_down["rank_by_mean_entropy_desc"] = top_down["mean_entropy_norm"].rank(ascending=False, method="min").astype(int)
    top_down = top_down.sort_values("mean_entropy_norm", ascending=False).reset_index(drop=True)
    top_down.insert(0, "rank_entropy", np.arange(1, len(top_down) + 1))
    io.safe_csv(top_down, OUT / "rq05_top_hybrid_pairs.csv")
    io.safe_csv(pairs_prim.sort_values("mean_entropy_norm", ascending=False), OUT / "rq05_all_hybrid_pairs_n30.csv")
    pairs_500 = hybrid_pairs(n500, min_n=30)

    # Single-genre baseline
    single = prim.loc[prim["imdb_genre_count"] == 1]
    baseline_entropy = float(single["shannon_entropy_normalized"].mean())
    baseline_sd = float(single["std_rating"].mean())

    # Sensitivity comparison for k group means (entropy)
    def compare_k_means(base_scope_label: str, sens_tbl: pd.DataFrame) -> dict:
        b = summary_tbl[(summary_tbl["scope"] == base_scope_label) & (summary_tbl["grouping"] == "imdb_genre_count")]
        s = sens_tbl[sens_tbl["grouping"] == "imdb_genre_count"]
        m = b[["group", "mean_entropy_norm"]].merge(s[["group", "mean_entropy_norm"]], on="group", suffixes=("_p", "_s"))
        sp = io.spearman_full(m["mean_entropy_norm_p"], m["mean_entropy_norm_s"])
        return {"n_groups": int(len(m)), "spearman_k_entropy": sp["rho"], "p": sp["p"],
                "direction_holds": bool((m["mean_entropy_norm_s"].diff().dropna() >= -1e-12).all()) if len(m) > 1 else None}

    sens_comp_500 = compare_k_means("primary_nonadult_n100_IMDb_k", summary_tbl[summary_tbl["scope"] == "sens_nonadult_n500_IMDb_k"])
    sens_comp_all = compare_k_means("primary_nonadult_n100_IMDb_k", summary_tbl[summary_tbl["scope"] == "sens_all_ml_n100_IMDb_k_available"])
    # hybrid pair top3 entropy comparison
    p500_top = pairs_500.sort_values("mean_entropy_norm", ascending=False).head(3)["pair"].tolist()
    p_prim_top = top_down.sort_values("mean_entropy_norm", ascending=False).head(3)["pair"].tolist()
    top_pair_n_primary = pairs_prim.sort_values("n_films", ascending=False).head(3)["pair"].tolist()
    top_pair_n_500 = pairs_500.sort_values("n_films", ascending=False).head(3)["pair"].tolist()

    # Figure
    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.15), gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax1, ax2 = axes
    k_vals = [1, 2, 3]
    data = [prim.loc[prim["imdb_genre_count"] == k, "shannon_entropy_normalized"].to_numpy(float) for k in k_vals]
    parts = ax1.violinplot(data, positions=k_vals, widths=0.72, showmeans=False, showextrema=False, showmedians=False)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor([OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"]][i])
        body.set_edgecolor("none"); body.set_alpha(0.40)
    ax1.boxplot(data, positions=k_vals, widths=0.28, patch_artist=False, showfliers=False,
                medianprops={"color": "#222222", "lw": 1.0},
                boxprops={"color": "#333333", "lw": 0.7}, whiskerprops={"color": "#333333", "lw": 0.7},
                capprops={"color": "#333333", "lw": 0.7})
    for i, k in enumerate(k_vals):
        arr = data[i]
        ci = io.bootstrap_ci_1d(arr, stat="mean", n_boot=500, seed=io.SEED + k)
        ax1.errorbar(k, ci["estimate"], yerr=[[ci["estimate"] - ci["ci_low"]], [ci["ci_high"] - ci["estimate"]]],
                     fmt="o", color="#111111", ms=3.2, capsize=2.2, lw=0.9, zorder=5, label="Mean +/- 95% bootstrap CI" if i == 0 else None)
    ax1.set_xticks(k_vals); ax1.set_xticklabels(["k=1\n(single)", "k=2", "k=3"])
    ax1.set_xlabel("IMDb genre count k (capped at 3)")
    ax1.set_ylabel("Normalized Shannon entropy (K=10)")
    ax1.set_title("(A) Entropy by IMDb genre count", loc="left", fontweight="bold")
    ml4 = prim.loc[prim["ml_genre_count_int"] >= 4]
    note = f"ML uncapped k=4+ sensitivity: n={len(ml4):,}, mean H={ml4['shannon_entropy_normalized'].mean():.3f}"
    ax1.text(0.02, 0.02, note, transform=ax1.transAxes, fontsize=6.5, va="bottom", ha="left", color="#333333")
    ax1.legend(loc="upper left", fontsize=6.5, handlelength=1.2)

    top10 = top_down.head(10).sort_values("mean_entropy_norm", ascending=True).reset_index(drop=True)
    ypos = np.arange(len(top10))
    ax2.barh(ypos, top10["mean_entropy_norm"], color=OKABE_ITO["blue"], height=0.70, edgecolor="white", linewidth=0.4)
    ax2.axvline(baseline_entropy, color=OKABE_ITO["vermillion"], ls="--", lw=1.1,
                label=f"Single-genre baseline H={baseline_entropy:.3f}")
    ax2.set_yticks(ypos); ax2.set_yticklabels([f"{p} (n={int(n)})" for p, n in zip(top10["pair"], top10["n_films"])], fontsize=6.5)
    ax2.set_xlabel("Mean normalized Shannon entropy")
    ax2.set_title("(B) Top-10 frequent hybrid pairs by entropy", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.5, handlelength=1.5)
    ax2.margins(y=0.02)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.15, wspace=0.44)
    save_ieee_fig(fig, FIG / "fig_rq05_hybridization")
    plt.close(fig)

    # Headline primary numbers
    h_svm = svm.set_index("metric")
    h_kw = kw.set_index("metric")
    summary = {
        "rq": "RQ05", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "is_imdb_non_adult_movie == True AND n_ratings >= 100",
            "primary_n": int(len(prim)),
            "imdb_k_counts": {str(int(k)): int((prim["imdb_genre_count"] == k).sum()) for k in [1, 2, 3]},
            "ml_k_counts_primary": {str(k): int(v) for k, v in prim["ml_k_group"].value_counts().sort_index().items()},
            "sensitivity_n500": int(len(n500)),
            "sensitivity_all_ml_n100": int(len(all_ml100)),
            "sensitivity_all_ml_n100_imdb_k_available": int(len(all_ml100_imdb_avail)),
            "imdb_genre_count_cap_note": "IMDb genre_count is capped at 3; MovieLens uncapped count is reported as sensitivity.",
        },
        "dispersion_by_genre_count": summary_tbl.to_dict("records"),
        "primary_single_vs_multi": svm.to_dict("records"),
        "primary_kruskal_by_k": kw.to_dict("records"),
        "primary_pairwise_k": pair.to_dict("records"),
        "ols_models": ols_models,
        "hybrid_pairs": {
            "primary_n_exact_2_imdb_genre_films": int((prim["imdb_genre_count"] == 2).sum()),
            "min_pair_n": 30,
            "n_pairs_ge30": int(len(pairs_prim)),
            "top15_most_frequent": top_down.to_dict("records"),
            "top3_by_entropy_primary": p_prim_top,
            "top3_by_entropy_n500": p500_top,
            "top3_by_frequency_primary": top_pair_n_primary,
            "top3_by_frequency_n500": top_pair_n_500,
            "single_genre_baseline_entropy": baseline_entropy,
            "single_genre_baseline_mean_sd": baseline_sd,
        },
        "sensitivity": {
            "n500_entropy_k_comparison": sens_comp_500,
            "all_ml_n100_entropy_k_comparison": sens_comp_all,
            "n500_kruskal": kw_500.to_dict("records"),
            "all_ml_n100_kruskal": kw_all.to_dict("records"),
            "top3_hybrid_pairs_changed_n500": bool(p_prim_top != p500_top),
            "top3_frequent_pairs_changed_n500": bool(top_pair_n_primary != top_pair_n_500),
            "ols_entropy_is_multi_r2_primary": ols_models["shannon_entropy_normalized_is_multi"]["r2"],
            "ols_entropy_is_multi_r2_n500": info_s500["r2"],
            "ols_entropy_is_multi_r2_all_ml": info_sall["r2"],
        },
        "headline": {
            "single_vs_multi_entropy": h_svm.loc["shannon_entropy_normalized"].to_dict(),
            "single_vs_multi_mean_rating": h_svm.loc["mean_rating"].to_dict(),
            "kw_entropy": h_kw.loc["shannon_entropy_normalized"].to_dict(),
            "kw_mean_rating": h_kw.loc["mean_rating"].to_dict(),
            "ols_entropy_is_multi_focus": ols_models["shannon_entropy_normalized_is_multi"]["focus_terms"],
            "ols_entropy_k_focus": ols_models["shannon_entropy_normalized_k_dummies"]["focus_terms"],
        },
        "figures": ["fig_rq05_hybridization.pdf", "fig_rq05_hybridization.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq05_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq05_summary.json", summary)

    print(f"RQ05 complete in {summary['runtime_seconds']}s")
    print("Primary n=11,621; IMDb k counts:", summary["scope"]["imdb_k_counts"], "; ML k counts:", summary["scope"]["ml_k_counts_primary"])
    print("Single vs multi tests:")
    print(svm[["metric", "metric_label", "n1", "n2", "U", "p", "p_holm", "cliffs_delta", "mean_diff_multi_minus_single"]].to_string(index=False))
    print("KW by k:")
    print(kw[["metric", "metric_label", "n", "k_groups", "H", "p", "p_holm", "epsilon_squared"]].to_string(index=False))
    print("OLS entropy is_multi focus:", ols_models["shannon_entropy_normalized_is_multi"]["focus_terms"], "R2=", ols_models["shannon_entropy_normalized_is_multi"]["r2"])
    print("OLS entropy k focus:", ols_models["shannon_entropy_normalized_k_dummies"]["focus_terms"])
    print("Top hybrid pairs by entropy:")
    print(top_down[["pair", "n_films", "mean_entropy_norm", "sd_entropy_norm", "mean_rating"]].to_string(index=False))
    print("Sensitivity:", sens_comp_500, sens_comp_all)


if __name__ == "__main__":
    main()
