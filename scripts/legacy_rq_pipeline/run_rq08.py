"""RQ08: Within-Film Rating Entropy Across Genres (Phase 3 analysis)."""

from __future__ import annotations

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
import metrics as M  # noqa: E402
from plot_style import apply_ieee_style, save_ieee_fig, OKABE_ITO  # noqa: E402

RQ = "RQ08_rating_entropy"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]


def per_genre_table(df: pd.DataFrame, ind: pd.DataFrame, min_count: int = 30) -> pd.DataFrame:
    rows = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        if int(mask.sum()) < min_count:
            continue
        sub = df.loc[mask]
        h = sub["shannon_entropy_normalized"].astype(float)
        gs = sub["gini_simpson_unrescaled"].astype(float)
        rows.append({
            "genre": g, "n_films": int(len(sub)),
            "H_norm_mean": float(h.mean()), "H_norm_sd": float(h.std(ddof=1)),
            "H_norm_median": float(h.median()), "H_norm_q1": float(h.quantile(0.25)),
            "H_norm_q3": float(h.quantile(0.75)), "H_norm_iqr": float(h.quantile(0.75) - h.quantile(0.25)),
            "gini_unrescaled_mean": float(gs.mean()), "gini_unrescaled_sd": float(gs.std(ddof=1)),
            "gini_unrescaled_median": float(gs.median()),
            "mean_rating_mean": float(sub["mean_rating"].mean()),
        })
    return pd.DataFrame(rows).sort_values("H_norm_mean", ascending=False).reset_index(drop=True)


def pairwise_mw(df: pd.DataFrame, ind: pd.DataFrame, value_col: str = "shannon_entropy_normalized"):
    genres = list(ind.columns)
    pmat = pd.DataFrame(np.nan, index=genres, columns=genres, dtype=float)
    dmat = pd.DataFrame(np.nan, index=genres, columns=genres, dtype=float)
    rows = []
    for i, ga in enumerate(genres):
        ma = ind[ga].astype(bool).to_numpy()
        for j, gb in enumerate(genres):
            if j <= i:
                continue
            mb = ind[gb].astype(bool).to_numpy()
            # Genres overlap: films may be in both; still test independent genre-member groups per spec,
            # and flag overlap explicitly in metadata.
            a = df.loc[ma, value_col].to_numpy(float)
            b = df.loc[mb, value_col].to_numpy(float)
            res = io.mann_whitney_full(a, b)
            overlap = int((ma & mb).sum())
            rows.append({"genre_a": ga, "genre_b": gb, "n_a": len(a), "n_b": len(b), "n_overlap_films": overlap,
                         "U": res["U"], "p": res["p"], "cliffs_delta": res["cliffs_delta"],
                         "median_diff_a_minus_b": res["median_diff"]})
            pmat.loc[ga, gb] = res["p"]
            dmat.loc[ga, gb] = res["cliffs_delta"]
    long = pd.DataFrame(rows)
    long["p_holm"] = io.holm_bonferroni(long["p"].to_numpy(float))
    long["significant_holm_0p05"] = long["p_holm"] < 0.05
    for _, r in long.iterrows():
        ga, gb = r["genre_a"], r["genre_b"]
        pmat.loc[gb, ga] = r["p"]
        dmat.loc[gb, ga] = r["cliffs_delta"]
    return long, pmat, dmat


def build_design(df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    for g in ind.columns:
        X[f"genre_{g}"] = ind[g].astype(float)
    return X, [f"genre_{g}" for g in ind.columns]


def mean_controls(df: pd.DataFrame, degree: int = 2, include_year_fe: bool = True) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    m = df["mean_rating"].astype(float).to_numpy()
    mc = m - 3.0
    X["mean_rating_c"] = mc
    X["mean_rating_c2"] = mc ** 2
    if degree >= 3:
        X["mean_rating_c3"] = mc ** 3
    if include_year_fe:
        X["log1p_n_ratings"] = np.log1p(df["n_ratings"].astype(float).to_numpy())
        yrs = df["imdb_startYear"].astype(float)
        dec = (np.floor(yrs / 10.0) * 10.0)
        dec_lbl = dec.map(lambda v: "missing" if not np.isfinite(v) else f"d{int(v)}")
        dm = pd.get_dummies(dec_lbl, prefix="dec", dtype=float)
        if "dec_missing" in dm.columns:
            dm = dm.drop(columns=["dec_missing"])
        dm = dm[sorted(dm.columns)]
        for c in dm.columns:
            X[c] = dm[c].to_numpy()
    return X


def fit_and_collect(y: np.ndarray, X: pd.DataFrame, name: str, df: pd.DataFrame):
    model, info = io.fit_ols_hc3(y, X)
    params = np.asarray(model.params, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    resid = np.asarray(y, dtype=float) - fitted
    n = len(y)
    p = len(params)
    ssr = float(np.sum(resid ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(model.rsquared)
    adj = float(model.rsquared_adj)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    row = {
        "model": name, "n": int(n), "k_params_including_intercept": int(p),
        "R2": r2, "adj_R2": adj, "RMSE": rmse, "SSR": ssr,
        "F_model": float(model.fvalue) if np.isfinite(model.fvalue) else np.nan,
        "F_model_p": float(model.f_pvalue) if np.isfinite(model.f_pvalue) else np.nan,
        "AIC_ols": float(model.aic), "BIC_ols": float(model.bic),
        "condition_number": info["design"]["condition_number_after"],
        "rank": info["design"]["rank_after"],
        "n_columns_design": info["design"]["n_columns_after"],
        "collinear_dropped": "; ".join(info["design"]["dropped_columns"]),
    }
    coef_tbl = io.ols_coef_table(model, info)
    coef_tbl.insert(0, "model", name)
    return row, coef_tbl, model, info


def main() -> None:
    t0 = time.time()
    ml = io.load_clean_table("ml_film_metrics")
    prim_mask = ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)
    prim = ml.loc[prim_mask].copy()
    assert len(prim) == 11621, len(prim)
    sens_500 = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 500)].copy()
    assert len(sens_500) == 6113, len(sens_500)
    all_ml_100 = ml.loc[ml["n_ratings"] >= 100].copy()
    assert len(all_ml_100) == 12191, len(all_ml_100)

    ind, ginfo = io.parse_genres(prim["imdb_genres"], sep=",", min_count=30, return_info=True)
    prim = pd.concat([prim, ind], axis=1)
    prim["mean_rating"] = prim["mean_rating"].astype(float)
    prim["shannon_entropy_normalized"] = prim["shannon_entropy_normalized"].astype(float)

    genre_tbl = per_genre_table(prim, ind)
    io.safe_csv(genre_tbl, OUT / "rq08_by_genre_entropy.csv")

    # Omnibus Kruskal-Wallis across genres on H_norm
    groups = [prim.loc[ind[g].astype(bool).to_numpy(), "shannon_entropy_normalized"].to_numpy(float)
              for g in ind.columns]
    kw = io.kruskal_full(groups)
    kw.update({"value": "shannon_entropy_normalized", "n_genres": len(groups), "note": "Overlapping multi-genre membership; groups not mutually exclusive."})
    io.safe_csv(pd.DataFrame([kw]), OUT / "rq08_kw_entropy_across_genres.csv")

    pw_long, pw_pmat, pw_dmat = pairwise_mw(prim, ind, "shannon_entropy_normalized")
    io.safe_csv(pw_long, OUT / "rq08_pairwise_mannwhitney_long.csv")
    io.safe_csv(pw_pmat, OUT / "rq08_pairwise_mannwhitney_p_matrix.csv", index=True)
    io.safe_csv(pw_dmat, OUT / "rq08_pairwise_cliffs_delta_matrix.csv", index=True)
    pw_sig = pw_long[pw_long["p_holm"] < 0.05].sort_values("p_holm")
    io.safe_csv(pw_sig, OUT / "rq08_pairwise_significant_holm.csv")

    y = prim["shannon_entropy_normalized"].to_numpy(float)
    XA, genre_terms = build_design(prim, ind)
    XB = mean_controls(prim, degree=2, include_year_fe=False)
    XB2 = mean_controls(prim, degree=2, include_year_fe=True)
    XB3 = mean_controls(prim, degree=3, include_year_fe=True)
    XC = pd.concat([XB2, XA[[c for c in XA.columns if c.startswith("genre_")]]], axis=1)

    models = {}
    coefs = []
    model_rows = []
    for name, X in [("A_genres_only", XA), ("B_mean_quad", XB), ("B2_mean_quad_controls", XB2), ("C_genres_plus_controls", XC)]:
        row, ct, mod, info = fit_and_collect(y, X, name, prim)
        model_rows.append(row); coefs.append(ct); models[name] = (mod, info)

    models_tbl = pd.DataFrame(model_rows)
    # Nested comparisons with R2 delta, standard nested F p, and HC3 Wald p for added block
    def ssr_of(name):
        r = models_tbl.loc[models_tbl["model"] == name].iloc[0]
        return float(r["SSR"]), int(r["k_params_including_intercept"]), int(r["n"])

    def nested_compare(small: str, big: str, block_terms: list[str] | None = None):
        s_ssr, s_k, n = ssr_of(small)
        b_ssr, b_k, _ = ssr_of(big)
        q = b_k - s_k
        f_stat = ((s_ssr - b_ssr) / q) / (b_ssr / (n - b_k)) if q > 0 and b_ssr > 0 else np.nan
        f_p = float(stats.f.sf(f_stat, q, n - b_k)) if np.isfinite(f_stat) else np.nan
        r2s = float(models_tbl.loc[models_tbl["model"] == small, "R2"].iloc[0])
        r2b = float(models_tbl.loc[models_tbl["model"] == big, "R2"].iloc[0])
        wald_p = np.nan
        if block_terms:
            mod, info = models[big]
            names = info["exog_names"]
            idx = [i for i, nm in enumerate(names) if nm in block_terms]
            if idx:
                with np.errstate(all="ignore"):
                    w = mod.wald_test(np.eye(len(names))[idx], scalar=True)
                wald_p = float(w.pvalue)
        return {
            "small_model": small, "big_model": big, "q_added_params": int(q),
            "R2_small": r2s, "R2_big": r2b, "delta_R2": r2b - r2s,
            "nested_F": float(f_stat), "nested_F_p": f_p, "wald_HC3_p_added_block": wald_p,
        }

    # cubic model fit for robustness (before nested comparisons that reference it)
    row_b3, ct_b3, mod_b3, info_b3 = fit_and_collect(y, XB3, "B3_cubic_controls", prim)
    models_tbl = pd.concat([models_tbl, pd.DataFrame([row_b3])], ignore_index=True)
    coefs.append(ct_b3)
    nested_rows = [
        nested_compare("B_mean_quad", "C_genres_plus_controls"),
        nested_compare("B2_mean_quad_controls", "C_genres_plus_controls", genre_terms),
        nested_compare("B_mean_quad", "B2_mean_quad_controls"),
        nested_compare("B2_mean_quad_controls", "B3_cubic_controls"),
    ]
    nested_tbl = pd.DataFrame(nested_rows)
    io.safe_csv(models_tbl, OUT / "rq08_nested_models.csv")
    io.safe_csv(nested_tbl, OUT / "rq08_nested_decomposition.csv")
    io.safe_csv(pd.concat(coefs, ignore_index=True), OUT / "rq08_model_coefficients.csv")

    # 4-knot spline robustness (natural cubic spline via patsy cr df=4)
    try:
        from patsy import dmatrix
        spl = dmatrix("cr(x, df=4)", {"x": prim["mean_rating"].to_numpy(float)}, return_type="dataframe")
        spl.columns = [f"spline_{i}" for i in range(spl.shape[1])]
        Xsp = pd.concat([XB2.drop(columns=[c for c in XB2.columns if c.startswith("mean_rating_c")]), spl.set_index(prim.index)], axis=1)
        row_sp, ct_sp, _, _ = fit_and_collect(y, Xsp, "B4_4df_natural_spline_controls", prim)
        io.safe_csv(pd.DataFrame([row_sp]), OUT / "rq08_spline4_robustness.csv")
        io.safe_csv(ct_sp, OUT / "rq08_spline4_coefficients.csv")
        spline_row = row_sp
    except Exception as exc:  # pragma: no cover
        spline_row = {"model": "B4_4df_natural_spline_controls", "error": repr(exc)}
        io.save_json(OUT / "rq08_spline4_robustness.json", spline_row)

    # Sensitivity scopes
    sens_rows = []
    for label, d0 in [("primary_nonadult_n100", prim), ("nonadult_n500", sens_500), ("all_ml_n100", all_ml_100)]:
        ind_s, info_s = io.parse_genres(d0["imdb_genres"], sep=",", min_count=30, return_info=True)
        if ind_s.shape[1] >= 2:
            gs = [d0.loc[ind_s[g].astype(bool).to_numpy(), "shannon_entropy_normalized"].to_numpy(float) for g in ind_s.columns]
            kws = io.kruskal_full(gs)
        else:
            kws = {"H": np.nan, "p": np.nan, "epsilon_squared": np.nan, "n": 0, "k": 0}
        sens_rows.append({
            "scope": label, "n_films": int(len(d0)), "n_with_imdb_genres": int((d0["imdb_genres"].fillna("").astype(str).str.strip() != "").sum()),
            "n_genres_included": int(ind_s.shape[1]), "sparse_excluded": str(info_s["excluded_sparse"]),
            "H_norm_mean": float(d0["shannon_entropy_normalized"].mean()),
            "H_norm_median": float(d0["shannon_entropy_normalized"].median()),
            "kw_H": kws["H"], "kw_p": kws["p"], "kw_epsilon_squared": kws["epsilon_squared"],
        })
    io.safe_csv(pd.DataFrame(sens_rows), OUT / "rq08_sensitivity_scopes.csv")

    # Outlier examples: high consensus (low entropy) near mid ratings and polarized (high entropy)
    ex = prim.copy()
    ex["title_clean"] = ex["title"].astype(str).str.strip()
    low_ex = ex[(ex["mean_rating"] >= 2.5) & (ex["mean_rating"] <= 4.0) & (ex["n_ratings"] >= 100)].sort_values("shannon_entropy_normalized").head(2)
    high_ex = ex.sort_values("shannon_entropy_normalized", ascending=False).head(2)
    ex_tbl = pd.concat([
        low_ex.assign(example_type="low_entropy_consensus"),
        high_ex.assign(example_type="high_entropy_polarized"),
    ], ignore_index=True)[["example_type", "movieId", "title_clean", "mean_rating", "std_rating", "n_ratings",
                           "shannon_entropy_normalized", "gini_simpson_unrescaled", "imdb_genre_count"]]
    io.safe_csv(ex_tbl, OUT / "rq08_outlier_examples.csv")

    # Figure
    apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    hb = ax.hexbin(prim["mean_rating"].to_numpy(float), y, gridsize=38, cmap="Blues", mincnt=1,
                   linewidths=0.15, edgecolors="white")
    # quadratic fit over observed x
    xs = np.linspace(float(prim["mean_rating"].min()), float(prim["mean_rating"].max()), 200)
    beta = np.linalg.lstsq(XB.to_numpy(float), y, rcond=None)[0]
    # use centered terms at 3.0
    yhat = beta[0] + beta[1] * (xs - 3.0) + beta[2] * (xs - 3.0) ** 2
    ax.plot(xs, yhat, color=OKABE_ITO["vermillion"], lw=1.8, label="Quadratic fit")
    ax.set_xlabel("MovieLens mean rating (0.5-5.0)")
    ax.set_ylabel("Normalized Shannon entropy H (K=10)")
    ax.set_title("(A) Mean rating vs. rating dispersion", loc="left", fontweight="bold")
    ax.set_ylim(0, 1.02)
    # label examples with simple offsets
    offsets = [(14, 14), (14, -20), (-20, 16), (-22, -22)]
    for i, (_, row) in enumerate(ex_tbl.iterrows()):
        xx = float(row["mean_rating"]); yy = float(row["shannon_entropy_normalized"])
        ax.plot(xx, yy, marker="o", ms=4.2, mfc="none", mec="#111111", mew=0.9)
        label = str(row["title_clean"])
        if len(label) > 24:
            label = label[:23] + "…"
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(f"{label}\\n({xx:.2f}, {yy:.2f})", (xx, yy), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
    ax.legend(loc="lower center", fontsize=6.8, handlelength=1.2, borderaxespad=0.2)
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("Films", fontsize=6.5)

    ax2 = fig.add_subplot(gs[0, 1])
    order = ["A_genres_only", "B_mean_quad", "B2_mean_quad_controls", "C_genres_plus_controls"]
    labels = ["A: genres\nonly", "B: mean +\nmean\u00b2", "B2: B +\ncontrols", "C: B2 +\ngenres"]
    vals = [float(models_tbl.loc[models_tbl["model"] == m, "R2"].iloc[0]) for m in order]
    adj = [float(models_tbl.loc[models_tbl["model"] == m, "adj_R2"].iloc[0]) for m in order]
    colors = [OKABE_ITO["grey"], OKABE_ITO["sky_blue"], OKABE_ITO["bluish_green"], OKABE_ITO["blue"]]
    xpos = np.arange(len(order))
    bars = ax2.bar(xpos - 0.18, vals, width=0.34, color=colors, edgecolor="white", linewidth=0.4, label="R\u00b2")
    ax2.bar(xpos + 0.18, adj, width=0.34, color=colors, alpha=0.50, edgecolor="white", linewidth=0.4, label="Adj. R\u00b2")
    for i, (v, a) in enumerate(zip(vals, adj)):
        ax2.text(i - 0.18, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax2.text(i + 0.18, a + 0.012, f"{a:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontsize=6.6)
    ax2.set_ylim(0, 0.34)
    ax2.set_ylabel("Variance explained")
    ax2.set_title("(B) Nested model R\u00b2", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.5, handlelength=1.0)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.89, bottom=0.22)
    save_ieee_fig(fig, FIG / "fig_rq08_entropy")
    plt.close(fig)

    summary = {
        "rq": "RQ08", "script": Path(__file__).name, "runtime_seconds": None,
        "scope": {
            "primary_definition": "is_imdb_non_adult_movie == True AND n_ratings >= 100",
            "primary_n": int(len(prim)),
            "sensitivity_nonadult_n500": int(len(sens_500)),
            "sensitivity_all_ml_n100": int(len(all_ml_100)),
            "genres_included": list(ind.columns), "n_genres_included": int(ind.shape[1]),
            "sparse_excluded": ginfo["excluded_sparse"],
            "entropy_definition": "Normalized Shannon entropy over 10 half-star bins, K=10 (base e divided by ln 10), 0=one bin, 1=uniform.",
            "gini_definition": "Unrescaled Gini-Simpson = 1 - sum p_k^2 (0..0.9 for 10 bins).",
        },
        "kw_entropy_across_genres": kw,
        "by_genre_primary": genre_tbl.to_dict("records"),
        "top5_entropy_genres": genre_tbl.head(5)[["genre", "n_films", "H_norm_mean", "H_norm_median"]].to_dict("records"),
        "bottom5_entropy_genres": genre_tbl.tail(5)[["genre", "n_films", "H_norm_mean", "H_norm_median"]].to_dict("records"),
        "pairwise_holm": {
            "n_pairs": int(len(pw_long)), "n_significant_holm_0p05": int((pw_long["p_holm"] < 0.05).sum()),
            "top_positive_cliffs": pw_long.sort_values("cliffs_delta", ascending=False).head(5).to_dict("records"),
            "top_negative_cliffs": pw_long.sort_values("cliffs_delta", ascending=True).head(5).to_dict("records"),
            "note": "Genre groups overlap (films can be in many genres); Mann-Whitney p-values are descriptive association tests, not independent-group partitions.",
        },
        "nested_models": models_tbl.to_dict("records"),
        "nested_decomposition": nested_tbl.to_dict("records"),
        "spline4_robustness": spline_row,
        "sensitivity_scopes": sens_rows,
        "outlier_examples": ex_tbl.to_dict("records"),
        "figures": ["fig_rq08_entropy.pdf", "fig_rq08_entropy.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq08_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq08_summary.json", summary)

    print(f"RQ08 complete in {summary['runtime_seconds']}s")
    print(f"Primary n={len(prim):,}; genres={ind.shape[1]}; sparse excluded={ginfo['excluded_sparse']}")
    print(f"KW across genres: H={kw['H']:.2f}, p={io.fmt_p(kw['p'])}, eps^2={kw['epsilon_squared']:.4f}, n={kw['n']:,}, k={kw['k']}")
    print("Nested models:")
    print(models_tbl[["model", "n", "k_params_including_intercept", "R2", "adj_R2", "RMSE", "condition_number"]].to_string(index=False))
    print("Nested decomposition:")
    print(nested_tbl.to_string(index=False))
    print("Top/bottom entropy genres:")
    print(genre_tbl[["genre", "n_films", "H_norm_mean", "H_norm_median", "gini_unrescaled_mean"]].head(5).to_string(index=False))
    print(genre_tbl[["genre", "n_films", "H_norm_mean", "H_norm_median", "gini_unrescaled_mean"]].tail(5).to_string(index=False))
    print("Pairwise significant Holm count:", int((pw_long["p_holm"] < 0.05).sum()), "/", len(pw_long))
    print("Outlier examples:\n", ex_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
