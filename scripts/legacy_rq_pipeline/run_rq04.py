"""RQ04: Film Age vs. Genre Ratings & Disagreement (Phase 3 analysis).

Two lenses:
  Lens A: release-era cohort (film-level, ml_film_metrics primary scope).
  Lens B: film age at rating time (movieId x age-bucket cell histogram sums).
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "04_src"))
import io_utils as io  # noqa: E402
import metrics as M  # noqa: E402
from plot_style import apply_ieee_style, save_ieee_fig, OKABE_ITO  # noqa: E402

RQ = "RQ04_film_age"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]

DECADES = ["<=1959", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020-2023"]
DECADE_INDEX = {d: i for i, d in enumerate(DECADES)}
AGE_BUCKETS = ["0-1", "2-4", "5-9", "10-19", "20-29", "30+"]
AGE_ORDER = {b: i for i, b in enumerate(AGE_BUCKETS)}
AGE_EDGES = [0, 1, 2, 4, 5, 9, 10, 19, 20, 29, 30, 10_000]
MIN_CELL_N = 30
MIN_VOTES = 30


def age_bucket_from_years(age: np.ndarray) -> np.ndarray:
    """Map non-negative integer ages to bucket labels."""
    out = np.full(len(age), "", dtype=object)
    out[(age >= 0) & (age <= 1)] = "0-1"
    out[(age >= 2) & (age <= 4)] = "2-4"
    out[(age >= 5) & (age <= 9)] = "5-9"
    out[(age >= 10) & (age <= 19)] = "10-19"
    out[(age >= 20) & (age <= 29)] = "20-29"
    out[age >= 30] = "30+"
    return out


def lens_a(ml: pd.DataFrame, imdb: pd.DataFrame) -> dict:
    prim = ml.loc[ml["is_imdb_non_adult_movie"] & (ml["n_ratings"] >= 100)].copy()
    assert len(prim) == 11621, len(prim)
    prim["release_decade"] = [io.decade_label(y, "rq04") for y in prim["imdb_startYear"].to_numpy(float)]
    assert prim["release_decade"].isin(DECADES).all()
    ind, ginfo = io.parse_genres(prim["imdb_genres"], sep=",", min_count=30, return_info=True)
    genre_cols = list(ind.columns)
    prim = pd.concat([prim, ind], axis=1)

    # Overall decade table
    ov_rows = []
    for d in DECADES:
        sub = prim.loc[prim["release_decade"] == d]
        if len(sub) == 0:
            continue
        ov_rows.append({
            "release_decade": d, "decade_index": DECADE_INDEX[d], "n_films": int(len(sub)),
            "mean_rating": float(sub["mean_rating"].mean()),
            "sd_rating": float(sub["mean_rating"].std(ddof=1)),
            "median_rating": float(sub["mean_rating"].median()),
            "mean_entropy_norm": float(sub["shannon_entropy_normalized"].mean()),
            "sd_entropy_norm": float(sub["shannon_entropy_normalized"].std(ddof=1)),
            "median_entropy_norm": float(sub["shannon_entropy_normalized"].median()),
            "mean_gini_simpson_unrescaled": float(sub["gini_simpson_unrescaled"].mean()),
            "mean_std_rating": float(sub["std_rating"].mean()),
        })
    ov = pd.DataFrame(ov_rows)
    io.safe_csv(ov, OUT / "rq04_lensA_overall_decades.csv")

    # Genre x decade cells (all cells exported; tests use n>=30)
    cell_rows = []
    for g in genre_cols:
        gmask = prim[g].to_numpy() == 1
        for d in DECADES:
            sub = prim.loc[gmask & (prim["release_decade"] == d)]
            if len(sub) == 0:
                continue
            cell_rows.append({
                "genre": g, "release_decade": d, "decade_index": DECADE_INDEX[d],
                "n_films": int(len(sub)),
                "mean_rating": float(sub["mean_rating"].mean()),
                "sd_rating": float(sub["mean_rating"].std(ddof=1)) if len(sub) > 1 else np.nan,
                "median_rating": float(sub["mean_rating"].median()),
                "mean_entropy_norm": float(sub["shannon_entropy_normalized"].mean()),
                "median_entropy_norm": float(sub["shannon_entropy_normalized"].median()),
                "mean_gini_simpson_unrescaled": float(sub["gini_simpson_unrescaled"].mean()),
                "mean_std_rating": float(sub["std_rating"].mean()),
                "meets_min_cell_n30": bool(len(sub) >= MIN_CELL_N),
            })
    cells = pd.DataFrame(cell_rows)
    io.safe_csv(cells, OUT / "rq04_lensA_genre_decade_cells.csv")

    test_rows = []
    for g in genre_cols:
        cinfo = cells[(cells["genre"] == g) & (cells["meets_min_cell_n30"])].sort_values("decade_index")
        n_cells = int(len(cinfo))
        if n_cells >= 4:
            sp_mean = io.spearman_full(cinfo["decade_index"].to_numpy(float), cinfo["mean_rating"].to_numpy(float))
            sp_ent = io.spearman_full(cinfo["decade_index"].to_numpy(float), cinfo["mean_entropy_norm"].to_numpy(float))
        else:
            sp_mean = {"n": n_cells, "rho": np.nan, "p": np.nan, "ci_low": np.nan, "ci_high": np.nan}
            sp_ent = {"n": n_cells, "rho": np.nan, "p": np.nan, "ci_low": np.nan, "ci_high": np.nan}
        # KW across decades on film-level metrics, groups with n>=30
        gmask = prim[g].to_numpy() == 1
        rating_groups = []
        ent_groups = []
        used_decades = []
        for d in DECADES:
            sub = prim.loc[gmask & (prim["release_decade"] == d)]
            if len(sub) >= MIN_CELL_N:
                rating_groups.append(sub["mean_rating"].to_numpy(float))
                ent_groups.append(sub["shannon_entropy_normalized"].to_numpy(float))
                used_decades.append(d)
        kw_rating = io.kruskal_full(rating_groups)
        kw_ent = io.kruskal_full(ent_groups)
        test_rows.append({
            "genre": g, "n_films": int(gmask.sum()),
            "n_decade_cells_total": int((cells["genre"] == g).sum()),
            "n_decade_cells_n30": n_cells,
            "decades_used_n30": "; ".join(used_decades),
            "spearman_rating_n_cells": sp_mean["n"], "spearman_rating_rho": sp_mean["rho"],
            "spearman_rating_p": sp_mean["p"], "spearman_rating_ci_low": sp_mean["ci_low"],
            "spearman_rating_ci_high": sp_mean["ci_high"],
            "spearman_entropy_n_cells": sp_ent["n"], "spearman_entropy_rho": sp_ent["rho"],
            "spearman_entropy_p": sp_ent["p"], "spearman_entropy_ci_low": sp_ent["ci_low"],
            "spearman_entropy_ci_high": sp_ent["ci_high"],
            "kw_rating_H": kw_rating["H"], "kw_rating_p": kw_rating["p"],
            "kw_rating_eps2": kw_rating["epsilon_squared"], "kw_rating_n": kw_rating["n"],
            "kw_rating_k": kw_rating["k"],
            "kw_entropy_H": kw_ent["H"], "kw_entropy_p": kw_ent["p"],
            "kw_entropy_eps2": kw_ent["epsilon_squared"], "kw_entropy_n": kw_ent["n"],
            "kw_entropy_k": kw_ent["k"],
        })
    tests = pd.DataFrame(test_rows)
    for col in ["spearman_rating_p", "spearman_entropy_p", "kw_rating_p", "kw_entropy_p"]:
        tests[col.replace("_p", "_p_holm")] = io.holm_bonferroni(tests[col].to_numpy(float))
    tests["spearman_rating_p_holm"] = tests["spearman_rating_p_holm"].fillna(1.0)
    tests["spearman_entropy_p_holm"] = tests["spearman_entropy_p_holm"].fillna(1.0)
    tests["kw_rating_p_holm"] = tests["kw_rating_p_holm"].fillna(1.0)
    tests["kw_entropy_p_holm"] = tests["kw_entropy_p_holm"].fillna(1.0)
    io.safe_csv(tests, OUT / "rq04_lensA_genre_tests.csv")

    # IMDb broad-catalog release-decade cross-check (numVotes >= 1000, non-adult, valid year)
    imdb_c = imdb.loc[imdb["is_non_adult"] & imdb["has_valid_year"] & (imdb["numVotes"] >= 1000)].copy()
    imdb_c["release_decade"] = [io.decade_label(y, "rq04") for y in imdb_c["startYear"].to_numpy(float)]
    imdb_c = imdb_c.loc[imdb_c["release_decade"].isin(DECADES)]
    rows = []
    for d in DECADES:
        sub = imdb_c.loc[imdb_c["release_decade"] == d]
        if len(sub) == 0:
            continue
        rows.append({
            "release_decade": d, "decade_index": DECADE_INDEX[d], "n_imdb_movies": int(len(sub)),
            "mean_imdb_rating": float(sub["averageRating"].mean()),
            "sd_imdb_rating": float(sub["averageRating"].std(ddof=1)),
            "median_imdb_rating": float(sub["averageRating"].median()),
            "mean_numVotes": float(sub["numVotes"].mean()),
        })
    imdb_dec = pd.DataFrame(rows)
    io.safe_csv(imdb_dec, OUT / "rq04_imdb_decade_crosscheck.csv")
    sp_cross = io.spearman_full(
        imdb_dec["mean_imdb_rating"].to_numpy(float),
        ov.set_index("release_decade").reindex(imdb_dec["release_decade"])["mean_rating"].to_numpy(float))

    return {
        "primary_n": int(len(prim)),
        "genres_included": genre_cols, "sparse_excluded": ginfo["excluded_sparse"],
        "overall_decades": ov.to_dict("records"),
        "genre_decade_cells_n": int(len(cells)),
        "genre_decade_cells_n30": int(cells["meets_min_cell_n30"].sum()),
        "genre_decade_cells_excluded_n30": int((~cells["meets_min_cell_n30"]).sum()),
        "genres_with_lt4_cells_n30": tests.loc[tests["n_decade_cells_n30"] < 4, "genre"].tolist(),
        "genre_tests": tests.to_dict("records"),
        "imdb_crosscheck_decades": imdb_dec.to_dict("records"),
        "imdb_decade_mean_corr_with_ml": sp_cross,
        "imdb_crosscheck_n": int(len(imdb_c)),
    }


def build_pooled_bins(rows: pd.DataFrame) -> tuple[float, float, float]:
    """Mean, normalized Shannon entropy, Gini-Simpson from summed 10-bin rows."""
    counts = rows[io.BIN_COLS].sum(axis=0).to_numpy(float)
    return (M.mean_from_hist(counts), M.shannon_entropy_normalized_from_hist(counts),
            M.gini_simpson_unrescaled_from_hist(counts))


def lens_b(year_hists: pd.DataFrame, joined: pd.DataFrame) -> dict:
    meta = joined[["movieId", "imdb_startYear", "imdb_genres", "imdb_isAdult", "imdb_titleType"]].copy()
    meta = meta.loc[meta["imdb_startYear"].notna() & (meta["imdb_isAdult"] == 0) &
                    (meta["imdb_titleType"] == "movie") & (meta["imdb_genres"].str.strip() != "")]
    y = year_hists.merge(meta, on="movieId", how="inner", validate="many_to_one")
    rows_meta = int(len(y))
    y["film_age"] = y["rating_year"].astype(float) - y["imdb_startYear"].astype(float)
    neg = y.loc[y["film_age"] < 0]
    neg_info = {
        "rows_before_negative_exclusion": rows_meta,
        "negative_film_age_rows": int(len(neg)),
        "negative_film_age_movies": int(neg["movieId"].nunique()),
        "negative_film_age_votes": int(neg["n_votes"].sum()),
        "note": "Excluded from Lens B: rating_year - imdb_startYear < 0.",
    }
    y = y.loc[y["film_age"] >= 0].copy()
    y["age_bucket"] = age_bucket_from_years(y["film_age"].to_numpy(int))
    assert (y["age_bucket"] != "").all()

    # movie x age-bucket cell histogram aggregation
    grp_cols = ["movieId", "imdb_startYear", "imdb_genres", "age_bucket"]
    cells = y.groupby(grp_cols, observed=True, as_index=False)[["n_votes"] + io.BIN_COLS].sum()
    cells["release_decade"] = [io.decade_label(v, "rq04") for v in cells["imdb_startYear"].to_numpy(float)]
    cells["age_order"] = cells["age_bucket"].map(AGE_ORDER).astype(int)
    cells_all_n = int(len(cells))
    cells_all_movies = int(cells["movieId"].nunique())
    cells = cells.loc[cells["n_votes"] >= MIN_VOTES].copy()
    dropped_cells = cells_all_n - int(len(cells))
    cells["mean_rating_cell"] = [M.mean_from_hist(r) for r in cells[io.BIN_COLS].to_numpy(float)]
    cells["entropy_cell"] = [M.shannon_entropy_normalized_from_hist(r) for r in cells[io.BIN_COLS].to_numpy(float)]
    cells["gini_cell"] = [M.gini_simpson_unrescaled_from_hist(r) for r in cells[io.BIN_COLS].to_numpy(float)]
    cells["std_cell"] = [M.std_from_hist(r, ddof=1) for r in cells[io.BIN_COLS].to_numpy(float)]

    # genre indicators at movie level (unique movies in filtered cells)
    movie_meta = cells[["movieId", "imdb_genres"]].drop_duplicates("movieId").set_index("movieId")
    ind, ginfo = io.parse_genres(movie_meta["imdb_genres"], sep=",", min_count=30, return_info=True)
    genre_cols = list(ind.columns)
    cells = cells.merge(ind.reset_index(), on="movieId", how="left", validate="many_to_one")
    for g in genre_cols:
        cells[g] = cells[g].fillna(0).astype(np.int8)
    io.safe_csv(cells, OUT / "rq04_lensB_cells_n30.csv")

    # Overall age bucket table
    ov_rows = []
    for b in AGE_BUCKETS:
        sub = cells.loc[cells["age_bucket"] == b]
        if len(sub) == 0:
            continue
        ov_rows.append({
            "age_bucket": b, "age_order": AGE_ORDER[b], "n_cells": int(len(sub)),
            "n_movies": int(sub["movieId"].nunique()), "n_votes": int(sub["n_votes"].sum()),
            "mean_of_cell_mean_rating": float(sub["mean_rating_cell"].mean()),
            "sd_of_cell_mean_rating": float(sub["mean_rating_cell"].std(ddof=1)),
            "mean_of_cell_entropy": float(sub["entropy_cell"].mean()),
            "median_of_cell_entropy": float(sub["entropy_cell"].median()),
            "mean_of_cell_gini": float(sub["gini_cell"].mean()),
        })
    ov = pd.DataFrame(ov_rows)
    io.safe_csv(ov, OUT / "rq04_lensB_overall_age_buckets.csv")

    # Genre x age bucket cell-level table
    genre_age_rows = []
    for g in genre_cols:
        gmask = cells[g].to_numpy() == 1
        for b in AGE_BUCKETS:
            sub = cells.loc[gmask & (cells["age_bucket"] == b)]
            if len(sub) == 0:
                continue
            genre_age_rows.append({
                "genre": g, "age_bucket": b, "age_order": AGE_ORDER[b], "n_cells": int(len(sub)),
                "n_movies": int(sub["movieId"].nunique()), "n_votes": int(sub["n_votes"].sum()),
                "mean_rating": float(sub["mean_rating_cell"].mean()),
                "sd_rating": float(sub["mean_rating_cell"].std(ddof=1)) if len(sub) > 1 else np.nan,
                "median_rating": float(sub["mean_rating_cell"].median()),
                "mean_entropy_norm": float(sub["entropy_cell"].mean()),
                "median_entropy_norm": float(sub["entropy_cell"].median()),
                "mean_gini_simpson_unrescaled": float(sub["gini_cell"].mean()),
                "mean_std_rating": float(sub["std_cell"].mean()),
                "meets_min_cell_n30": bool(len(sub) >= MIN_CELL_N),
            })
    genre_age = pd.DataFrame(genre_age_rows)
    io.safe_csv(genre_age, OUT / "rq04_lensB_genre_age_cells.csv")

    # Pooled genre x age histogram sensitivity
    pooled_rows = []
    for g in genre_cols:
        gmask = cells[g].to_numpy() == 1
        for b in AGE_BUCKETS:
            sub = cells.loc[gmask & (cells["age_bucket"] == b)]
            if len(sub) == 0:
                continue
            counts = sub[io.BIN_COLS].sum(axis=0).to_numpy(float)
            pooled_rows.append({
                "genre": g, "age_bucket": b, "age_order": AGE_ORDER[b],
                "n_cells": int(len(sub)), "n_movies": int(sub["movieId"].nunique()),
                "n_votes_pooled": int(sub["n_votes"].sum()),
                "pooled_mean_rating": M.mean_from_hist(counts),
                "pooled_entropy_norm": M.shannon_entropy_normalized_from_hist(counts),
                "pooled_gini_simpson_unrescaled": M.gini_simpson_unrescaled_from_hist(counts),
            })
    pooled = pd.DataFrame(pooled_rows)
    io.safe_csv(pooled, OUT / "rq04_lensB_pooled_genre_age.csv")

    # Cell-level KW across age buckets
    groups_r = [cells.loc[cells["age_bucket"] == b, "mean_rating_cell"].to_numpy(float) for b in AGE_BUCKETS]
    groups_e = [cells.loc[cells["age_bucket"] == b, "entropy_cell"].to_numpy(float) for b in AGE_BUCKETS]
    kw_r = io.kruskal_full(groups_r)
    kw_e = io.kruskal_full(groups_e)
    sp_age_r = io.spearman_full(cells["age_order"].to_numpy(float), cells["mean_rating_cell"].to_numpy(float))
    sp_age_e = io.spearman_full(cells["age_order"].to_numpy(float), cells["entropy_cell"].to_numpy(float))

    # OLS models: age bucket + release decade + genre controls, HC3.
    # Reference: age bucket 0-1; release decade first observed sorted; genre most frequent.
    cells_model = cells.copy()
    design = pd.DataFrame(index=cells_model.index)
    design["const"] = 1.0
    for b in AGE_BUCKETS[1:]:
        design[f"age_{b}"] = (cells_model["age_bucket"] == b).astype(float)
    dec_sorted = [d for d in DECADES if (cells_model["release_decade"] == d).any()]
    for d in dec_sorted[1:]:
        design[f"decade_{d}"] = (cells_model["release_decade"] == d).astype(float)
    ref_genre = max(genre_cols, key=lambda g: int((cells_model[g] == 1).sum()))
    for g in genre_cols:
        if g == ref_genre:
            continue
        design[f"genre_{g}"] = cells_model[g].astype(float)
    design["log1p_cell_votes"] = np.log1p(cells_model["n_votes"].astype(float))
    r_mod, r_info, Xc = fit_ols = (None, None, None)
    import statsmodels.api as sm
    from io_utils import drop_collinear_columns, ols_coef_table
    Xc, dropped, diag = drop_collinear_columns(design)
    mod_r = sm.OLS(cells_model["mean_rating_cell"].to_numpy(float), Xc.to_numpy(float)).fit(cov_type="HC3")
    mod_e = sm.OLS(cells_model["entropy_cell"].to_numpy(float), Xc.to_numpy(float)).fit(cov_type="HC3")
    info = {"n": int(len(cells_model)), "exog_names": list(Xc.columns), "design": diag}
    coef_r = ols_coef_table(mod_r, info)
    coef_e = ols_coef_table(mod_e, info)
    for coef in (coef_r, coef_e):
        coef["p_holm_age"] = np.nan
        am = coef["term"].str.startswith("age_")
        if am.any():
            coef.loc[am, "p_holm_age"] = io.holm_bonferroni(coef.loc[am, "p"].to_numpy(float))
    io.safe_csv(coef_r, OUT / "rq04_lensB_ols_rating.csv")
    io.safe_csv(coef_e, OUT / "rq04_lensB_ols_entropy.csv")

    return {
        "rows_with_meta": rows_meta,
        "negative_age_excluded": neg_info,
        "cells_before_n30": cells_all_n, "movies_before_n30": cells_all_movies,
        "cells_after_n30": int(len(cells)), "cells_dropped_n30": int(dropped_cells),
        "movies_after_n30": int(cells["movieId"].nunique()),
        "genres_included": genre_cols, "sparse_excluded": ginfo["excluded_sparse"],
        "overall_age_buckets": ov.to_dict("records"),
        "genre_age_cells_n": int(len(genre_age)),
        "genre_age_cells_n30": int(genre_age["meets_min_cell_n30"].sum()),
        "kw_rating": kw_r, "kw_entropy": kw_e,
        "spearman_age_rating": sp_age_r, "spearman_age_entropy": sp_age_e,
        "ols_rating": {
            "n": info["n"], "r2": float(mod_r.rsquared), "adj_r2": float(mod_r.rsquared_adj),
            "dropped_columns": dropped, "condition_number": diag["condition_number_after"],
            "reference_age_bucket": "0-1", "reference_genre": ref_genre,
            "reference_decade": dec_sorted[0], "genres_included": genre_cols,
            "coefficients": coef_r.to_dict("records"),
        },
        "ols_entropy": {
            "n": info["n"], "r2": float(mod_e.rsquared), "adj_r2": float(mod_e.rsquared_adj),
            "dropped_columns": dropped, "condition_number": diag["condition_number_after"],
            "reference_age_bucket": "0-1", "reference_genre": ref_genre,
            "reference_decade": dec_sorted[0], "genres_included": genre_cols,
            "coefficients": coef_e.to_dict("records"),
        },
    }


def make_figures(cells: pd.DataFrame, genre_age: pd.DataFrame, genre_cols: list[str],
                 l_a: dict) -> None:
    apply_ieee_style()
    major = sorted(genre_cols, key=lambda g: int((cells[g] == 1).sum()), reverse=True)[:6]
    palette = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"],
               OKABE_ITO["vermillion"], OKABE_ITO["sky_blue"], OKABE_ITO["reddish_purple"]]
    # Main figure: A release-decade mean rating; B film-age entropy
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.65))
    ax1, ax2 = axes
    # Use Lens A genre-decade table for trend lines
    l_a_cells = l_a["_cells_table"]
    for ci, g in enumerate(major):
        sub = l_a_cells[(l_a_cells["genre"] == g) & (l_a_cells["meets_min_cell_n30"])].sort_values("decade_index")
        ax1.plot(sub["decade_index"], sub["mean_rating"], marker="o", ms=3.0, lw=1.0,
                 color=palette[ci % len(palette)], label=g)
    ax1.set_xticks(range(len(DECADES)))
    ax1.set_xticklabels(DECADES, rotation=35, ha="right", fontsize=6.5)
    ax1.set_ylabel("Mean MovieLens rating (0.5-5.0)")
    ax1.set_xlabel("Release-era decade (cells n>=30)")
    ax1.set_title("(A) Mean rating across release decades", loc="left", fontweight="bold")
    ax1.legend(loc="best", fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=0.7)

    for ci, g in enumerate(major):
        sub = genre_age[(genre_age["genre"] == g) & (genre_age["n_cells"] >= 10)].sort_values("age_order")
        ax2.plot(sub["age_order"], sub["mean_entropy_norm"], marker="s", ms=2.8, lw=1.0,
                 color=palette[ci % len(palette)], label=g)
    ax2.set_xticks(range(len(AGE_BUCKETS)))
    ax2.set_xticklabels(AGE_BUCKETS, rotation=0, fontsize=6.5)
    ax2.set_xlabel("Film age at rating time (years, bucket)")
    ax2.set_ylabel("Mean normalized Shannon entropy (K=10)")
    ax2.set_title("(B) Rating-histogram entropy across film age", loc="left", fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.22, wspace=0.28)
    save_ieee_fig(fig, FIG / "fig_rq04_temporal_age")
    plt.close(fig)

    # Supplementary: release-decade entropy
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for ci, g in enumerate(major):
        sub = l_a_cells[(l_a_cells["genre"] == g) & (l_a_cells["meets_min_cell_n30"])].sort_values("decade_index")
        ax.plot(sub["decade_index"], sub["mean_entropy_norm"], marker="o", ms=2.7, lw=1.0,
                color=palette[ci % len(palette)], label=g)
    ax.set_xticks(range(len(DECADES)))
    ax.set_xticklabels(DECADES, rotation=35, ha="right", fontsize=6.5)
    ax.set_xlabel("Release-era decade (cells n>=30)")
    ax.set_ylabel("Mean normalized Shannon entropy")
    ax.set_title("RQ04 supplement: decade entropy", loc="left", fontweight="bold")
    ax.legend(loc="best", fontsize=6.5, ncol=2, handlelength=0.9, columnspacing=0.6)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.27)
    save_ieee_fig(fig, FIG / "fig_rq04_supp_entropy_by_decade")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ml = io.load_clean_table("ml_film_metrics")
    imdb = io.load_clean_table("imdb_movies")
    year_hists = io.load_clean_table("ml_movie_year_hists")
    joined = io.load_clean_table("ml_movies_joined")

    l_a = lens_a(ml, imdb)
    l_b = lens_b(year_hists, joined)

    # Save cells table for figure function
    l_a["_cells_table"] = pd.read_csv(OUT / "rq04_lensA_genre_decade_cells.csv")
    genre_age = pd.read_csv(OUT / "rq04_lensB_genre_age_cells.csv")
    cells_b = pd.read_csv(OUT / "rq04_lensB_cells_n30.csv")
    make_figures(cells_b, genre_age, l_b["genres_included"], l_a)
    l_a.pop("_cells_table", None)

    # Sensitivity: cell-level vs pooled genre-age metrics correlation
    pooled = pd.read_csv(OUT / "rq04_lensB_pooled_genre_age.csv")
    merged = genre_age[["genre", "age_bucket", "mean_rating", "mean_entropy_norm"]].merge(
        pooled[["genre", "age_bucket", "pooled_mean_rating", "pooled_entropy_norm"]],
        on=["genre", "age_bucket"], how="inner")
    sp_cell_pool_r = io.spearman_full(merged["mean_rating"], merged["pooled_mean_rating"])
    sp_cell_pool_e = io.spearman_full(merged["mean_entropy_norm"], merged["pooled_entropy_norm"])

    # Test summaries for headline findings
    tests = pd.DataFrame(l_a["genre_tests"])
    sig_rating_pos = tests.loc[(tests["spearman_rating_p_holm"] < 0.05) & (tests["spearman_rating_rho"] > 0), "genre"].tolist()
    sig_rating_neg = tests.loc[(tests["spearman_rating_p_holm"] < 0.05) & (tests["spearman_rating_rho"] < 0), "genre"].tolist()
    sig_ent_pos = tests.loc[(tests["spearman_entropy_p_holm"] < 0.05) & (tests["spearman_entropy_rho"] > 0), "genre"].tolist()
    sig_ent_neg = tests.loc[(tests["spearman_entropy_p_holm"] < 0.05) & (tests["spearman_entropy_rho"] < 0), "genre"].tolist()

    summary = {
        "rq": "RQ04", "script": Path(__file__).name, "runtime_seconds": None,
        "design_note": "Two lenses kept separate: Lens A release-era cohorts (film-level); Lens B film age at rating time (movieId x age-bucket cells, >=30 votes per cell).",
        "min_cell_n": MIN_CELL_N, "min_votes_per_cell_lensB": MIN_VOTES,
        "lensA": l_a, "lensB": l_b,
        "sensitivity": {
            "cell_vs_pooled_rating_spearman": sp_cell_pool_r,
            "cell_vs_pooled_entropy_spearman": sp_cell_pool_e,
            "film_age_negative_note": l_b["negative_age_excluded"],
        },
        "headline": {
            "lensA_sig_rating_positive_genres": sig_rating_pos,
            "lensA_sig_rating_negative_genres": sig_rating_neg,
            "lensA_sig_entropy_positive_genres": sig_ent_pos,
            "lensA_sig_entropy_negative_genres": sig_ent_neg,
        },
        "figures": ["fig_rq04_temporal_age.pdf", "fig_rq04_temporal_age.png",
                    "fig_rq04_supp_entropy_by_decade.pdf", "fig_rq04_supp_entropy_by_decade.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq04_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq04_summary.json", summary)

    print(f"RQ04 complete in {summary['runtime_seconds']}s")
    print(f"Lens A primary n={l_a['primary_n']:,}; genres={len(l_a['genres_included'])}; sparse excluded={l_a['sparse_excluded']}")
    print(f"Lens A cells={l_a['genre_decade_cells_n']} total, n30={l_a['genre_decade_cells_n30']}, excluded sparse cells={l_a['genre_decade_cells_excluded_n30']}; genres <4 cells={l_a['genres_with_lt4_cells_n30']}")
    print("Lens A sig rating positive:", sig_rating_pos, "negative:", sig_rating_neg)
    print("Lens A sig entropy positive:", sig_ent_pos, "negative:", sig_ent_neg)
    print(f"IMDb decade crosscheck n={l_a['imdb_crosscheck_n']:,}; decade mean corr with ML rho={l_a['imdb_decade_mean_corr_with_ml']['rho']:.3f}")
    print(f"Lens B negative age excluded rows={l_b['negative_age_excluded']['negative_film_age_rows']}, movies={l_b['negative_age_excluded']['negative_film_age_movies']}, votes={l_b['negative_age_excluded']['negative_film_age_votes']:,}")
    print(f"Lens B cells all={l_b['cells_before_n30']:,} -> n30={l_b['cells_after_n30']:,} (dropped {l_b['cells_dropped_n30']:,}); movies n30={l_b['movies_after_n30']:,}; genres={len(l_b['genres_included'])} sparse excluded={l_b['sparse_excluded']}")
    print(f"Lens B KW rating: H={l_b['kw_rating']['H']:.2f}, p={io.fmt_p(l_b['kw_rating']['p'])}, eps2={l_b['kw_rating']['epsilon_squared']:.4f}; KW entropy: H={l_b['kw_entropy']['H']:.2f}, p={io.fmt_p(l_b['kw_entropy']['p'])}, eps2={l_b['kw_entropy']['epsilon_squared']:.4f}")
    print(f"Lens B OLS rating n={l_b['ols_rating']['n']:,}, R2={l_b['ols_rating']['r2']:.4f}, adjR2={l_b['ols_rating']['adj_r2']:.4f}; entropy R2={l_b['ols_entropy']['r2']:.4f}, adjR2={l_b['ols_entropy']['adj_r2']:.4f}")
    print("Cell vs pooled rating rho:", sp_cell_pool_r["rho"], "entropy rho:", sp_cell_pool_e["rho"])


if __name__ == "__main__":
    main()
