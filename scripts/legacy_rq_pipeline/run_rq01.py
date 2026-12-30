"""RQ01: Platform Choice & Genre Preferences (Phase 3 analysis)."""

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

RQ = "RQ01_platform_comparison"
DIRS = io.ensure_rq_dirs(RQ)
OUT, FIG = DIRS["outputs"], DIRS["figures"]

PLATFORMS = [
    ("imdb", "IMDb", "imdb_averageRating", "imdb_norm01"),
    ("lb", "Letterboxd", "lb_rating", "lb_norm01"),
    ("rt_aud", "RT audience", "rt_audience_rating", None),
    ("rt_tom", "RT Tomatometer (ref.)", "rt_tomatometer_rating", None),
]
SHARED_15 = ["Action", "Adventure", "Animation", "Comedy", "Documentary", "Drama",
             "Family", "Fantasy", "Horror", "Music", "Mystery", "Romance", "Sci-Fi",
             "Thriller", "Western"]
RAW_SCALES = ("Raw scales differ: IMDb 1-10 mean; Letterboxd 0.5-5.0 mean; "
              "RT audience_rating 0-100 positive-share %; RT tomatometer_rating 0-100 % fresh.")


def overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, label, raw, norm in PLATFORMS:
        x = df[raw].astype(float)
        rows.append({
            "platform": label, "key": key, "raw_column": raw, "n": int(x.notna().sum()),
            "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "median": float(x.median()), "q1": float(x.quantile(0.25)),
            "q3": float(x.quantile(0.75)), "iqr": float(x.quantile(0.75) - x.quantile(0.25)),
            "min": float(x.min()), "max": float(x.max()),
            "norm01_mean": float(df[norm].mean()) if norm else np.nan,
            "raw_scale": {"imdb": "1-10", "lb": "0.5-5.0", "rt_aud": "0-100 % positive",
                          "rt_tom": "0-100 % fresh"}[key],
        })
    return pd.DataFrame(rows)


def view_a(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    indicators, ginfo = io.parse_genres(df["genres_shared_all"], sep="|", min_count=1, return_info=True)
    assert set(SHARED_15).issubset(set(indicators.columns)), set(SHARED_15) - set(indicators.columns)
    # Zero film-level means / SDs for z-standardisation.
    overall = {}
    for key, label, raw, norm in PLATFORMS:
        x = df[raw].astype(float)
        overall[key] = (float(x.mean()), float(x.std(ddof=1)))
    rows = []
    for g in SHARED_15:
        mask = indicators[g].astype(bool).to_numpy()
        n = int(mask.sum())
        row = {"genre": g, "n_films": n, "share_of_sample": n / len(df)}
        for key, label, raw, norm in PLATFORMS:
            x = df.loc[mask, raw].astype(float)
            mu, sd = overall[key]
            z = (x - mu) / sd
            row[f"{key}_mean"] = float(x.mean())
            row[f"{key}_sd"] = float(x.std(ddof=1))
            row[f"{key}_median"] = float(x.median())
            row[f"{key}_q1"] = float(x.quantile(0.25))
            row[f"{key}_q3"] = float(x.quantile(0.75))
            row[f"{key}_iqr"] = float(x.quantile(0.75) - x.quantile(0.25))
            row[f"{key}_z_mean"] = float(z.mean())
            row[f"{key}_norm01_mean"] = float(df.loc[mask, norm].mean()) if norm else np.nan
            row[f"{key}_z_delta_vs_overall"] = float(z.mean())  # overall z is 0 by construction
        rows.append(row)
    va = pd.DataFrame(rows)
    for key, label, raw, norm in PLATFORMS:
        va[f"{key}_rank"] = va[f"{key}_z_mean"].rank(ascending=False, method="min").astype(int)
    va = va[["genre", "n_films", "share_of_sample"] + [c for c in va.columns if c not in ("genre", "n_films", "share_of_sample")]]
    return va, ginfo


def native_tag_diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, label, raw, norm in PLATFORMS[:3]:
        col = {"imdb": "imdb_genres_unified", "lb": "lb_genres_unified", "rt_aud": "rt_genres_unified"}[key]
        ind, info = io.parse_genres(df[col], sep="|", min_count=1, return_info=True)
        for g in ind.columns:
            mask = ind[g].astype(bool).to_numpy()
            x = df.loc[mask, raw].astype(float)
            rows.append({
                "platform": label, "platform_key": key, "native_unified_genre": g,
                "n_films": int(mask.sum()), "mean": float(x.mean()),
                "sd": float(x.std(ddof=1)), "median": float(x.median()),
                "sparse_lt_30": bool(mask.sum() < 30),
            })
    return pd.DataFrame(rows)


def view_b(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ind, info = io.parse_genres(df["imdb_genres_unified"], sep="|", min_count=30, return_info=True)
    overall = {}
    for key, label, raw, norm in PLATFORMS:
        x = df[raw].astype(float)
        overall[key] = (float(x.mean()), float(x.std(ddof=1)))
    rows = []
    for g in ind.columns:
        mask = ind[g].astype(bool).to_numpy()
        row = {"imdb_unified_genre": g, "n_films": int(mask.sum())}
        for key, label, raw, norm in PLATFORMS:
            x = df.loc[mask, raw].astype(float)
            mu, sd = overall[key]
            row[f"{key}_mean"] = float(x.mean())
            row[f"{key}_sd"] = float(x.std(ddof=1))
            row[f"{key}_median"] = float(x.median())
            row[f"{key}_z_mean"] = float(((x - mu) / sd).mean())
        rows.append(row)
    vb = pd.DataFrame(rows)
    for key, label, raw, norm in PLATFORMS:
        vb[f"{key}_rank"] = vb[f"{key}_z_mean"].rank(ascending=False, method="min").astype(int)
    return vb, info


def film_correlations(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [("imdb", "lb"), ("imdb", "rt_aud"), ("lb", "rt_aud"),
             ("imdb", "rt_tom"), ("lb", "rt_tom"), ("rt_aud", "rt_tom")]
    lookup = {k: (label, raw) for k, label, raw, _ in PLATFORMS}
    rows = []
    for a, b in pairs:
        la, ra = lookup[a]
        lb, rb = lookup[b]
        sub = df[[ra, rb]].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(sub)
        x = sub[ra].to_numpy(float); y = sub[rb].to_numpy(float)
        pr = io.stats.pearsonr(x, y)
        r = float(pr.statistic); p = float(pr.pvalue)
        lo, hi = io.fisher_z_ci(r, n)
        sp = io.spearman_full(x, y)
        kt = io.kendall_full(x, y)
        rows.append({
            "platform_a": la, "platform_b": lb, "n": n,
            "pearson_r": r, "pearson_ci_low": lo, "pearson_ci_high": hi, "pearson_p": p,
            "spearman_rho": sp["rho"], "spearman_ci_low": sp["ci_low"],
            "spearman_ci_high": sp["ci_high"], "spearman_p": sp["p"],
            "kendall_tau": kt["tau"], "kendall_p": kt["p"],
        })
    return pd.DataFrame(rows)


def genre_rank_correlations(table: pd.DataFrame, table_key: str) -> pd.DataFrame:
    keys = [k for k, _, _, _ in PLATFORMS]
    pairs = [("imdb", "lb"), ("imdb", "rt_aud"), ("lb", "rt_aud"),
             ("imdb", "rt_tom"), ("lb", "rt_tom"), ("rt_aud", "rt_tom")]
    labels = {k: l for k, l, _, _ in PLATFORMS}
    rows = []
    for a, b in pairs:
        x = table[f"{a}_mean"].to_numpy(float)
        y = table[f"{b}_mean"].to_numpy(float)
        sp = io.spearman_full(x, y)
        kt = io.kendall_full(x, y)
        rows.append({
            "view": table_key, "table": "genre_mean_raw_scores", "platform_a": labels[a],
            "platform_b": labels[b], "n_genres": len(table),
            "spearman_rho": sp["rho"], "spearman_ci_low": sp["ci_low"],
            "spearman_ci_high": sp["ci_high"], "spearman_p": sp["p"],
            "kendall_tau": kt["tau"], "kendall_p": kt["p"],
        })
    return pd.DataFrame(rows)


def sample_metrics(mask: pd.Series, label: str, counters: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = counters["m"].loc[mask].copy()
    counters["n"][label] = int(len(df))
    va, _ = view_a(df)
    va.insert(0, "sample", label)
    va.insert(1, "sample_n", len(df))
    fc = film_correlations(df)
    fc.insert(0, "sample", label)
    fc.insert(1, "sample_n", len(df))
    gc = genre_rank_correlations(va, "ViewA_shared15")
    gc.insert(0, "sample", label)
    gc.insert(1, "sample_n", len(df))
    return va, fc, gc


def shorten_title(s: str, maxlen: int = 30) -> str:
    s = str(s)
    return s if len(s) <= maxlen else s[:maxlen - 1] + "…"


def make_figure(va: pd.DataFrame, fc_primary: pd.DataFrame, gc_primary: pd.DataFrame,
                sens_fc: pd.DataFrame, sens_gc: pd.DataFrame, sample_sizes: dict) -> None:
    apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    # Panel A: dumbbell / dot comparison of within-platform z-scores, 15 shared genres.
    order = va.sort_values(["imdb_z_mean", "lb_z_mean"], ascending=True).reset_index(drop=True)
    y = np.arange(len(order))
    zcols = [("imdb", "IMDb", OKABE_ITO["blue"], "o"),
             ("lb", "Letterboxd", OKABE_ITO["orange"], "s"),
             ("rt_aud", "RT audience", OKABE_ITO["bluish_green"], "D"),
             ("rt_tom", "RT Tomatometer (ref.)", OKABE_ITO["reddish_purple"], "^")]
    for i, row in order.iterrows():
        vals = [row[f"{k}_z_mean"] for k, *_ in zcols]
        ax.plot([min(vals), max(vals)], [i, i], color="#BBBBBB", lw=1.0, zorder=1)
    for k, label, color, marker in zcols:
        ax.scatter(order[f"{k}_z_mean"], y, s=20, color=color, marker=marker,
                   label=label, zorder=3, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#444444", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(order["genre"])
    ax.set_xlabel("Within-platform genre mean z-score (film-level standardization)")
    ax.set_title("(A) 15 shared genres: platform z-profiles", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.6, handletextpad=0.3, borderaxespad=0.3)
    ax.text(0.01, -0.27, "z = (raw - platform film mean)/platform film SD; " + RAW_SCALES,
            transform=ax.transAxes, fontsize=6.5, va="top", ha="left", wrap=True)
    ax.set_xlim(-1.05, 1.35)

    # Panel B: film-level Pearson correlations for primary + sensitivities, with genre-rank annotations.
    ax2 = fig.add_subplot(gs[0, 1])
    pair_order = [("imdb", "lb"), ("imdb", "rt_aud"), ("lb", "rt_aud")]
    pair_labels = ["IMDb-\nLetterboxd", "IMDb-\nRT aud.", "Letterboxd-\nRT aud."]
    samples = [("primary", "Primary (n=9,901)", OKABE_ITO["blue"]),
               ("sens_floor50_votes100", "Floor50+votes100 (n=4,269)", OKABE_ITO["orange"]),
               ("sens_floor100_votes500", "Floor100+votes500 (n=2,696)", OKABE_ITO["bluish_green"])]
    lookup_names = {"imdb": "IMDb", "lb": "Letterboxd", "rt_aud": "RT audience"}
    width = 0.26
    xpos = np.arange(len(pair_order))
    for j, (sname, slabel, color) in enumerate(samples):
        vals = []; lows = []; highs = []
        for a, b in pair_order:
            sub = sens_fc[(sens_fc["sample"] == sname) &
                          (sens_fc["platform_a"] == lookup_names[a]) &
                          (sens_fc["platform_b"] == lookup_names[b])]
            if len(sub) == 0:
                vals.append(np.nan); lows.append(np.nan); highs.append(np.nan)
            else:
                r = sub.iloc[0]
                vals.append(r["pearson_r"])
                lows.append(r["pearson_r"] - r["pearson_ci_low"])
                highs.append(r["pearson_ci_high"] - r["pearson_r"])
        ax2.bar(xpos + (j - 1) * width, vals, width=width, color=color, label=slabel,
                edgecolor="white", linewidth=0.4)
        ax2.errorbar(xpos + (j - 1) * width, vals,
                     yerr=[np.nan_to_num(lows, nan=0), np.nan_to_num(highs, nan=0)],
                     fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.8)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(pair_labels, fontsize=7)
    ax2.set_ylim(0, 1.04)
    ax2.set_ylabel("Film-level Pearson r (95% Fisher-z CI)")
    ax2.set_title("(B) Film correlations & sensitivity", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6.5, handlelength=1.0, borderaxespad=0.2)
    # annotate genre-rank Spearman for primary
    for i, (a, b) in enumerate(pair_order):
        row = gc_primary[(gc_primary["platform_a"] == lookup_names[a]) &
                         (gc_primary["platform_b"] == lookup_names[b])].iloc[0]
        ax2.text(xpos[i], 0.02, f"rank $\\rho$={row['spearman_rho']:.2f}\n(n={int(row['n_genres'])})",
                 ha="center", va="bottom", fontsize=6.5, color="#222222")
    fig.subplots_adjust(left=0.17, right=0.985, top=0.90, bottom=0.22)
    save_ieee_fig(fig, FIG / "fig_rq01_platforms")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    m = io.load_clean_table("rq01_three_platform_matched")
    prim_mask = m["in_primary_sample"] & m["has_all_three_ratings"]
    sens_a_mask = prim_mask & m["rt_floor_50"] & m["imdb_votes_100"]
    sens_b_mask = prim_mask & m["rt_floor_100"] & m["imdb_votes_500"]
    prim = m.loc[prim_mask].copy()
    assert len(prim) == 9901, len(prim)
    assert len(m.loc[sens_a_mask]) == 4269 and len(m.loc[sens_b_mask]) == 2696

    ov = overall_summary(prim)
    io.safe_csv(ov, OUT / "rq01_overall_platform_summary.csv")

    va, ginfo_a = view_a(prim)
    io.safe_csv(va, OUT / "rq01_viewA_shared_genres.csv")
    native = native_tag_diagnostic(prim)
    io.safe_csv(native, OUT / "rq01_viewA_native_tags_diagnostic.csv")
    vb, ginfo_b = view_b(prim)
    io.safe_csv(vb, OUT / "rq01_viewB_imdb_labels.csv")

    fc = film_correlations(prim)
    io.safe_csv(fc, OUT / "rq01_film_correlations_primary.csv")
    gc_a = genre_rank_correlations(va, "ViewA_shared15")
    gc_b = genre_rank_correlations(vb, "ViewB_imdb_labels")
    gc = pd.concat([gc_a, gc_b], ignore_index=True)
    io.safe_csv(gc, OUT / "rq01_genre_rank_correlations.csv")

    # Sensitivity samples
    counters = {"m": m, "n": {}}
    va_a, fc_a, gc_a_s = sample_metrics(sens_a_mask, "sens_floor50_votes100", counters)
    va_b, fc_b, gc_b_s = sample_metrics(sens_b_mask, "sens_floor100_votes500", counters)
    va_p = va.copy(); va_p.insert(0, "sample", "primary"); va_p.insert(1, "sample_n", len(prim))
    fc_p = fc.copy(); fc_p.insert(0, "sample", "primary"); fc_p.insert(1, "sample_n", len(prim))
    gc_p = gc_a.copy(); gc_p.insert(0, "sample", "primary"); gc_p.insert(1, "sample_n", len(prim))
    sens_va = pd.concat([va_p, va_a, va_b], ignore_index=True)
    sens_fc = pd.concat([fc_p, fc_a, fc_b], ignore_index=True)
    sens_gc = pd.concat([gc_p, gc_a_s, gc_b_s], ignore_index=True)
    io.safe_csv(sens_va, OUT / "rq01_sensitivity_genre_z.csv")
    io.safe_csv(sens_fc, OUT / "rq01_sensitivity_film_correlations.csv")
    io.safe_csv(sens_gc, OUT / "rq01_sensitivity_genre_rank_correlations.csv")

    # Stability of genre profiles vs primary per platform
    stab_rows = []
    for sname, table in [("primary", va), ("sens_floor50_votes100", va_a), ("sens_floor100_votes500", va_b)]:
        for key, label, _, _ in PLATFORMS:
            if sname == "primary":
                rho, p = 1.0, 0.0
            else:
                sp = io.spearman_full(va[f"{key}_mean"], table[f"{key}_mean"])
                rho, p = sp["rho"], sp["p"]
            top3 = table.sort_values(f"{key}_mean", ascending=False)["genre"].head(3).tolist()
            stab_rows.append({"sample": sname, "platform": label, "spearman_vs_primary_genre_means": rho,
                              "p_vs_primary": p, "top3_genres_by_raw_mean": "; ".join(top3)})
    io.safe_csv(pd.DataFrame(stab_rows), OUT / "rq01_genre_profile_stability.csv")

    make_figure(va, fc, gc_a, sens_fc, sens_gc, {"primary": len(prim), "a": int(sens_a_mask.sum()), "b": int(sens_b_mask.sum())})

    # Summary JSON
    inc = m.loc[m["in_primary_sample"] & ~m["has_all_three_ratings"]]
    summary = {
        "rq": "RQ01", "script": Path(__file__).name,
        "runtime_seconds": None,
        "samples": {
            "master_exact_all_years": int(len(m)),
            "primary_exact": int(m["in_primary_sample"].sum()),
            "primary_complete_three_ratings": int(len(prim)),
            "sensitivity_floor50_votes100": int(sens_a_mask.sum()),
            "sensitivity_floor100_votes500": int(sens_b_mask.sum()),
            "incomplete_primary_rows": int(len(inc)),
            "incomplete_example": inc[["title_year_key", "release_year", "imdb_primaryTitle",
                                        "imdb_averageRating", "imdb_numVotes", "rt_audience_rating",
                                        "lb_rating"]].to_dict("records") if len(inc) else [],
        },
        "raw_scales_note": RAW_SCALES,
        "letterboxd_vote_count_note": "Rated Letterboxd drop-in (gsimonx37) has no vote/rating-count column; no LB vote floor applied.",
        "overall_platform_stats": ov.to_dict("records"),
        "viewA_shared15_note": "15 shared-genre indicators from genres_shared_all (pipe-delimited); films can belong to multiple genres.",
        "viewA_shared15_genres": va[["genre", "n_films", "imdb_mean", "imdb_z_mean", "lb_mean", "lb_z_mean",
                                      "rt_aud_mean", "rt_aud_z_mean", "rt_tom_mean", "rt_tom_z_mean"]].to_dict("records"),
        "viewA_sparse_excluded": ginfo_a.get("excluded_sparse", {}),
        "viewB_note": "Fixed IMDb unified-label benchmark (min 30 films); same 9,901 matched films in every platform column.",
        "viewB_imdb_labels_n": int(len(vb)),
        "viewB_sparse_excluded": ginfo_b.get("excluded_sparse", {}),
        "film_correlations_primary": fc.to_dict("records"),
        "genre_rank_correlations": gc.to_dict("records"),
        "sensitivity_film_correlations": sens_fc.to_dict("records"),
        "sensitivity_genre_rank_correlations": sens_gc.to_dict("records"),
        "genre_profile_stability": stab_rows,
        "native_tag_diagnostic_n_genre_platform_rows": int(len(native)),
        "figures": ["fig_rq01_platforms.pdf", "fig_rq01_platforms.png"],
        "outputs": sorted([p.name for p in OUT.glob("rq01_*")]),
    }
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    io.save_json(OUT / "rq01_summary.json", summary)

    print(f"RQ01 complete in {summary['runtime_seconds']}s")
    print(f"Primary complete n={len(prim)}; sensitivity n={int(sens_a_mask.sum())} / {int(sens_b_mask.sum())}")
    print("\nFilm-level correlations (primary):")
    print(fc[["platform_a", "platform_b", "n", "pearson_r", "pearson_ci_low", "pearson_ci_high", "pearson_p",
             "spearman_rho", "spearman_ci_low", "spearman_ci_high", "spearman_p", "kendall_tau"]].to_string(index=False))
    print("\nGenre-rank correlations (View A shared 15):")
    print(gc_a[["platform_a", "platform_b", "n_genres", "spearman_rho", "spearman_p", "kendall_tau", "kendall_p"]].to_string(index=False))
    print("\nGenre-rank correlations (View B IMDb labels):")
    print(gc_b[["platform_a", "platform_b", "n_genres", "spearman_rho", "spearman_p", "kendall_tau", "kendall_p"]].to_string(index=False))
    print("\nGenres by IMDb mean (View A):")
    print(va.sort_values("imdb_z_mean", ascending=False)[["genre", "n_films", "imdb_z_mean", "lb_z_mean", "rt_aud_z_mean", "imdb_rank", "lb_rank", "rt_aud_rank"]].to_string(index=False))


if __name__ == "__main__":
    main()
