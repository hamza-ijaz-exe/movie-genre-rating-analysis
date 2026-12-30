"""Build consolidated Phase 3 paper assets: figures, LaTeX tables, key numbers, writing pack."""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_src"))
import io_utils as io  # noqa: E402

ASSETS = ROOT / "05_paper_assets"
TABLES = ASSETS / "tables"
FIGS = ASSETS / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

CANON = {
    1: "RQ01_platform_comparison",
    2: "RQ02_extreme_ratings",
    3: "RQ03_actor_prominence",
    4: "RQ04_film_age",
    5: "RQ05_genre_hybridization",
    6: "RQ06_12mo_stabilization",
    7: "RQ07_high_vs_low_share",
    8: "RQ08_rating_entropy",
    9: "RQ09_runtime_skewness",
    10: "RQ10_vote_volume_vs_rating",
}

esc = io.escape_tex
fmtp = io.fmt_p


def rq_dir(n: int) -> Path:
    return ROOT / "03_rqs" / CANON[n]


def load_summary(n: int) -> dict:
    p = next((rq_dir(n) / "outputs").glob(f"rq{n:02d}_summary.json"))
    return json.loads(p.read_text(encoding="utf-8"))


def N(v, nd: int = 3, plus: bool = False) -> str:
    if v is None:
        return "--"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if not math.isfinite(x):
        return "--"
    if plus:
        return f"{x:+.{nd}f}"
    return f"{x:.{nd}f}"


def INT(v) -> str:
    if v is None:
        return "--"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if not math.isfinite(x):
        return "--"
    return f"{int(round(x)):,}"


def PCT(v, nd: int = 1, tex: bool = True) -> str:
    if v is None:
        return "--"
    x = float(v)
    if not math.isfinite(x):
        return "--"
    sign = "\\%" if tex else "%"
    return f"{100.0 * x:.{nd}f}{sign}"


def TROW(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def write_tex(name: str, lines: list[str]) -> None:
    text = "\n".join(lines).rstrip() + "\n"
    (TABLES / name).write_text(text, encoding="utf-8")


def copy_support(src: Path, dst_name: str) -> None:
    dst = TABLES / dst_name
    if src.exists():
        shutil.copyfile(src, dst)
    else:
        print(f"WARNING: missing supporting CSV {src}")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_table1() -> None:
    src = TABLES / "table1_dataset_summary.csv"
    df = pd.read_csv(src, dtype=str).fillna("")
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[p]",
        r"\centering",
        r"\caption{Verified dataset summary, raw retention, coverage, and role in Phase 3. Values are reproduced from the verified preparation manifest.}",
        r"\label{tab:dataset-summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{0.105\textwidth}>{\raggedright\arraybackslash}p{0.125\textwidth}>{\raggedright\arraybackslash}p{0.055\textwidth}>{\raggedright\arraybackslash}p{0.065\textwidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{0.165\textwidth}>{\raggedright\arraybackslash}p{0.175\textwidth}@{}}",
        r"\toprule",
        TROW(["Source", "File(s)", "Raw size (B)", "Raw rows", "Filtered / eligible rows", "Coverage / cutoff", "Status / key note"]),
        r"\midrule",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in df.columns:
            v = str(row[col])
            if col == "File(s)":
                v = v.replace("\\", "/")
            if col == "Raw Size (Bytes)":
                v = INT(v)
            elif col == "Raw Data Rows (excl. header)":
                v = INT(v)
            vals.append(esc(v))
        lines.append(TROW(vals))
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"Notes: SHA-256 hashes and exact row counts are recorded in the preparation manifest. Metadata-only Letterboxd remains \texttt{has\_ratings=false} and is not used for ratings. Letterboxd rated drop-in has no vote-count column. RT audience rating is a percentage positive-share, not a mean rating.",
        r"\end{minipage}",
        r"\end{table*}",
    ]
    write_tex("table1_dataset_summary.tex", lines)


def build_table2() -> None:
    rows = [
        ("RQ01", "Across-platform agreement and genre rankings",
         "Three-platform exact matches: n=9,901 complete of 9,902 primary; n=4,269 floor50/votes100; n=2,696 floor100/votes500",
         "Raw-scale means, Pearson/Spearman, Fisher-z CIs; genre mean-rank Spearman; overlap caveats",
         "Two genre views (15 shared; 22 IMDb labels); sensitivity floors; RT audience vs Tomatometer"),
        ("RQ02", "Extreme-rating share and left trimming",
         "Primary n=11,621 films; 22 genres; 29,580 genre-film memberships; n>=500 sensitivity n=6,113",
         "Low 0.5-1.0 vs high 4.5-5.0 stars; film-level paired shifts; vote-pooled histograms; Kruskal-Wallis; Holm",
         "Trimmed skew guard skipped=0; all-ML n>=100 identical because IMDb labels needed"),
        ("RQ03", "Cast prominence versus ratings",
         "Primary n=137,905 films; 23 genres; runtime OLS n=136,216; top-5 sensitivity n=136,608",
         "Prior-release actor votes (lag-safe retrospective proxy); Spearman; HC3 interaction OLS with decade controls; Holm slopes",
         "Top-3 votes>=1000 changes top-3; top-5 bills change one sign; MovieLens cross-check sign reversal"),
        ("RQ04", "Release era and film age",
         "Lens A n=11,621 films; 132 genre x decade cells n>=30; Lens B 37,693 age cells from 127,991; 22 genres",
         "Lens A decade cohorts and exact small-n Spearman; Lens B film age 0-1 to 30+; HC3 OLS with genre and decade controls",
         "185 negative-age rows (153 films; 1,151 votes) excluded; cell-vs-pooled rho .822 rating, .799 entropy"),
        ("RQ05", "Genre breadth / hybridization",
         "Primary n=11,621; k=1/2/3 counts 1,091/3,096/7,434; n>=500 sensitivity n=6,113",
         "IMDb genre_count capped at 3; entropy, Gini-Simpson, total extreme share; Mann-Whitney, Kruskal-Wallis; controlled HC3 OLS",
         "MovieLens uncapped k sensitivity; raw multi-entropy advantage reverses sign after controls"),
        ("RQ06", "12-month stabilization and drift",
         "Cohort 7,942; 21 genres (News 8 excluded); 1 blank genre; Delta valid n=4,030 (month-1 cumulative >=5)",
         "Zero-reindexed cumulative months 1-24; Delta M1 to M12; T_stab at +/-0.10 and +/-0.05; JS divergence; Wilcoxon; KW",
         "M1>=20 (n=2,097), M1>=30 (n=1,597), cum12>=100 (n=3,552); 3,912 excluded from Delta due cum1<5"),
        ("RQ07", "Extreme low vs high tails",
         "Primary IMDb n=49,744; low<=4.0 count 2,563 (5.15%); high>=8.0 count 1,868 (3.76%); 23 genres",
         "Per-genre shares with Wilson CIs; KW; HC3 L-BFGS logit with decade and log votes; Holm ORs",
         "News dropped from low logit (zero low events); thresholds 100/500/1,000/5,000; ML cross-check n=11,621"),
        ("RQ08", "Rating entropy by genre",
         "Primary n=11,621; 22 genres; 29,580 genre-film memberships; n>=500 sensitivity n=6,113",
         "Normalized Shannon entropy over 10 half-star bins; KW; nested HC3 OLS A/B/B2/B3/C; pairwise Holm; 4-df spline robustness",
         "Genres overlap; incremental delta-R2 beyond B2; sensitivity scopes saved"),
        ("RQ09", "Runtime and skewness",
         "Primary n=11,609 valid-runtime films; 22 genres; broad IMDb n=49,730; n>=500 sensitivity n=6,107",
         "Runtime bins; quadratic OLS with decade and log votes; HC3; vertex clipped 40-240; 1,000-rep bootstrap; 4-df spline",
         "Non-concave and boundary curves flagged; broad IMDb raw 1-10 rating cross-check"),
        ("RQ10", "Vote volume versus ratings",
         "Primary IMDb n=148,173; 23 genres; top 10% by votes within genre; top-100 overlap; sensitivity n>=50/100/500/1,000",
         "Top-10% vs remaining 90%; Mann-Whitney/Cliff; bootstrap mean gaps; Spearman with Fisher-z CIs; HC3 decade OLS; Holm",
         "Multi-genre membership; 459 of 1,669 unique top-100 titles appear in multiple genre lists; ML cross-check n=11,621"),
    ]
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Phase 3 research questions, analysis scopes, primary methods, and paired sensitivity checks. Genre indicators are non-mutually-exclusive throughout.}",
        r"\label{tab:phase3-methods}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}p{0.18\textwidth}>{\raggedright\arraybackslash}p{0.24\textwidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{0.20\textwidth}@{}}",
        r"\toprule",
        TROW(["RQ", "Focus", "Primary scope and n", "Methods", "Sensitivity / caveats"]),
        r"\midrule",
    ]
    for row in rows:
        lines.append(TROW([esc(c) for c in row]))
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    write_tex("table2_rq_methods.tex", lines)
    pd.DataFrame(rows, columns=["RQ", "Focus", "Primary scope", "Methods", "Sensitivity"]).to_csv(
        TABLES / "table2_rq_methods.csv", index=False, encoding="utf-8", lineterminator="\n"
    )


def build_table3() -> None:
    j1 = load_summary(1)
    j2 = load_summary(2)
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Section 4a summary: platform dispersion and agreement (RQ01) and extreme-rating shares (RQ02). Raw scales are preserved and never rescaled.}",
        r"\label{tab:platforms-extremes}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{0.20\textwidth}>{\raggedright\arraybackslash}Xrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel A. RQ01 platform dispersion, n=9,901 with three raw ratings}}\\",
        r"\midrule",
        TROW(["Platform", "Raw scale", "Mean", "SD", "Median", "IQR", ""]),
        r"\midrule",
    ]
    for r in j1["overall_platform_stats"]:
        scale = str(r.get("raw_scale", ""))
        lines.append(TROW([
            esc(r["platform"]), esc(scale), N(r["mean"], 3), N(r["sd"], 3), N(r["median"], 2), N(r["iqr"], 2), ""
        ]))
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel B. RQ01 film-level rank and linear agreement (95\% CI)}}\\",
        r"\midrule",
        TROW(["Platform pair", "Pearson r [95\\% CI]", "Spearman rho [95\\% CI]", "n", "", "", ""]),
        r"\midrule",
    ]
    for r in j1["film_correlations_primary"]:
        pair = f"{r['platform_a']} - {r['platform_b']}"
        pear = f"{N(r['pearson_r'], 3)} [{N(r['pearson_ci_low'], 3)}, {N(r['pearson_ci_high'], 3)}]"
        spear = f"{N(r['spearman_rho'], 3)} [{N(r['spearman_ci_low'], 3)}, {N(r['spearman_ci_high'], 3)}]"
        lines.append(TROW([esc(pair), pear, spear, INT(r["n"]), "", "", ""]))
    # Remove trailing empty columns for this six-column panel by writing separate tabulars would be cleaner;
    # keep panel C in the same tabularx width with span.
    fl = j2["overall_film_level"]
    pl = j2["overall_pooled"]
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel C. RQ02 film-level and vote-pooled extreme shares}}\\",
        r"\midrule",
        TROW(["Unit", "n", "Low 0.5-1.0", "High 4.5-5.0", "Total extreme", "Net asymmetry", "Delta / raw-to-trimmed mean"]),
        r"\midrule",
        TROW([
            "Film-level mean", INT(j2["scopes"][0]["n_films"]) if isinstance(j2.get("scopes"), list) else "11,621",
            PCT(fl["low_share_mean"]), PCT(fl["high_share_mean"]), PCT(fl["total_extreme_share_mean"]),
            N(fl["net_asymmetry_mean"], 4), "Delta " + N(fl["delta_mean_mean"], 4),
        ]),
        TROW([
            "Vote-pooled", INT(pl["n_votes_pooled"]), PCT(pl["low_share_pooled"]),
            PCT(pl["high_share_pooled"]), PCT(pl["total_extreme_share_pooled"]),
            N(pl["net_asymmetry_pooled"], 4), f"{N(pl['raw_mean_pooled'], 3)} to {N(pl['trimmed_mean_pooled'], 3)}",
        ]),
        r"\midrule",
        r"\multicolumn{7}{@{}p{0.98\textwidth}@{}}{Notes: Panel A scales are IMDb 1-10, Letterboxd 0.5-5.0, RT audience 0-100\% positive, and RT Tomatometer 0-100\% fresh. Panel B includes RT Tomatometer as a reference only. Panel C pooled row is weighted by 30,941,382 ratings; film-level row is unweighted across 11,621 films. Genre overlap is allowed. RQ02 Kruskal-Wallis across 22 genres: H=" + N(j2["kw_total_extreme_share_primary"]["H"], 2) + ", p=" + fmtp(j2["kw_total_extreme_share_primary"]["p"]) + ", epsilon2=" + N(j2["kw_total_extreme_share_primary"]["epsilon_squared"], 4) + ", n=29,580.}\\\\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table*}",
    ]
    write_tex("table3_sec4a_platforms_extremes.tex", lines)

    # Supporting CSVs
    copy_support(rq_dir(1) / "outputs" / "rq01_overall_platform_summary.csv", "table3_rq01_platform_stats.csv")
    copy_support(rq_dir(1) / "outputs" / "rq01_film_correlations_primary.csv", "table3_rq01_film_correlations.csv")
    copy_support(rq_dir(1) / "outputs" / "rq01_genre_rank_correlations.csv", "table3_rq01_genre_rank_correlations.csv")
    copy_support(rq_dir(1) / "outputs" / "rq01_sensitivity_film_correlations.csv", "table3_rq01_sensitivity_film_correlations.csv")
    copy_support(rq_dir(2) / "outputs" / "rq02_film_level_by_genre.csv", "table3_rq02_film_level_by_genre.csv")
    copy_support(rq_dir(2) / "outputs" / "rq02_sensitivity_summary.csv", "table3_rq02_sensitivity_summary.csv")


def build_table4() -> None:
    j5 = load_summary(5)
    j8 = load_summary(8)
    disp = pd.DataFrame(j5["dispersion_by_genre_count"])
    disp = disp.loc[(disp["scope"] == "primary_nonadult_n100_IMDb_k") & (disp["grouping"] == "imdb_genre_count")].copy()
    disp = disp.sort_values("group", key=lambda s: pd.to_numeric(s))
    by_ent = pd.DataFrame(j8["by_genre_primary"]).sort_values("H_norm_mean", ascending=False)
    top5 = by_ent.head(5)
    bot5 = by_ent.tail(5)
    nm = {m["model"]: m for m in j8["nested_models"]}
    dec_b2 = [d for d in j8["nested_decomposition"] if d["small_model"] == "B2_mean_quad_controls" and d["big_model"] == "C_genres_plus_controls"][0]
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Section 4b summary: genre broadening and rating entropy (RQ05 and RQ08). Genres overlap; memberships are not independent groups.}",
        r"\label{tab:dispersion-entropy}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}Xrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel A. RQ05 IMDb genre count tiers (primary n=11,621)}}\\",
        r"\midrule",
        TROW(["IMDb k", "n", "Mean rating", "SD of rating", "Mean entropy", "Mean Gini-Simpson", "Extreme share"]),
        r"\midrule",
    ]
    for _, r in disp.iterrows():
        lines.append(TROW([
            esc(str(r["group"])), INT(r["n_films"]), N(r["mean_rating_mean"], 3), N(r["mean_std_rating"], 3),
            N(r["mean_entropy_norm"], 4), N(r["mean_gini_simpson_unrescaled"], 4), PCT(r["mean_total_extreme_share"]),
        ]))
    single_multi = {r["metric"]: r for r in j5["primary_single_vs_multi"]}
    ent_sm = single_multi["shannon_entropy_normalized"]
    rat_sm = single_multi["mean_rating"]
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}p{0.98\textwidth}@{}}{RQ05 tests: multi (k>=2) vs single (k=1): entropy difference=" + N(ent_sm["mean_diff_multi_minus_single"], 4, plus=True) + ", Cliff's delta=" + N(ent_sm["cliffs_delta"], 4, plus=True) + ", Holm p=" + fmtp(ent_sm["p_holm"]) + "; mean rating difference=" + N(rat_sm["mean_diff_multi_minus_single"], 4, plus=True) + ", Cliff's delta=" + N(rat_sm["cliffs_delta"], 4, plus=True) + ", Holm p=" + fmtp(rat_sm["p_holm"]) + ". Kruskal-Wallis entropy H=" + N(j5["headline"]["kw_entropy"]["H"], 2) + ", epsilon2=" + N(j5["headline"]["kw_entropy"]["epsilon_squared"], 4) + ". Controlled HC3 OLS on entropy: is-multi coefficient=" + N(j5["headline"]["ols_entropy_is_multi_focus"][0]["coef"], 5) + ", p=" + fmtp(j5["headline"]["ols_entropy_is_multi_focus"][0]["p"]) + " (raw advantage reverses sign after controls).}\\\\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel B. RQ08 normalized Shannon entropy extremes (primary n=11,621; 22 genres)}}\\",
        r"\midrule",
        TROW(["Rank group", "Genre", "n", "Mean entropy", "Median entropy", "Mean rating", ""]),
        r"\midrule",
    ]
    for label, dfpart in [("Top", top5), ("Bottom", bot5)]:
        first = True
        for _, r in dfpart.iterrows():
            lines.append(TROW([
                label if first else "", esc(r["genre"]), INT(r["n_films"]), N(r["H_norm_mean"], 4),
                N(r["H_norm_median"], 4), N(r["mean_rating_mean"], 3), "",
            ]))
            first = False
        if label == "Top":
            lines.append(r"\midrule")
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}p{0.98\textwidth}@{}}{RQ08 Kruskal-Wallis across 22 overlapping genres: H=" + N(j8["kw_entropy_across_genres"]["H"], 2) + ", p=" + fmtp(j8["kw_entropy_across_genres"]["p"]) + ", epsilon2=" + N(j8["kw_entropy_across_genres"]["epsilon_squared"], 4) + ", n=29,580. Nested HC3 OLS R2: A (genres)=" + N(nm["A_genres_only"]["R2"], 4) + ", B (mean+mean2)=" + N(nm["B_mean_quad"]["R2"], 4) + ", B2 (+controls)=" + N(nm["B2_mean_quad_controls"]["R2"], 4) + ", C (genres+controls)=" + N(nm["C_genres_plus_controls"]["R2"], 4) + ". Incremental genres beyond B2: delta-R2=" + N(dec_b2["delta_R2"], 4) + ", nested F=" + N(dec_b2["nested_F"], 2) + ", p=" + fmtp(dec_b2["nested_F_p"]) + "; pairwise Holm significant 181/231.}\\\\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table*}",
    ]
    write_tex("table4_sec4b_dispersion_tiers.tex", lines)
    copy_support(rq_dir(5) / "outputs" / "rq05_dispersion_by_genre_count.csv", "table4_rq05_dispersion_by_genre_count.csv")
    copy_support(rq_dir(5) / "outputs" / "rq05_kruskal_by_k.csv", "table4_rq05_kruskal_by_k.csv")
    copy_support(rq_dir(5) / "outputs" / "rq05_single_vs_multi_tests.csv", "table4_rq05_single_vs_multi_tests.csv")
    copy_support(rq_dir(8) / "outputs" / "rq08_by_genre_entropy.csv", "table4_rq08_by_genre_entropy.csv")
    copy_support(rq_dir(8) / "outputs" / "rq08_nested_models.csv", "table4_rq08_nested_models.csv")
    copy_support(rq_dir(8) / "outputs" / "rq08_nested_decomposition.csv", "table4_rq08_nested_decomposition.csv")


def build_table5() -> None:
    j4 = load_summary(4)
    j6 = load_summary(6)
    la, lb = j4["lensA"], j4["lensB"]
    ov6 = j6["overall"]
    rows6 = pd.DataFrame(j6["sensitivity_overall"])
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Section 4c summary: release era, film age, and 12-month stabilization (RQ04 and RQ06). Lens A and Lens B are kept separate.}",
        r"\label{tab:temporal-dynamics}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{minipage}[t]{0.485\textwidth}",
        r"\centering\textbf{(A) RQ04 Lens A release cohorts (n=11,621)}\\",
        r"\vspace{2pt}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        TROW(["Decade", "n", "Mean rating", "Mean entropy"]),
        r"\midrule",
    ]
    for r in la["overall_decades"]:
        lines.append(TROW([esc(r["release_decade"]), INT(r["n_films"]), N(r["mean_rating"], 3), N(r["mean_entropy_norm"], 3)]))
    lines += [
        r"\midrule",
        r"\multicolumn{4}{@{}l}{\textbf{Lens B film age at rating time (cells n>=30)}}\\",
        r"\midrule",
        TROW(["Age bucket", "Cells", "Mean rating", "Mean entropy"]),
        r"\midrule",
    ]
    for r in lb["overall_age_buckets"]:
        lines.append(TROW([esc(r["age_bucket"]), INT(r["n_cells"]), N(r["mean_of_cell_mean_rating"], 3), N(r["mean_of_cell_entropy"], 3)]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.485\textwidth}",
        r"\centering\textbf{(B) RQ06 overall stabilization and drift}\\",
        r"\vspace{2pt}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        TROW(["Metric", "Value", "", ""]),
        r"\midrule",
        TROW(["Cohort movies", INT(ov6["cohort_n"]), "", ""]),
        TROW(["Delta valid (Month 1 >=5)", INT(ov6["delta_valid_n_cum1_ge5"]), "", ""]),
        TROW(["Delta median", N(ov6["delta_median"], 4), "", ""]),
        TROW(["Delta mean", N(ov6["delta_mean"], 4), "", ""]),
        TROW(["Wilcoxon signed-rank p", fmtp(ov6["delta_wilcoxon_vs_zero"]["p"]), "", ""]),
        TROW(["Stabilized by Month 12 (+/-0.10)", PCT(ov6["tstab_tol010_pct_by_m12"] / 100.0, 2), "", ""]),
        TROW(["Median T\\_stab (range 1-13)", N(ov6["tstab_tol010_median_all_incl_13"], 1), "", ""]),
        TROW(["Stabilized by Month 12 (+/-0.05)", PCT(ov6["tstab_tol005_pct_by_m12"] / 100.0, 2), "", ""]),
        r"\midrule",
        r"\multicolumn{4}{@{}l}{\textbf{Sensitivity cohorts}}\\",
        r"\midrule",
        TROW(["Cohort", "n", "Stab. (+/-0.10)", "Median T\\_stab"]),
        r"\midrule",
    ]
    for _, r in rows6.iterrows():
        lines.append(TROW([esc(r["scope"]), INT(r["n_movies"]), PCT(r["pct_stabilized_tol010"] / 100.0, 1), N(r["median_tstab_tol010_incl_13"], 1)]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{minipage}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"Notes: Lens A genre-specific decade trends use exact small-n permutation p-values; no genre has Holm-adjusted p below 0.05 (Family entropy is borderline, p=0.0028, Holm=0.050). Lens B excludes 185 negative-age rows (153 movies; 1,151 votes); its entropy bucket means peak at 20-29 and dip slightly at 30+ even though age 30+ remains higher than age 0-1 in the HC3 OLS controlling genre and decade. RQ06 T\_stab=13 means not stabilized by Month 12; Delta requires Month-1 cumulative n>=5, excluding 3,912 cohort movies. Month-1 >=20, >=30, and cumulative-12 >=100 rows are sensitivity cohorts, not the primary cohort. JS divergence in RQ06 uses base-2 logs (bits).",
        r"\end{minipage}",
        r"\end{table*}",
    ]
    write_tex("table5_sec4c_temporal.tex", lines)

    copy_support(rq_dir(4) / "outputs" / "rq04_lensA_overall_decades.csv", "table5_rq04_lensA_overall_decades.csv")
    copy_support(rq_dir(4) / "outputs" / "rq04_lensA_genre_tests.csv", "table5_rq04_lensA_genre_tests.csv")
    copy_support(rq_dir(4) / "outputs" / "rq04_lensB_overall_age_buckets.csv", "table5_rq04_lensB_overall_age_buckets.csv")
    copy_support(rq_dir(4) / "outputs" / "rq04_lensB_ols_rating.csv", "table5_rq04_lensB_ols_rating.csv")
    copy_support(rq_dir(4) / "outputs" / "rq04_lensB_ols_entropy.csv", "table5_rq04_lensB_ols_entropy.csv")
    copy_support(rq_dir(6) / "outputs" / "rq06_sensitivity_thresholds_overall.csv", "table5_rq06_sensitivity_thresholds_overall.csv")
    copy_support(rq_dir(6) / "outputs" / "rq06_delta_by_genre.csv", "table5_rq06_delta_by_genre.csv")


def build_table6() -> None:
    j3 = load_summary(3)
    j7 = load_summary(7)
    j9 = load_summary(9)
    j10 = load_summary(10)
    slopes = pd.read_csv(rq_dir(3) / "outputs" / "rq03_genre_prominence_slopes.csv").sort_values("slope_log1p_prom", ascending=False)
    pos3 = slopes.head(3)
    neg3 = slopes.tail(3).sort_values("slope_log1p_prom")
    g10 = pd.DataFrame(j10["primary_by_genre"]).sort_values("mean_diff_top10_minus_rest90", ascending=False)
    top3_gap = g10.head(3)
    bot3_gap = g10.tail(3).sort_values("mean_diff_top10_minus_rest90")
    q = j9["overall_quadratic_primary"]
    qb = j9["overall_quadratic_imdb_broad"]
    qs = j9["sensitivity_n500_overall"]
    lines = [
        "% Required in preamble: booktabs, tabularx, array",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Section 4d summary: cast prominence, runtime shape, and vote-volume gaps (RQ03, RQ09, RQ10). All genres overlap.}",
        r"\label{tab:cast-runtime-popularity}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{minipage}[t]{0.325\textwidth}",
        r"\centering\textbf{(A) RQ03 prominence slopes}\\",
        r"\vspace{2pt}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        TROW(["Genre", "Slope", "Holm p"]),
        r"\midrule",
    ]
    for _, r in pos3.iterrows():
        lines.append(TROW([esc(r["genre"]), N(r["slope_log1p_prom"], 4, plus=True), fmtp(r["p_holm"])]))
    lines.append(r"\midrule")
    for _, r in neg3.iterrows():
        lines.append(TROW([esc(r["genre"]), N(r["slope_log1p_prom"], 4, plus=True), fmtp(r["p_holm"])]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.325\textwidth}",
        r"\centering\textbf{(B) RQ09 runtime curvature}\\",
        r"\vspace{2pt}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        TROW(["Metric", "Value", "p"]),
        r"\midrule",
        TROW(["Primary n", INT(q["n"]), ""]),
        TROW(["Beta2 (quadratic term)", N(q["coef_runtime_c2"], 5), fmtp(q["p_runtime_c2_hc3"])]),
        TROW(["Peak (clipped 40-240)", N(q["clipped_peak_runtime"], 1), ""]),
        TROW(["Broad IMDb peak", N(qb["clipped_peak_runtime"], 1), fmtp(qb["p_runtime_c2_hc3"])]),
        TROW(["n>=500 peak", N(qs["clipped_peak_runtime"], 1), fmtp(qs["p_runtime_c2_hc3"])]),
        TROW(["Spline R2 primary", N(j9["overall_spline4_model"]["R2"], 4), ""]),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.325\textwidth}",
        r"\centering\textbf{(C) RQ10 top-10\% vote gaps}\\",
        r"\vspace{2pt}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        TROW(["Genre", "Gap", "Delta"]),
        r"\midrule",
    ]
    for _, r in top3_gap.iterrows():
        lines.append(TROW([esc(r["genre"]), N(r["mean_diff_top10_minus_rest90"], 3, plus=True), N(r["cliffs_delta"], 3, plus=True)]))
    lines.append(r"\midrule")
    for _, r in bot3_gap.iterrows():
        lines.append(TROW([esc(r["genre"]), N(r["mean_diff_top10_minus_rest90"], 3, plus=True), N(r["cliffs_delta"], 3, plus=True)]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{minipage}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"Notes: Panel A shows the three largest positive and three largest negative Holm-significant slopes of log1p(prior actor votes) from an HC3 OLS interaction model with decade and runtime controls; Drama is the reference. Positive Holm-significant slopes are Film-Noir, Western, Horror, and Sci-Fi. Panel B: the primary quadratic beta2<0 has vertex 271.8, clipped to the 240-minute boundary; only Thriller has a significant interior concave peak (184.3 min, p=0.0195). Ten other concave fits are not significant (seven clipped at 240 min), and 11 genres are non-concave/convex/linear (four clipped at 40 min). Broad IMDb uses 49,730 films. Panel C: all 23 genres have positive top-10\% vs remaining-90\% gaps with Holm p<0.05; overall IMDb gap=+0.721 [0.704, 0.738], Cliff's delta=0.344, Spearman rho=0.176 [0.172, 0.181], HC3 OLS beta=0.162; top-100 lists show larger gaps (e.g. Sci-Fi +2.527, Horror +2.463).",
        r"\end{minipage}",
        r"\end{table*}",
    ]
    write_tex("table6_sec4d_cast_runtime_pop.tex", lines)
    for src, dst in [
        (rq_dir(3) / "outputs" / "rq03_genre_prominence_slopes.csv", "table6_rq03_genre_prominence_slopes.csv"),
        (rq_dir(3) / "outputs" / "rq03_overall_prominence_correlations.csv", "table6_rq03_overall_prominence_correlations.csv"),
        (rq_dir(7) / "outputs" / "rq07_logit_low_le4.csv", "table6_rq07_logit_low_le4.csv"),
        (rq_dir(7) / "outputs" / "rq07_logit_high_ge8.csv", "table6_rq07_logit_high_ge8.csv"),
        (rq_dir(7) / "outputs" / "rq07_primary_by_genre.csv", "table6_rq07_primary_by_genre.csv"),
        (rq_dir(9) / "outputs" / "rq09_overall_quadratic_summary.csv", "table6_rq09_overall_quadratic_summary.csv"),
        (rq_dir(9) / "outputs" / "rq09_imdb_broad_quadratic_summary.csv", "table6_rq09_imdb_broad_quadratic_summary.csv"),
        (rq_dir(9) / "outputs" / "rq09_genre_quadratic_slopes.csv", "table6_rq09_genre_quadratic_slopes.csv"),
        (rq_dir(10) / "outputs" / "rq10_genre_top10_vs_rest.csv", "table6_rq10_genre_top10_vs_rest.csv"),
        (rq_dir(10) / "outputs" / "rq10_sensitivity_thresholds_overall.csv", "table6_rq10_sensitivity_thresholds_overall.csv"),
        (rq_dir(10) / "outputs" / "rq10_sensitivity_comparison.csv", "table6_rq10_sensitivity_comparison.csv"),
    ]:
        copy_support(src, dst)


# ---------------------------------------------------------------------------
# Key numbers JSON
# ---------------------------------------------------------------------------
def build_key_numbers() -> None:
    j = {i: load_summary(i) for i in range(1, 11)}
    j3 = j[3]
    j4 = j[4]
    j5 = j[5]
    j6 = j[6]
    j7 = j[7]
    j8 = j[8]
    j9 = j[9]
    j10 = j[10]

    slopes3 = pd.read_csv(rq_dir(3) / "outputs" / "rq03_genre_prominence_slopes.csv")
    low_or = pd.read_csv(rq_dir(7) / "outputs" / "rq07_logit_low_le4.csv")
    high_or = pd.read_csv(rq_dir(7) / "outputs" / "rq07_logit_high_ge8.csv")
    genre_or = lambda df: df.loc[df["term"].str.startswith("genre_")].copy()  # noqa: E731
    lo_g = genre_or(low_or).sort_values("odds_ratio", ascending=False)
    hi_g = genre_or(high_or).sort_values("odds_ratio", ascending=False)
    keep_or = ["term", "coef_logit", "std_err_hc3", "z", "p", "odds_ratio", "or_ci_low", "or_ci_high", "n_model", "p_holm_genre_terms"]

    def model_meta(m: dict, drop=("coefficients", "genres_included", "focus_terms")) -> dict:
        out = {k: v for k, v in m.items() if k not in drop}
        if "focus_terms" in m:
            out["focus_terms"] = m["focus_terms"]
        return out

    def tree(node):
        if inspect_frame(node):
            return node.to_dict("records")
        if isinstance(node, dict):
            return {k: tree(v) for k, v in node.items()}
        if isinstance(node, list):
            return [tree(v) for v in node]
        return node

    def inspect_frame(v) -> bool:
        return isinstance(v, pd.DataFrame)

    key = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": io.SEED,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "shared_scopes": {
            "ml_feature_films_nonadult_n100": 11621,
            "ml_all_films_n100": 12191,
            "ml_nonadult_n500": 6113,
            "imdb_nonadult_valid_year_genres_n100": 148173,
            "imdb_nonadult_valid_year_genres_n500": 71584,
            "imdb_nonadult_valid_year_genres_n1000": 49744,
            "imdb_nonadult_valid_year_genres_n5000": 19405,
        },
        "rq01": {
            "samples": j[1]["samples"],
            "overall_platform_stats": j[1]["overall_platform_stats"],
            "film_correlations_primary": j[1]["film_correlations_primary"],
            "genre_rank_correlations": j[1]["genre_rank_correlations"],
            "genre_profile_stability": j[1]["genre_profile_stability"],
            "viewA_shared15_genres": j[1]["viewA_shared15_genres"],
            "viewB_imdb_labels": pd.read_csv(rq_dir(1) / "outputs" / "rq01_viewB_imdb_labels.csv").to_dict("records"),
            "sensitivity_film_correlations": j[1]["sensitivity_film_correlations"],
        },
        "rq02": {
            "scopes": j[2]["scopes"],
            "overall_film_level": j[2]["overall_film_level"],
            "overall_pooled": j[2]["overall_pooled"],
            "kw_total_extreme_share_primary": j[2]["kw_total_extreme_share_primary"],
            "film_level_by_genre_primary": j[2]["film_level_by_genre_primary"],
            "sensitivity_summary": j[2]["sensitivity_summary"],
            "sensitivity_rank_comparison": j[2]["sensitivity_rank_comparison"],
        },
        "rq03": {
            "scope": j3["scope"],
            "overall_prominence_correlations": j3["overall_prominence_correlations"],
            "ols_overall": {
                **{k: j3["ols_overall"][k] for k in ("n", "r2", "adj_r2", "design_rank_before", "design_rank_after", "condition_number_after", "dropped_columns")},
                "key_coefficients": [c for c in j3["ols_overall"]["coefficients"] if c["term"] in ("log1p_prom", "log1p_runtime")],
            },
            "interaction_model": {
                **{k: j3["interaction_model"][k] for k in ("n", "r2", "adj_r2", "condition_number_after", "reference_genre", "positive_holm_significant_genres", "negative_holm_significant_genres", "null_or_ns_genres")},
            },
            "genre_prominence_slopes": slopes3.to_dict("records"),
            "sensitivity": j3["sensitivity"],
            "sensitivity_flips": j3["sensitivity_flips"],
        },
        "rq04": {
            "design_note": j4["design_note"],
            "min_cell_n": j4["min_cell_n"],
            "lensA": {
                "primary_n": j4["lensA"]["primary_n"],
                "genres_included": j4["lensA"]["genres_included"],
                "sparse_excluded": j4["lensA"]["sparse_excluded"],
                "overall_decades": j4["lensA"]["overall_decades"],
                "genre_decade_cells_n": j4["lensA"]["genre_decade_cells_n"],
                "genre_decade_cells_n30": j4["lensA"]["genre_decade_cells_n30"],
                "genre_tests": j4["lensA"]["genre_tests"],
                "imdb_crosscheck_n": j4["lensA"]["imdb_crosscheck_n"],
                "imdb_decade_mean_corr_with_ml": j4["lensA"]["imdb_decade_mean_corr_with_ml"],
            },
            "lensB": {
                "negative_age_excluded": j4["lensB"]["negative_age_excluded"],
                "cells_before_n30": j4["lensB"]["cells_before_n30"],
                "cells_after_n30": j4["lensB"]["cells_after_n30"],
                "cells_dropped_n30": j4["lensB"]["cells_dropped_n30"],
                "movies_after_n30": j4["lensB"]["movies_after_n30"],
                "genres_included": j4["lensB"]["genres_included"],
                "sparse_excluded": j4["lensB"]["sparse_excluded"],
                "overall_age_buckets": j4["lensB"]["overall_age_buckets"],
                "kw_rating": j4["lensB"]["kw_rating"],
                "kw_entropy": j4["lensB"]["kw_entropy"],
                "spearman_age_rating": j4["lensB"]["spearman_age_rating"],
                "spearman_age_entropy": j4["lensB"]["spearman_age_entropy"],
                "ols_rating": {k: j4["lensB"]["ols_rating"][k] for k in ("n", "r2", "adj_r2", "dropped_columns", "condition_number", "reference_age_bucket", "reference_genre", "reference_decade")},
                "ols_rating_age_terms": [c for c in j4["lensB"]["ols_rating"]["coefficients"] if str(c["term"]).startswith("age_")],
                "ols_entropy": {k: j4["lensB"]["ols_entropy"][k] for k in ("n", "r2", "adj_r2", "dropped_columns", "condition_number", "reference_age_bucket", "reference_genre", "reference_decade")},
                "ols_entropy_age_terms": [c for c in j4["lensB"]["ols_entropy"]["coefficients"] if str(c["term"]).startswith("age_")],
            },
            "sensitivity": j4["sensitivity"],
        },
        "rq05": {
            "scope": j5["scope"],
            "dispersion_by_genre_count_primary": [r for r in j5["dispersion_by_genre_count"] if r["scope"] == "primary_nonadult_n100_IMDb_k"],
            "primary_single_vs_multi": j5["primary_single_vs_multi"],
            "primary_kruskal_by_k": j5["primary_kruskal_by_k"],
            "ols_models": {name: model_meta(m) for name, m in j5["ols_models"].items()},
            "hybrid_pairs": j5["hybrid_pairs"],
            "sensitivity": j5["sensitivity"],
        },
        "rq06": {
            "scope": j6["scope"],
            "overall": j6["overall"],
            "kruskal_delta_across_genres": j6["kruskal_delta_across_genres"],
            "kruskal_tstab_tol010_across_genres": j6["kruskal_tstab_tol010_across_genres"],
            "delta_by_genre": j6["delta_by_genre"],
            "sensitivity_overall": j6["sensitivity_overall"],
            "monthly_overall": j6["monthly_overall"],
        },
        "rq07": {
            "scope": j7["scope"],
            "omnibus_kw_low": j7["omnibus_kw_low"],
            "omnibus_kw_high": j7["omnibus_kw_high"],
            "logit_low_meta": {k: v for k, v in j7["logit_low"].items() if k != "coefficients"},
            "logit_high_meta": {k: v for k, v in j7["logit_high"].items() if k != "coefficients"},
            "logit_low_top_genre_or": lo_g.head(5)[keep_or].to_dict("records"),
            "logit_low_bottom_genre_or": lo_g.tail(5)[keep_or].to_dict("records"),
            "logit_high_top_genre_or": hi_g.head(5)[keep_or].to_dict("records"),
            "logit_high_bottom_genre_or": hi_g.tail(5)[keep_or].to_dict("records"),
            "primary_by_genre": j7["primary_by_genre"],
            "movielens_crosscheck": j7["movielens_crosscheck"],
            "sensitivity_thresholds": j7["sensitivity_thresholds"],
            "sensitivity_comparison": j7["sensitivity_comparison"],
        },
        "rq08": {
            "scope": j8["scope"],
            "kw_entropy_across_genres": j8["kw_entropy_across_genres"],
            "top5_entropy_genres": j8["top5_entropy_genres"],
            "bottom5_entropy_genres": j8["bottom5_entropy_genres"],
            "nested_models": j8["nested_models"],
            "nested_decomposition": j8["nested_decomposition"],
            "spline4_robustness": j8["spline4_robustness"],
            "pairwise_holm_summary": {k: v for k, v in j8["pairwise_holm"].items() if k not in ("top_positive_cliffs", "top_negative_cliffs")},
            "sensitivity_scopes": j8["sensitivity_scopes"],
            "outlier_examples": j8["outlier_examples"],
        },
        "rq09": {
            "scope": j9["scope"],
            "overall_quadratic_primary": j9["overall_quadratic_primary"],
            "overall_quadratic_imdb_broad": j9["overall_quadratic_imdb_broad"],
            "overall_spline4_model": j9["overall_spline4_model"],
            "sensitivity_n500_overall": j9["sensitivity_n500_overall"],
            "binned_overall_primary": j9["binned_overall_primary"],
            "binned_overall_broad_imdb": j9["binned_overall_broad_imdb"],
            "curve_flag_counts": {
                str(k): int(v)
                for k, v in pd.Series([r["curve_flag"] for r in j9["per_genre_quadratic"]]).value_counts().items()
            },
            "n_genres_concave_interior_sig": int(sum(1 for r in j9["per_genre_quadratic"] if r["curve_flag"] == "concave_interior")),
            "n_genres_concave_not_significant": int(sum(1 for r in j9["per_genre_quadratic"] if r["curve_flag"] == "concave_not_significant")),
            "n_genres_non_concave_convex_linear": int(sum(1 for r in j9["per_genre_quadratic"] if r["curve_flag"] == "non_concave_convex_or_linear")),
            "n_genres_boundary_peak": int(sum(1 for r in j9["per_genre_quadratic"] if r["boundary_peak"])),
            "n_concave_not_sig_boundary": int(sum(1 for r in j9["per_genre_quadratic"] if r["curve_flag"] == "concave_not_significant" and r["boundary_peak"])),
            "n_non_concave_boundary": int(sum(1 for r in j9["per_genre_quadratic"] if r["curve_flag"] == "non_concave_convex_or_linear" and r["boundary_peak"])),
            "per_genre_quadratic": j9["per_genre_quadratic"],
        },
        "rq10": {
            "scope": j10["scope"],
            "overall_top10_vs_rest": j10["overall_top10_vs_rest"],
            "primary_by_genre": j10["primary_by_genre"],
            "top100_crossgenre_overlap": j10["top100_crossgenre_overlap"],
            "sensitivity_thresholds_overall": j10["sensitivity_thresholds_overall"],
            "sensitivity_comparison": j10["sensitivity_comparison"],
            "movielens_crosscheck_overall": j10["movielens_crosscheck_overall"],
        },
    }
    io.save_json(ASSETS / "phase3_key_numbers.json", key)


# ---------------------------------------------------------------------------
# Figures copy
# ---------------------------------------------------------------------------
def copy_figures() -> None:
    for n in range(1, 11):
        fdir = rq_dir(n) / "figures"
        for p in sorted(fdir.glob("*")):
            if p.suffix.lower() in (".pdf", ".png"):
                shutil.copyfile(p, FIGS / p.name)


# ---------------------------------------------------------------------------
# Writing pack
# ---------------------------------------------------------------------------
def build_writing_pack() -> None:
    j1, j2, j3, j4, j5, j6, j7, j8, j9, j10 = [load_summary(i) for i in range(1, 11)]
    fc1 = {f"{r['platform_a']}--{r['platform_b']}": r for r in j1["film_correlations_primary"]}
    gr1 = j1["genre_rank_correlations"]
    grA = {f"{r['platform_a']}--{r['platform_b']}": r for r in gr1 if r["view"] == "ViewA_shared15"}
    grB = {f"{r['platform_a']}--{r['platform_b']}": r for r in gr1 if r["view"] == "ViewB_imdb_labels"}
    fl2, pl2 = j2["overall_film_level"], j2["overall_pooled"]
    kw2 = j2["kw_total_extreme_share_primary"]
    slopes3 = pd.read_csv(rq_dir(3) / "outputs" / "rq03_genre_prominence_slopes.csv")
    slopes3 = slopes3.sort_values("slope_log1p_prom", ascending=False)
    overall_ols3 = j3["ols_overall"]
    lp3 = [c for c in overall_ols3["coefficients"] if c["term"] == "log1p_prom"][0]
    lrt3 = [c for c in overall_ols3["coefficients"] if c["term"] == "log1p_runtime"][0]
    im3 = j3["interaction_model"]
    la4, lb4 = j4["lensA"], j4["lensB"]
    age_r = {c["term"]: c for c in lb4["ols_rating"]["coefficients"] if str(c["term"]).startswith("age_")}
    age_e = {c["term"]: c for c in lb4["ols_entropy"]["coefficients"] if str(c["term"]).startswith("age_")}
    sm5 = {r["metric"]: r for r in j5["primary_single_vs_multi"]}
    kw5e = [r for r in j5["primary_kruskal_by_k"] if r["metric"] == "shannon_entropy_normalized"][0]
    kw5r = [r for r in j5["primary_kruskal_by_k"] if r["metric"] == "mean_rating"][0]
    ols5 = j5["headline"]["ols_entropy_is_multi_focus"][0]
    ov6 = j6["overall"]
    kwd6, kwt6 = j6["kruskal_delta_across_genres"], j6["kruskal_tstab_tol010_across_genres"]
    klo, khi = j7["omnibus_kw_low"], j7["omnibus_kw_high"]
    low_or = pd.read_csv(rq_dir(7) / "outputs" / "rq07_logit_low_le4.csv")
    high_or = pd.read_csv(rq_dir(7) / "outputs" / "rq07_logit_high_ge8.csv")
    low_g = low_or[low_or["term"].str.startswith("genre_")].sort_values("odds_ratio", ascending=False)
    high_g = high_or[high_or["term"].str.startswith("genre_")].sort_values("odds_ratio", ascending=False)
    mal = j7["movielens_crosscheck"]
    kw8 = j8["kw_entropy_across_genres"]
    nm8 = {m["model"]: m for m in j8["nested_models"]}
    dec8 = [d for d in j8["nested_decomposition"] if d["small_model"] == "B2_mean_quad_controls" and d["big_model"] == "C_genres_plus_controls"][0]
    q9, qb9, qs9 = j9["overall_quadratic_primary"], j9["overall_quadratic_imdb_broad"], j9["sensitivity_n500_overall"]
    spl9 = j9["overall_spline4_model"]
    qrows9 = j9["per_genre_quadratic"]
    n9_concave_ns = sum(1 for r in qrows9 if r["curve_flag"] == "concave_not_significant")
    n9_concave_ns_boundary = sum(1 for r in qrows9 if r["curve_flag"] == "concave_not_significant" and r["boundary_peak"])
    n9_nonconcave = sum(1 for r in qrows9 if r["curve_flag"] == "non_concave_convex_or_linear")
    n9_nonconcave_boundary = sum(1 for r in qrows9 if r["curve_flag"] == "non_concave_convex_or_linear" and r["boundary_peak"])
    n9_interior = sum(1 for r in qrows9 if r["curve_flag"] == "concave_interior")
    ov10 = j10["overall_top10_vs_rest"]
    g10 = pd.DataFrame(j10["primary_by_genre"]).sort_values("mean_diff_top10_minus_rest90", ascending=False)
    top3g, bot3g = g10.head(3), g10.tail(3)
    ov10_top100 = j10["top100_crossgenre_overlap"]
    ml10 = {r["scope"]: r for r in j10["movielens_crosscheck_overall"]}
    th10 = pd.DataFrame(j10["sensitivity_thresholds_overall"])
    comp10 = pd.DataFrame(j10["sensitivity_comparison"])
    th7 = pd.DataFrame(j7["sensitivity_thresholds"])
    comp7 = pd.DataFrame(j7["sensitivity_comparison"])
    sens6 = pd.DataFrame(j6["sensitivity_overall"])

    # Representative rows
    pos_s3 = slopes3.head(4)
    neg_s3 = slopes3[slopes3["p_holm"] < 0.05].sort_values("slope_log1p_prom").head(5)
    top5_8 = j8["top5_entropy_genres"]
    bot5_8 = j8["bottom5_entropy_genres"]

    L: list[str] = []
    add = L.append
    add("# Movie Ratings IEEE Paper: Writing Pack")
    add("")
    add("Generated from the verified Phase 3 outputs. All numbers are pulled from the saved `outputs/rq*_summary.json` files and their accompanying CSVs. Use this file for prose drafting; use `phase3_key_numbers.json` for machine-readable values and `tables/` plus `figures/` for Overleaf.")
    add("")
    add("## 1. Asset map and Overleaf setup")
    add("")
    add("- `figures/`: 11 PDF/PNG figure pairs covering RQ01-RQ10 plus the RQ04 supplement. Use the PDF files in LaTeX.")
    add("- `tables/table1_dataset_summary.tex` through `table6_sec4d_cast_runtime_pop.tex`: booktabs/tabularx tables ready for `\\input{}`.")
    add("- `tables/table*_rq*.csv`: full supporting results copied from canonical RQ outputs and prefixed by their table number.")
    add("- `phase3_key_numbers.json`: structured headline numbers and full per-genre tables for programmatic checking.")
    add("- `06_logs/phase3_asset_audit.txt`: automated checks for file sizes, dimensions, non-blank pixels, font sizes, and LaTeX/JSON hygiene.")
    add("")
    add("Required preamble packages for the generated tables: `\\usepackage{booktabs}`, `\\usepackage{tabularx}`, `\\usepackage{array}`, `\\usepackage{graphicx}`. The document class is assumed to be `IEEEtran` (two-column). All `table*.tex` files contain a comment line with the package requirement; the comment line is safe to leave in place.")
    add("")
    add("Figure include pattern:")
    add("")
    add("```latex")
    add("\\begin{figure*}[t]")
    add("\\centering")
    add("\\includegraphics[width=\\textwidth]{figures/fig_rq01_platforms.pdf}")
    add("\\caption{Across-platform rating agreement and genre-rank alignment (RQ01).}")
    add("\\label{fig:rq01-platforms}")
    add("\\end{figure*}")
    add("```")
    add("")
    add("All figures except `fig_rq04_supp_entropy_by_decade.pdf` are double-column width. For the single-column RQ04 supplement use:")
    add("")
    add("```latex")
    add("\\begin{figure}[t]")
    add("\\centering")
    add("\\includegraphics[width=\\columnwidth]{figures/fig_rq04_supp_entropy_by_decade.pdf}")
    add("\\caption{Decade-level rating entropy by genre (RQ04 supplement).}")
    add("\\label{fig:rq04-supplement}")
    add("\\end{figure}")
    add("```")
    add("")
    add("## 2. Shared samples and analysis conventions")
    add("")
    add("| Scope | n | Notes |")
    add("|---|---:|---|")
    add("| MovieLens feature films, IMDb non-adult, n_ratings >= 100 | 11,621 | Primary shared scope for RQ02, RQ04 Lens A, RQ05, RQ08 |")
    add("| All MovieLens n_ratings >= 100 | 12,191 | 570 extra rows lack IMDb genre labels; all-ML sensitivity is identical where IMDb labels are required |")
    add("| MovieLens non-adult n_ratings >= 500 | 6,113 | Higher-vote sensitivity for RQ02, RQ05, RQ08, RQ09 |")
    add("| RQ01 three-platform primary complete | 9,901 | From 9,902 exact matches; 9,901 have all three raw ratings; `memoria|2016` lacks IMDb rating |")
    add("| RQ01 floor50/votes100 / floor100/votes500 | 4,269 / 2,696 | Sample-restriction sensitivity |")
    add("| RQ03 primary / runtime OLS | 137,905 / 136,216 | Non-adult, >=1 matched top-3 actor, numVotes >= 100; runtime-valid subset |")
    add("| RQ04 Lens B age cells n>=30 | 37,693 | From 127,991 cells; 185 negative-age rows (153 movies; 1,151 votes) excluded |")
    add("| RQ06 stabilization cohort | 7,942 | 21 genres; News (8) and one blank genre excluded; Delta valid n=4,030 |")
    add("| RQ07 primary IMDb / MovieLens cross-check | 49,744 / 11,621 | Non-adult IMDb >=1,000 votes; low<=4.0 and high>=8.0 tails |")
    add("| RQ09 primary / broad IMDb | 11,609 / 49,730 | Valid runtime 40-240; broad IMDb uses >=1,000 votes |")
    add("| RQ10 primary IMDb | 148,173 | Non-adult, valid year and genres, >=100 votes; 23 genres |")
    add("")
    add("Conventions: scores are raw platform scales and are never rescaled in text; RT audience rating is a 0-100 percentage positive, not a mean. Letterboxd rated data have no vote-count column. Genre indicators overlap (non-mutually-exclusive); genre-level n and tests are therefore membership-level, not independent partitions. Multi-genre OLS/logit models check rank and condition number and retain non-collinear genre indicators. All p-values in prose and tables use `fmt_p`: values below 1e-4 are shown in scientific notation and never as `0.000`. Effect sizes and 95% CIs accompany primary tests. RQ03 prior votes are a retrospective proxy from a 2026 snapshot restricted to prior release years, so they are not pure opening-week fame.")
    add("")
    add("## 3. Section-ready findings by RQ")
    add("")
    add("### RQ01 - Platform comparison and genre alignment")
    add("")
    add(f"**Scope.** Primary complete three-platform sample n=9,901 (raw scales: IMDb 1-10; Letterboxd 0.5-5.0; RT audience 0-100% positive; RT Tomatometer reference 0-100% fresh). Overall means: IMDb {N(j1['overall_platform_stats'][0]['mean'],3)} (SD {N(j1['overall_platform_stats'][0]['sd'],3)}), Letterboxd {N(j1['overall_platform_stats'][1]['mean'],3)} (SD {N(j1['overall_platform_stats'][1]['sd'],3)}), RT audience {N(j1['overall_platform_stats'][2]['mean'],2)} (SD {N(j1['overall_platform_stats'][2]['sd'],2)}), RT Tomatometer {N(j1['overall_platform_stats'][3]['mean'],2)} (SD {N(j1['overall_platform_stats'][3]['sd'],2)}).")
    add("")
    add(f"Film-level agreement is strong but not interchangeable: IMDb--Letterboxd Pearson r={N(fc1['IMDb--Letterboxd']['pearson_r'],3)} [{N(fc1['IMDb--Letterboxd']['pearson_ci_low'],3)}, {N(fc1['IMDb--Letterboxd']['pearson_ci_high'],3)}], Spearman rho={N(fc1['IMDb--Letterboxd']['spearman_rho'],3)}; IMDb--RT audience r={N(fc1['IMDb--RT audience']['pearson_r'],3)} [{N(fc1['IMDb--RT audience']['pearson_ci_low'],3)}, {N(fc1['IMDb--RT audience']['pearson_ci_high'],3)}], rho={N(fc1['IMDb--RT audience']['spearman_rho'],3)}; Letterboxd--RT audience r={N(fc1['Letterboxd--RT audience']['pearson_r'],3)} [{N(fc1['Letterboxd--RT audience']['pearson_ci_low'],3)}, {N(fc1['Letterboxd--RT audience']['pearson_ci_high'],3)}], rho={N(fc1['Letterboxd--RT audience']['spearman_rho'],3)}. Median gaps remain visible in raw distributions (IMDb median {N(j1['overall_platform_stats'][0]['median'],2)}, Letterboxd median {N(j1['overall_platform_stats'][1]['median'],2)}, RT audience median {N(j1['overall_platform_stats'][2]['median'],1)}), so a single platform cannot stand in for another.")
    add("")
    add(f"Genre mean rankings align even more tightly. In View A (15 shared genres), IMDb--Letterboxd Spearman rho={N(grA['IMDb--Letterboxd']['spearman_rho'],3)} [{N(grA['IMDb--Letterboxd']['spearman_ci_low'],3)}, {N(grA['IMDb--Letterboxd']['spearman_ci_high'],3)}], IMDb--RT audience rho={N(grA['IMDb--RT audience']['spearman_rho'],3)}, Letterboxd--RT audience rho={N(grA['Letterboxd--RT audience']['spearman_rho'],3)}. In View B (22 IMDb labels), the corresponding values are {N(grB['IMDb--Letterboxd']['spearman_rho'],3)}, {N(grB['IMDb--RT audience']['spearman_rho'],3)}, and {N(grB['Letterboxd--RT audience']['spearman_rho'],3)}. Documentary, Western, Music, and Drama rank high; Horror, Action, Family, and Comedy rank low (View A: Documentary IMDb {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Documentary'][0]['imdb_mean'],3)}, Letterboxd {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Documentary'][0]['lb_mean'],3)}, RT audience {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Documentary'][0]['rt_aud_mean'],2)}; Horror {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Horror'][0]['imdb_mean'],3)} / {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Horror'][0]['lb_mean'],3)} / {N([r for r in j1['viewA_shared15_genres'] if r['genre']=='Horror'][0]['rt_aud_mean'],2)}).")
    add("")
    add("Sensitivity: floor50/votes100 (n=4,269) and floor100/votes500 (n=2,696) preserve the high film correlations; genre top-3 ordering changes only for IMDb (Music replaced by Drama) under stricter floors. The Letterboxd rated drop-in has no vote-count field, so no vote-weighted cross-platform metric is computed; metadata-only Letterboxd remains unused.")
    add("")
    add("Figure: `fig_rq01_platforms.pdf`. Table: Table 3 Panel A-B. Full genre means: `tables/table3_rq01_*`. ")
    add("")
    add("### RQ02 - Extreme rating share and trimming")
    add("")
    add(f"**Scope.** Primary n=11,621 films and 22 genres (News n=5 excluded). Film-level mean low share (0.5-1.0) = {PCT(fl2['low_share_mean'],2,False)}, high share (4.5-5.0) = {PCT(fl2['high_share_mean'],2,False)}, total extreme share = {PCT(fl2['total_extreme_share_mean'],2,False)}, net asymmetry = {N(fl2['net_asymmetry_mean'],4,plus=True)}; mean per-film shift from raw to trimmed mean = {N(fl2['delta_mean_mean'],4,plus=True)}. At the vote-pooled level (30,941,382 ratings), raw mean {N(pl2['raw_mean_pooled'],3)} falls to trimmed mean {N(pl2['trimmed_mean_pooled'],3)} (delta {N(pl2['delta_mean_pooled'],3,plus=True)}), total extreme share = {PCT(pl2['total_extreme_share_pooled'],2,False)} (low {PCT(pl2['low_share_pooled'],2,False)}, high {PCT(pl2['high_share_pooled'],2,False)}), net asymmetry = {N(pl2['net_asymmetry_pooled'],4,plus=True)}.")
    add("")
    add(f"Across overlapping genres, the Kruskal-Wallis test for total extreme share gives H={N(kw2['H'],2)}, p={fmtp(kw2['p'])}, epsilon2={N(kw2['epsilon_squared'],4)} over n=29,580 genre-film memberships and k=22. Film-level delta is largest for Film-Noir ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Film-Noir'][0]['delta_mean_mean'],4,plus=True)}), War ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='War'][0]['delta_mean_mean'],4,plus=True)}), History ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='History'][0]['delta_mean_mean'],4,plus=True)}), Biography ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Biography'][0]['delta_mean_mean'],4,plus=True)}), and Documentary ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Documentary'][0]['delta_mean_mean'],4,plus=True)}); most negative for Horror ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Horror'][0]['delta_mean_mean'],4,plus=True)}), Family ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Family'][0]['delta_mean_mean'],4,plus=True)}), Action ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Action'][0]['delta_mean_mean'],4,plus=True)}), Sci-Fi ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Sci-Fi'][0]['delta_mean_mean'],4,plus=True)}), and Fantasy ({N([r for r in j2['film_level_by_genre_primary'] if r['genre']=='Fantasy'][0]['delta_mean_mean'],4,plus=True)}).")
    add("")
    add(f"Sensitivity: requiring n_ratings>=500 (n=6,113) changes the mean film-level delta to {N([r for r in j2['sensitivity_summary'] if r['scope']=='nonadult_n500'][0]['delta_mean_mean'],4,plus=True)}, but genre rank correlation with primary is rho={N([r for r in j2['sensitivity_rank_comparison'] if r['scope']=='nonadult_n500'][0]['spearman_delta_mean_vs_primary'],4)} and the top-3 genre ordering is unchanged. The all-ML n>=100 sensitivity is numerically identical to primary because genre labels require the IMDb link. Trimmed skewness skipped zero films.")
    add("")
    add("Figure: `fig_rq02_extremes.pdf`. Table: Table 3 Panel C. Supporting results: `tables/table3_rq02_*`.")
    add("")
    add("### RQ03 - Cast prominence and ratings")
    add("")
    add(f"**Scope.** Primary n=137,905 films (23 genres; Reality-TV 9 and Talk-Show 1 excluded); runtime-valid OLS n=136,216; top-5-billed sensitivity n=136,608. Overall Spearman correlations with IMDb averageRating are tiny: log1p(max prior votes top-3) rho={N(j3['overall_prominence_correlations'][0]['spearman_rho'],4)} [{N(j3['overall_prominence_correlations'][0]['ci_low'],4)}, {N(j3['overall_prominence_correlations'][0]['ci_high'],4)}], p={fmtp(j3['overall_prominence_correlations'][0]['p'])}; max prior credits top-3 rho={N(j3['overall_prominence_correlations'][2]['spearman_rho'],4)} [{N(j3['overall_prominence_correlations'][2]['ci_low'],4)}, {N(j3['overall_prominence_correlations'][2]['ci_high'],4)}].")
    add("")
    add(f"In the overall HC3 OLS (R2={N(overall_ols3['r2'],4)}, adj-R2={N(overall_ols3['adj_r2'],4)}, n={INT(overall_ols3['n'])}, condition number={N(overall_ols3['condition_number_after'],0)}), log1p prominence has coefficient {N(lp3['coef'],4)} (95% CI {N(lp3['ci_low'],4)} to {N(lp3['ci_high'],4)}, p={fmtp(lp3['p'])}) while runtime coefficient is {N(lrt3['coef'],3)}. The genre-specific interaction model (R2={N(im3['r2'],4)}, adj-R2={N(im3['adj_r2'],4)}) finds positive Holm-significant slopes for {', '.join(im3['positive_holm_significant_genres'])} and negative slopes for {', '.join(im3['negative_holm_significant_genres'])}. Leading positive slopes: " + "; ".join(f"{r['genre']} +{N(r['slope_log1p_prom'],4)} (Holm p={fmtp(r['p_holm'])})" for _, r in pos_s3.iterrows()) + ". The largest negative slopes include " + "; ".join(f"{r['genre']} {N(r['slope_log1p_prom'],4,plus=True)} (Holm p={fmtp(r['p_holm'])})" for _, r in neg_s3.iterrows()) + ".")
    add("")
    add("Sensitivity: using numVotes>=1000 (top-3 model) changes top-3 genres from Film-Noir, Western, Horror to Horror, Sci-Fi, Documentary (slope-rank rho=0.704), and flips signs for Adventure, Biography, Documentary, Animation, Western, Sport, Film-Noir. Using top-5-billed actors changes only Adventure's sign; slope-rank rho=0.986 and Film-Noir loses significance. The MovieLens cross-check (n=11,226 matched) reverses the overall sign: rho=-0.184 [-0.201, -0.166], although cross-genre rank agreement between IMDb and MovieLens slopes is rho=0.659. Treat cast-prominence associations as small, genre-dependent, and sensitive to the prominence measure.")
    add("")
    add("Figure: `fig_rq03_actors.pdf`. Table: Table 6 Panel A. Supporting results: `tables/table6_rq03_*`.")
    add("")
    add("### RQ04 - Release era and film age")
    add("")
    add(f"**Scope.** Two separate lenses. Lens A: n=11,621 films, 22 genres (News 5 excluded), 132 genre x decade cells with n>=30. Lens B: 37,693 movie x age cells with >=30 votes (from 127,991 before filtering; 15,391 movies remain), 22 genres (News 7 excluded); 185 negative-age rows (153 movies; 1,151 votes) excluded.")
    add("")
    add(f"Lens A decade means move non-monotonically: mean rating {N(la4['overall_decades'][0]['mean_rating'],3)} in <=1959, {N(la4['overall_decades'][3]['mean_rating'],3)} in the 1980s, {N(la4['overall_decades'][7]['mean_rating'],3)} in 2020-2023; entropy rises from {N(la4['overall_decades'][0]['mean_entropy_norm'],3)} to {N(la4['overall_decades'][7]['mean_entropy_norm'],3)}. At genre level, exact small-n Spearman p-values find no genre with Holm-adjusted p below 0.05; Family entropy is borderline (rho={N([r for r in la4['genre_tests'] if r['genre']=='Family'][0]['spearman_entropy_rho'],3)}, p={fmtp([r for r in la4['genre_tests'] if r['genre']=='Family'][0]['spearman_entropy_p'])}, Holm p={fmtp([r for r in la4['genre_tests'] if r['genre']=='Family'][0]['spearman_entropy_p_holm'])}). The IMDb decade cross-check correlates with MovieLens decade means at rho={N(la4['imdb_decade_mean_corr_with_ml']['rho'],3)} (p={fmtp(la4['imdb_decade_mean_corr_with_ml']['p'])}, n=8).")
    add("")
    add(f"Lens B shows a clearer age pattern. Mean cell rating is {N(lb4['overall_age_buckets'][0]['mean_of_cell_mean_rating'],3)} at age 0-1, dips to {N(lb4['overall_age_buckets'][3]['mean_of_cell_mean_rating'],3)} at 10-19, then rises to {N(lb4['overall_age_buckets'][5]['mean_of_cell_mean_rating'],3)} at 30+. Mean cell entropy is {N(lb4['overall_age_buckets'][0]['mean_of_cell_entropy'],3)} at age 0-1, rises to a peak of {N(lb4['overall_age_buckets'][4]['mean_of_cell_entropy'],3)} at age 20-29, and is {N(lb4['overall_age_buckets'][5]['mean_of_cell_entropy'],3)} at 30+ (still higher than age 0-1 in the controlled OLS). Kruskal-Wallis across age buckets: rating H={N(lb4['kw_rating']['H'],2)}, p={fmtp(lb4['kw_rating']['p'])}, epsilon2={N(lb4['kw_rating']['epsilon_squared'],4)}; entropy H={N(lb4['kw_entropy']['H'],2)}, p={fmtp(lb4['kw_entropy']['p'])}, epsilon2={N(lb4['kw_entropy']['epsilon_squared'],4)}. HC3 OLS controlling genre and decade gives R2={N(lb4['ols_rating']['r2'],4)} for rating and {N(lb4['ols_entropy']['r2'],4)} for entropy; relative to age 0-1, age 30+ rating coefficient {N(age_r['age_30+']['coef'],3,plus=True)} (p={fmtp(age_r['age_30+']['p'])}) and entropy coefficient {N(age_e['age_30+']['coef'],3,plus=True)} (p={fmtp(age_e['age_30+']['p'])}).")
    add("")
    add(f"Sensitivity: cell-level and pooled correlations are rho={N(j4['sensitivity']['cell_vs_pooled_rating_spearman']['rho'],3)} for rating and {N(j4['sensitivity']['cell_vs_pooled_entropy_spearman']['rho'],3)} for entropy. The age-related rating non-monotonicity and entropy gradient are descriptive of this MovieLens/TMDb age window; they do not identify a causal aging effect.")
    add("")
    add("Figures: `fig_rq04_temporal_age.pdf` and `fig_rq04_supp_entropy_by_decade.pdf`. Table: Table 5 Panel A. Supporting results: `tables/table5_rq04_*`.")
    add("")
    add("### RQ05 - Genre breadth and hybridization")
    add("")
    add(f"**Scope.** Primary n=11,621; IMDb genre count k is capped at 3 (k=1: 1,091; k=2: 3,096; k=3: 7,434). Mean normalized entropy is {N([r for r in j5['dispersion_by_genre_count'] if r['scope']=='primary_nonadult_n100_IMDb_k' and r['group']=='1'][0]['mean_entropy_norm'],4)} (k=1), {N([r for r in j5['dispersion_by_genre_count'] if r['scope']=='primary_nonadult_n100_IMDb_k' and r['group']=='2'][0]['mean_entropy_norm'],4)} (k=2), and {N([r for r in j5['dispersion_by_genre_count'] if r['scope']=='primary_nonadult_n100_IMDb_k' and r['group']=='3'][0]['mean_entropy_norm'],4)} (k=3); mean rating declines from {N([r for r in j5['dispersion_by_genre_count'] if r['scope']=='primary_nonadult_n100_IMDb_k' and r['group']=='1'][0]['mean_rating_mean'],3)} to {N([r for r in j5['dispersion_by_genre_count'] if r['scope']=='primary_nonadult_n100_IMDb_k' and r['group']=='3'][0]['mean_rating_mean'],3)}. Kruskal-Wallis entropy H={N(kw5e['H'],2)}, p={fmtp(kw5e['p'])}, epsilon2={N(kw5e['epsilon_squared'],4)}; mean-rating H={N(kw5r['H'],2)}, p={fmtp(kw5r['p'])}, epsilon2={N(kw5r['epsilon_squared'],4)}.")
    add("")
    add(f"Multi-genre films have slightly higher raw entropy than single-genre films (difference {N(sm5['shannon_entropy_normalized']['mean_diff_multi_minus_single'],4,plus=True)}, Cliff's delta {N(sm5['shannon_entropy_normalized']['cliffs_delta'],4,plus=True)}, Holm p={fmtp(sm5['shannon_entropy_normalized']['p_holm'])}) but lower mean rating (difference {N(sm5['mean_rating']['mean_diff_multi_minus_single'],4,plus=True)}, Cliff's delta {N(sm5['mean_rating']['cliffs_delta'],4,plus=True)}, Holm p={fmtp(sm5['mean_rating']['p_holm'])}). After controls, the entropy advantage reverses sign: HC3 OLS is-multi coefficient {N(ols5['coef'],5,plus=True)} (95% CI {N(ols5['ci_low'],5)} to {N(ols5['ci_high'],5)}, p={fmtp(ols5['p'])}). Highest-entropy hybrid pairs include " + ", ".join(f"{r['pair']} (n={r['n_films']}, entropy {N(r['mean_entropy_norm'],3)})" for r in j5['hybrid_pairs']['top15_most_frequent'][:3]) + ".")
    add("")
    add("Sensitivity: at n_ratings>=500 (n=6,113), IMDb k-group entropy means are 0.8133 (k=1), 0.8121 (k=2), and 0.8247 (k=3); Kruskal-Wallis is significant (H=46.57, p=7.71e-11, epsilon2=0.0073), but the monotonic rank-direction comparison does not hold (Spearman rho=0.50, p=1.00) because k=2 dips slightly below k=1. The all-ML n>=100 IMDb-group comparison preserves direction (rho=1.00, p=0.333) with a k=0 group lacking IMDb labels. Using the uncapped MovieLens genre count in the primary sample, mean entropy rises across k=1 to 4+ (0.813, 0.823, 0.835, 0.847), while k=0 is 0.857. State the raw multi-genre entropy advantage cautiously because it flips under controls.")
    add("")
    add("Figure: `fig_rq05_hybridization.pdf`. Table: Table 4 Panel A. Supporting results: `tables/table4_rq05_*`.")
    add("")
    add("### RQ06 - 12-month stabilization")
    add("")
    add(f"**Scope.** Cohort n=7,942 (21 genres, News n=8 excluded; one blank genre); every movie reindexed to months 1-24 with zero-fill; all pass anchor cumulative 24-month >=10. Delta (month-12 mean minus month-1 mean) is defined for n=4,030 movies with month-1 cumulative >=5; 3,912 are excluded from Delta. Overall delta mean={N(ov6['delta_mean'],4,plus=True)}, median={N(ov6['delta_median'],4,plus=True)}, IQR [{N(ov6['delta_q1'],4)}, {N(ov6['delta_q3'],4)}]; Wilcoxon vs zero p={fmtp(ov6['delta_wilcoxon_vs_zero']['p'])}.")
    add("")
    add(f"By month 12, {PCT(ov6['tstab_tol010_pct_by_m12'] / 100.0,2,False)} of movies have stabilized at tolerance +/-0.10 and {PCT(ov6['tstab_tol005_pct_by_m12'] / 100.0,2,False)} at +/-0.05; median T_stab is {N(ov6['tstab_tol010_median_all_incl_13'],1)} months (7 among stabilized-only; 13 means not stabilized). Genre differences are significant for both delta (H={N(kwd6['H'],2)}, p={fmtp(kwd6['p'])}, epsilon2={N(kwd6['epsilon_squared'],4)}) and T_stab (H={N(kwt6['H'],2)}, p={fmtp(kwt6['p'])}, epsilon2={N(kwt6['epsilon_squared'],4)}), but effect sizes are small. Largest positive delta: " + ", ".join(f"{r['genre']} {N(r['mean_delta_r_1_to_12'],4,plus=True)}" for r in j6['headline']['top5_positive_delta_genres'][:3]) + "; largest negative: " + ", ".join(f"{r['genre']} {N(r['mean_delta_r_1_to_12'],4,plus=True)}" for r in j6['headline']['top5_negative_delta_genres'][:3]) + ".")
    add("")
    add("Sensitivity: restricting to Month-1 cumulative >=20 (n=2,097), >=30 (n=1,597), or cumulative 12-month >=100 (n=3,552) raises stabilization by Month 12 to 93.3%, 94.6%, and 92.6% at +/-0.10, with median T_stab falling to 4, 4, and 6 months. Because 3,912 cohort movies have Month-1 cumulative <5 and are omitted from Delta, the 73.8% stabilization rate applies only to Delta-valid movies; it is not a universal threshold for every film.")
    add("")
    add("Figure: `fig_rq06_stabilization.pdf`. Table: Table 5 Panel B. Supporting results: `tables/table5_rq06_*`.")
    add("")
    add("### RQ07 - Extreme low versus high ratings")
    add("")
    add(f"**Scope.** Primary IMDb n=49,744 (non-adult, valid year and genres, >=1,000 votes); 23 genres (Talk-Show 1 excluded). Overall low share (<=4.0)={PCT(j7['scope']['primary_share_low'],2,False)} ({INT(j7['scope']['primary_count_low'])} films); high share (>=8.0)={PCT(j7['scope']['primary_share_high'],2,False)} ({INT(j7['scope']['primary_count_high'])} films). Kruskal-Wallis across overlapping genre memberships: low H={N(klo['H'],2)}, p={fmtp(klo['p'])}, epsilon2={N(klo['epsilon_squared'],4)}, n={INT(klo['n'])}; high H={N(khi['H'],2)}, p={fmtp(khi['p'])}, epsilon2={N(khi['epsilon_squared'],4)}, n={INT(khi['n'])}.")
    add("")
    add("Per-genre low shares are highest for " + ", ".join(f"{r['genre']} {PCT(r['share_le_4_0'],1,False)} (n={INT(r['n'])})" for r in sorted(j7['primary_by_genre'], key=lambda x: x['share_le_4_0'], reverse=True)[:4]) + " and lowest for " + ", ".join(f"{r['genre']} {PCT(r['share_le_4_0'],2,False)}" for r in sorted(j7['primary_by_genre'], key=lambda x: x['share_le_4_0'])[:3]) + ". High shares are highest for " + ", ".join(f"{r['genre']} {PCT(r['share_ge_8_0'],1,False)}" for r in sorted(j7['primary_by_genre'], key=lambda x: x['share_ge_8_0'], reverse=True)[:4]) + ".")
    add("")
    add(f"HC3 logit (L-BFGS) results agree on direction. The low model drops News because it has zero low events; converged=True for both models. Top adjusted ORs for low ratings: " + ", ".join(f"{r['term'].replace('genre_','')} OR={N(r['odds_ratio'],2)} [{N(r['or_ci_low'],2)}, {N(r['or_ci_high'],2)}], Holm p={fmtp(r['p_holm_genre_terms'])}" for _, r in low_g.head(5).iterrows()) + ". Strongest protective low-tail genres include " + ", ".join(f"{r['term'].replace('genre_','')} OR={N(r['odds_ratio'],2)}" for _, r in low_g.tail(4).sort_values('odds_ratio').iterrows()) + ". For high ratings, the largest ORs are " + ", ".join(f"{r['term'].replace('genre_','')} OR={N(r['odds_ratio'],2)} [{N(r['or_ci_low'],2)}, {N(r['or_ci_high'],2)}]" for _, r in high_g.head(4).iterrows()) + "; Horror has the smallest OR ({N(high_g.tail(1)['odds_ratio'].iloc[0],2)}).")
    add("")
    add("Sensitivity is substantial for tail shares: low share falls from 9.16% (n>=100) to 6.82% (n>=500), 5.15% (n>=1,000), and 2.27% (n>=5,000); high share rises from 2.96% to 3.33%, 3.76%, and 5.34%; the low-to-high ratio flips from 3.10 to 0.43 at n>=5,000. Genre top-3 lists change across thresholds, though low-share rank correlations with primary remain high (rho 0.955 for n>=100, 0.982 for n>=500, 0.865 for n>=5,000; high-share rank rho at n>=5,000 is 0.937). MovieLens cross-check (n=11,621; thresholds applied to 2x mean rating) preserves low-share rank (rho={N(mal['genre_share_corr_low']['rho'],3)}) but not high-share rank (rho={N(mal['genre_share_corr_high']['rho'],3)}, p={fmtp(mal['genre_share_corr_high']['p'])}).")
    add("")
    add("Figure: `fig_rq07_high_low_tiers.pdf`. Table 2 summarizes the RQ07 scope/methods; logit and per-genre outputs are supporting files (`tables/table6_rq07_*`).")
    add("")
    add("### RQ08 - Rating entropy by genre")
    add("")
    add(f"**Scope.** Primary n=11,621; 22 genres (News n=5 excluded); 29,580 genre-film memberships; normalized Shannon entropy over 10 half-star bins (0=one bin, 1=uniform). Kruskal-Wallis across genres: H={N(kw8['H'],2)}, p={fmtp(kw8['p'])}, epsilon2={N(kw8['epsilon_squared'],4)}. Highest mean entropy: " + ", ".join(f"{r['genre']} {N(r['H_norm_mean'],4)} (n={INT(r['n_films'])})" for r in top5_8) + ". Lowest: " + ", ".join(f"{r['genre']} {N(r['H_norm_mean'],4)} (n={INT(r['n_films'])})" for r in bot5_8) + ".")
    add("")
    add(f"Incremental explanatory power is clear but modest after controls. Nested HC3 OLS R2: genres only A={N(nm8['A_genres_only']['R2'],4)}, mean+mean2 B={N(nm8['B_mean_quad']['R2'],4)}, B2 with controls={N(nm8['B2_mean_quad_controls']['R2'],4)}, C genres+controls={N(nm8['C_genres_plus_controls']['R2'],4)}; adding genres beyond B2 gives delta-R2={N(dec8['delta_R2'],4)}, nested F={N(dec8['nested_F'],2)}, p={fmtp(dec8['nested_F_p'])}, HC3 Wald p={fmtp(dec8['wald_HC3_p_added_block'])}. Pairwise Holm tests are significant for 181 of 231 genre pairs; the largest positive gap is Horror minus Film-Noir (Cliff's delta={N(j8['pairwise_holm']['top_positive_cliffs'][0]['cliffs_delta'],3)}), while the largest negative contrasts are Biography minus Animation (delta {N(j8['pairwise_holm']['top_negative_cliffs'][0]['cliffs_delta'],3)}) and Drama minus Horror (delta {N(j8['pairwise_holm']['top_negative_cliffs'][1]['cliffs_delta'],3)}). The 4-df spline robustness R2={N(j8['spline4_robustness']['R2'],4)} is slightly below the quadratic B2 R2.")
    add("")
    add("Sensitivity: n>=500 (n=6,113) retains the same entropy ordering pattern (KW H=1883.12, epsilon2=0.1174); all-ML n>=100 is identical where IMDb labels are required. Example high-entropy titles are Grind (2003) (H={N(j8['outlier_examples'][2]['shannon_entropy_normalized'],3)}) and 365 Days (2020) (H={N(j8['outlier_examples'][3]['shannon_entropy_normalized'],3)}); low-entropy examples are Reckless (1995) (H={N(j8['outlier_examples'][0]['shannon_entropy_normalized'],3)}) and Widows' Peak (1994) (H={N(j8['outlier_examples'][1]['shannon_entropy_normalized'],3)}). Genres overlap, so all pairwise tests are descriptive rather than independent-group comparisons.")
    add("")
    add("Figure: `fig_rq08_entropy.pdf`. Table: Table 4 Panel B. Supporting results: `tables/table4_rq08_*`.")
    add("")
    add("### RQ09 - Runtime and rating skewness")
    add("")
    add(f"**Scope.** Primary n=11,609 (non-adult MovieLens feature films, n_ratings>=100, valid IMDb runtime 40-240; 22 genres, News 5 excluded); broad IMDb check n=49,730 (non-adult, >=1,000 votes, valid runtime). Binned primary means form a U-shape: {N(j9['binned_overall_primary'][0]['mean_rating'],3)} in 40-75 min, {N(j9['binned_overall_primary'][1]['mean_rating'],3)} in 76-90, rising to {N(j9['binned_overall_primary'][7]['mean_rating'],3)} in 181-240; mean adjusted skewness moves from {N(j9['binned_overall_primary'][0]['mean_skewness'],3)} to {N(j9['binned_overall_primary'][7]['mean_skewness'],3)}.")
    add("")
    add(f"Overall quadratic HC3 model (runtime centered at 120 and scaled per 10 minutes; controls: release decade and log1p ratings count) has beta1={N(q9['coef_runtime_c'],4)} (p={fmtp(q9['p_runtime_c'])}), beta2={N(q9['coef_runtime_c2'],5)} (p={fmtp(q9['p_runtime_c2_hc3'])}), R2={N(q9['R2'],4)}, adj-R2={N(q9['adj_R2'],4)}; the vertex is {N(q9['raw_vertex_runtime'],1)} min, outside the observed range and clipped to 240 (boundary_peak=True). The 4-df spline model R2={N(spl9['R2'],4)}. Broad IMDb (1-10 raw ratings) also gives concave beta2={N(qb9['coef_runtime_c2'],5)} (p={fmtp(qb9['p_runtime_c2_hc3'])}) with vertex {N(qb9['clipped_peak_runtime'],1)} min; n>=500 primary-like sensitivity (n={INT(qs9['n'])}) gives vertex {N(qs9['clipped_peak_runtime'],1)} min (p={fmtp(qs9['p_runtime_c2_hc3'])}).")
    add("")
    add(f"Genre-specific tests must be read with flags: only Thriller has a significant interior concave peak ({N([r for r in qrows9 if r['genre']=='Thriller'][0]['clipped_peak_runtime'],1)} min, p={fmtp([r for r in qrows9 if r['genre']=='Thriller'][0]['p_runtime_c2_hc3'])}); {n9_concave_ns} other concave fits are not significant ({n9_concave_ns_boundary} clipped at 240 min), and {n9_nonconcave} genres are non-concave, convex, or linear ({n9_nonconcave_boundary} clipped at 40 min). Bootstrap 95% CIs for peak values are saved per genre. Do not claim a universal optimal runtime; frame the overall pattern as a concave association driven by a long-runtime upper tail and heterogeneous genre curves.")
    add("")
    add("Figure: `fig_rq09_runtime.pdf`. Table: Table 6 Panel B. Supporting results: `tables/table6_rq09_*`.")
    add("")
    add("### RQ10 - Vote volume versus ratings")
    add("")
    add(f"**Scope.** Primary IMDb n=148,173 (non-adult, valid year and genres, >=100 votes); 23 genres (Reality-TV 22, Talk-Show 6, Game-Show 2 excluded). Within each genre, top decile by numVotes (ceil 10% of genre n) is compared with the remaining 90%. Overall top-decile mean rating={N(ov10['top10_mean_rating'],3)} vs remaining={N(ov10['rest90_mean_rating'],3)}, gap=+{N(ov10['mean_diff'],3)} [bootstrap 95% CI {N(ov10['mean_diff_boot_ci_low'],3)}, {N(ov10['mean_diff_boot_ci_high'],3)}], Cliff's delta={N(ov10['cliffs_delta'],3)}, Spearman rho(votes, rating)={N(ov10['spearman_rho'],4)} [{N(ov10['spearman_ci_low'],4)}, {N(ov10['spearman_ci_high'],4)}]. Controlling release decade, HC3 OLS log1p(votes) beta={N(ov10['ols_beta_log1p_votes_hc3'],4)} (95% CI {N(ov10['ols_ci_low'],4)} to {N(ov10['ols_ci_high'],4)}, p={fmtp(ov10['ols_p_hc3'])}), partial correlation={N(ov10['partial_corr_controlling_decade'],3)}.")
    add("")
    add("Every one of the 23 genres has a positive top-decile gap significant after Holm. Largest gaps: " + ", ".join(f"{r['genre']} +{N(r['mean_diff_top10_minus_rest90'],3)} (delta {N(r['cliffs_delta'],3)})" for _, r in top3g.iterrows()) + ". Smallest (still positive): " + ", ".join(f"{r['genre']} +{N(r['mean_diff_top10_minus_rest90'],3)} (delta {N(r['cliffs_delta'],3)})" for _, r in bot3g.iterrows()) + f". Top-100 most-voted titles show larger gaps (e.g. Sci-Fi +{N([r for r in j10['primary_by_genre'] if r['genre']=='Sci-Fi'][0]['mean_diff_top100_minus_rest'],3)}, Horror +{N([r for r in j10['primary_by_genre'] if r['genre']=='Horror'][0]['mean_diff_top100_minus_rest'],3)}). Of {INT(ov10_top100['n_unique_titles_in_any_top100'])} unique titles appearing in any genre top-100 list, {INT(ov10_top100['n_titles_in_multiple_genre_top100'])} appear in multiple genre lists (maximum {INT(ov10_top100['max_genres_for_one_title'])} genres), so top lists are not independent across genres.")
    add("")
    add(f"Sensitivity: threshold n>=50/100/500/1,000 changes genre gaps only modestly in rank but top-3 lists can change; MovieLens cross-check (n=11,621 at >=100 ratings) gives rho(n_ratings, mean_rating)={N(ml10['ml_n100']['spearman_nratings_mean_rating'],3)} [{N(ml10['ml_n100']['ci_mean_low'],3)}, {N(ml10['ml_n100']['ci_mean_high'],3)}], consistent in sign with IMDb. Because numVotes accumulate over time and high-vote films are selective, this is an association, not evidence that votes cause higher ratings.")
    add("")
    add("Figure: `fig_rq10_popularity.pdf`. Table: Table 6 Panel C. Supporting results: `tables/table6_rq10_*`.")
    add("")
    add("## 4. Tables and figure placement")
    add("")
    add("| Asset | Content | Suggested placement |")
    add("|---|---|---|")
    add("| `table1_dataset_summary.tex` | Verified raw/prepared datasets, row counts, coverage | Data section or appendix; full-page float |")
    add("| `table2_rq_methods.tex` | RQ scope/methods/sensitivity map | Start of Section 3 or Methods |")
    add("| `table3_sec4a_platforms_extremes.tex` | RQ01 dispersion/agreement + RQ02 extremes | Section 4a after first paragraph |")
    add("| `table4_sec4b_dispersion_tiers.tex` | RQ05 genre-count tiers + RQ08 entropy extremes | Section 4b |")
    add("| `table5_sec4c_temporal.tex` | RQ04 lenses + RQ06 stabilization | Section 4c |")
    add("| `table6_sec4d_cast_runtime_pop.tex` | RQ03 slopes + RQ09 curvature + RQ10 gaps | Section 4d |")
    add("")
    add("### 6-page versus 8-page figure selection")
    add("")
    add("| Figure | 6-page core paper | 8-page extended paper | Rationale |")
    add("|---|---|---|---|")
    add("| `fig_rq01_platforms.pdf` | Include | Include | Establishes measurement agreement across platforms |")
    add("| `fig_rq02_extremes.pdf` | Include | Include | Shows extreme-rating asymmetry and genre spread |")
    add("| `fig_rq03_actors.pdf` | Supplement | Include | Prominence slopes are small and sensitivity-prone |")
    add("| `fig_rq04_temporal_age.pdf` | Include | Include | Covers both release-era and film-age lenses |")
    add("| `fig_rq04_supp_entropy_by_decade.pdf` | Supplement | Optional supplement | Narrow decade-by-genre entropy diagnostic |")
    add("| `fig_rq05_hybridization.pdf` | Supplement | Include | Raw entropy advantage flips sign after controls |")
    add("| `fig_rq06_stabilization.pdf` | Include | Include | Central 12-month stabilization result |")
    add("| `fig_rq07_high_low_tiers.pdf` | Supplement | Include | Tail-share thresholds are a key sensitivity story |")
    add("| `fig_rq08_entropy.pdf` | Include | Include | Strongest genre-effect display in Section 4b |")
    add("| `fig_rq09_runtime.pdf` | Supplement | Include | Most genre curves are boundary or non-concave |")
    add("| `fig_rq10_popularity.pdf` | Include | Include | Clean, consistent top-vote gap across 23 genres |")
    add("")
    add("For a 6-page conference submission, keep six main figures: RQ01, RQ02, RQ04, RQ06, RQ08, and RQ10; place RQ03, RQ05, RQ07, RQ09, and the RQ04 supplement in supplementary material or omit with a one-sentence pointer to the repository. For an 8-page version, include all ten main figures (RQ04 supplement optional) and all six tables; move Table 1 to an appendix if layout is tight. Even in the 6-page version, keep Tables 1-6 available as supplementary assets.")
    add("")
    add("## 5. Sensitivity verdict table")
    add("")
    add("| RQ | Primary result | Sensitivity check | Verdict |")
    add("|---|---|---|---|")
    add("| RQ01 | High film/platform and genre-rank agreement | floor50/votes100; floor100/votes500 | Film correlations robust; IMDb top-3 genre changes Music -> Drama at stricter floors |")
    add("| RQ02 | Film-level delta ~0; pooled high-tail trimming matters; genre KW significant | n_ratings>=500 | Rank and top-3 stable (rho .985); mean delta magnitude shifts |")
    add("| RQ03 | Small positive overall slope; heterogeneous genre slopes | numVotes>=1000; top-5 bills; MovieLens | Top-3 and signs change; ML overall sign reverses; use as small association only |")
    add("| RQ04 | No Holm-significant genre linear trend; older film-age cells higher entropy | exact small-n p; cell-vs-pooled | No rating trend survives; entropy age gradient robust across cell/pooled |")
    add("| RQ05 | Raw multi-genre entropy slightly higher | controls; n>=500; uncapped ML k | Sign flips after controls; n>=500 k-direction fails |")
    add("| RQ06 | Delta ns overall; 73.8% stabilized by M12 (+/-0.10) | M1>=20/30; cum12>=100 | Stabilization rises to 92-95%; high-vote cohorts stabilize sooner |")
    add("| RQ07 | Low tail larger overall; genre tails strongly structured | n>=100/500/1,000/5,000; ML | Low/high shares and top-3 change; ratio flips at n>=5,000; ML high-rank weak |")
    add("| RQ08 | Genre differences in entropy (epsilon2 .098) | n>=500; SE/spline; all-ML | Direction and large effect survive; all-ML identical where IMDb labels required |")
    add("| RQ09 | Overall concave quadratic but boundary peak; only Thriller interior concave | n>=500; broad IMDb; spline | Peak location moves (198-240); non-concave/boundary flags remain |")
    add("| RQ10 | All 23 genre top-10% gaps positive and Holm significant | thresholds 50/100/500/1,000; ML | Positive association robust in sign; top-3 lists can change |")
    add("")
    add("## 6. Limitations and phrasing guardrails")
    add("")
    add("- Observational associations only: do not write that votes, runtime, cast prominence, genre breadth, or film age cause ratings.")
    add("- Raw scales: IMDb 1-10, Letterboxd 0.5-5.0, MovieLens 0.5-5.0, RT audience/Tomatometer 0-100%. Never present a rescaled score as the platform's raw value; report raw means and, if needed, normalized values only as clearly labeled derived quantities.")
    add("- RT audience rating is a positive-share percentage, not an average star rating. Letterboxd rated drop-in has no vote-count column, so vote-weighted Letterboxd analyses are unavailable; metadata-only Letterboxd is not a rating source.")
    add("- Genres overlap and are non-mutually-exclusive. State this in every genre table/figure caption or nearby text. Genre groups are not independent partitions, and genre-level n counts memberships rather than unique films.")
    add("- Stricter vote thresholds select different films and are not missing-at-random; sensitivity changes are substantive findings, not nuisance noise.")
    add("- RQ03 prior-release votes are retrospective (2026 snapshot restricted to earlier release years); they proxy pre-release prominence imperfectly. RQ03 interaction condition number is high; HC3 helps inference but genre slopes remain unstable under top-5/top-3 or vote-threshold changes.")
    add("- RQ04 negative-age rows (185 rows; 153 movies; 1,151 votes) are excluded rather than imputed. Lens A uses exact small-n permutation p-values for genre trends, so low-cell genres have low power. Lens B cells require >=30 votes and aggregate away within-cell variance.")
    add("- RQ06 zero-fills missing months and conditions on an anchor (24-month cumulative >=10); 3,912 movies have month-1 cumulative <5 and cannot contribute to Delta. T_stab is bounded at 13 by the 12-month window. JS divergence uses base-2 logs.")
    add("- RQ07 logistic coefficients use 1,000-vote IMDb films and year/decade controls; News is dropped from the low model because it has zero low events. Tails are threshold-defined, and small genres have wide Wilson CIs.")
    add("- RQ08 nested R2 differences are associational; 4-df spline collinearity drops two spline columns and one decade dummy as documented. Rare extreme examples are illustrative, not representative.")
    add("- RQ09 primary overall peak is boundary-clipped; broad IMDb and n>=500 peak locations differ. Only Thriller has a significant interior concave peak; ten other concave fits are non-significant and 11 genres are non-concave/convex/linear. Do not generalize an optimum runtime.")
    add("- RQ10 uses raw numVotes among already-rated films (>=100 votes); vote counts accrue over time and popular films are selective. Top-100 lists overlap across genres, so cross-genre counts are not independent.")
    add("- Multiple testing: Holm-Bonferroni adjustments are applied within each RQ family as saved in outputs; raw and adjusted p-values differ in scale. Always report exact n, test statistic, effect size, CI, and adjusted p-value where a family is tested.")
    add("")
    add("## 7. Final checks before submission")
    add("")
    add("- Copy `figures/` and `tables/` into the Overleaf project root, preserving those folder names, or adjust the `\\includegraphics` and `\\input` paths.")
    add("- Ensure the preamble loads `booktabs`, `tabularx`, `array`, and `graphicx`.")
    add("- Confirm no `0.000` p-values appear in the PDF; this pack uses `fmt_p` throughout.")
    add("- Check that every table/figure caption says genres overlap where genre comparisons appear.")
    add("- Keep the article's claims matched to the sensitivity table; in particular, do not headline RQ03 or RQ05 raw multi-genre results without their qualifications.")
    (ASSETS / "paper_writing_pack.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    print("Building tables...")
    build_table1()
    build_table2()
    build_table3()
    build_table4()
    build_table5()
    build_table6()
    print("Building key numbers JSON...")
    build_key_numbers()
    print("Copying figures...")
    copy_figures()
    print("Building writing pack...")
    build_writing_pack()
    print("Done.")


if __name__ == "__main__":
    main()
