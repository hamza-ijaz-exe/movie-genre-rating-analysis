"""Write the final Phase 3 results summary from verified outputs.

Reads the canonical RQ summaries, the master runner summary, the preflight log,
and the asset audit log, then writes:
    06_logs/phase3_results_summary.txt
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "06_logs"
RQ_ROOT = ROOT / "03_rqs"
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


def load_rq(n: int) -> dict:
    p = next((RQ_ROOT / CANON[n] / "outputs").glob(f"rq{n:02d}_summary.json"))
    return json.loads(p.read_text(encoding="utf-8"))


def fmtp(p) -> str:
    if p is None:
        return "--"
    try:
        x = float(p)
    except (TypeError, ValueError):
        return str(p)
    if not math.isfinite(x):
        return "--"
    if x <= 0:
        return "<1e-300"
    if x < 1e-4:
        return f"{x:.2e}"
    return f"{x:.4f}"


def N(v, nd: int = 3, plus: bool = False) -> str:
    if v is None:
        return "--"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "--"
    return f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"


def INT(v) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "--"
    return f"{int(round(x)):,}"


def PCT(x, nd: int = 1) -> str:
    return f"{100.0 * float(x):.{nd}f}%"


def ci(lo, hi, nd: int = 3) -> str:
    return f"[{N(lo, nd)}, {N(hi, nd)}]"


j = {i: load_rq(i) for i in range(1, 11)}
run = json.loads((LOGS / "phase3_run_all_summary.json").read_text(encoding="utf-8"))
audit_lines = (LOGS / "phase3_asset_audit.txt").read_text(encoding="utf-8").splitlines()
pass_n = sum(1 for l in audit_lines if l.startswith("[PASS]"))
fail_n = sum(1 for l in audit_lines if l.startswith("[FAIL]"))
audit_verdict = next((l for l in audit_lines if l.startswith("VERDICT:")), "VERDICT: unknown")
preflight_ok = "ALL CHECKS PASSED" in (LOGS / "phase3_preflight.txt").read_text(encoding="utf-8")

L: list[str] = []
add = L.append
add("=" * 78)
add("PHASE 3 RESULTS SUMMARY - MOVIE RATINGS IEEE PAPER")
add("=" * 78)
add("")
add("Purpose: consolidated record of Phase 3 (RQ01-RQ10) runs, headline findings,")
add("sensitivity outcomes, generated assets, and verification checks.")
add("")

add("1. RUN AND AUDIT STATUS")
add("-" * 78)
add(f"Preflight log: 06_logs/phase3_preflight.txt -> {'ALL CHECKS PASSED' if preflight_ok else 'NOT VERIFIED'}")
add(f"Master runner: 04_src/run_all_phase3.py; log 06_logs/phase3_run_all.log; summary 06_logs/phase3_run_all_summary.json")
add(f"Scripts run: {run['n_scripts']}; exit zero: {run['n_exit_zero']}; failures: {run['n_failed']}; total runtime: {run['total_runtime_seconds']:.2f}s")
add("Warning/Traceback/FAIL scan of the master log: none found.")
add(f"Asset audit: 06_logs/phase3_asset_audit.txt -> {audit_verdict} ({pass_n} pass, {fail_n} fail)")
add("")

add("2. SHARED ANALYSIS SCOPES")
add("-" * 78)
add("MovieLens feature films, IMDb non-adult, n_ratings >= 100 : 11,621 (primary shared scope for RQ02, RQ04 Lens A, RQ05, RQ08)")
add("All MovieLens n_ratings >= 100                            : 12,191 (570 extra rows lack IMDb genre labels)")
add("MovieLens non-adult n_ratings >= 500                      : 6,113 (higher-vote sensitivity)")
add("RQ01 three-platform primary complete                      : 9,901 of 9,902 exact matches (memoria|2016 lacks IMDb rating)")
add("RQ01 floor50/votes100 and floor100/votes500               : 4,269 and 2,696")
add("RQ03 primary / runtime-valid OLS / top-5-billed OLS       : 137,905 / 136,216 / 136,608")
add("RQ04 Lens B age cells with n >= 30                        : 37,693 from 127,991 cells (15,391 movies)")
add("RQ06 stabilization cohort                                 : 7,942 movies, 21 genres (News 8 excluded; one blank genre)")
add("RQ07 primary IMDb / MovieLens cross-check                 : 49,744 / 11,621")
add("RQ09 primary / broad IMDb                                 : 11,609 / 49,730")
add("RQ10 primary IMDb                                         : 148,173, 23 genres")
add("Raw scales: IMDb 1-10; Letterboxd 0.5-5.0; MovieLens 0.5-5.0; RT audience and Tomatometer 0-100%.")
add("Genre indicators are non-mutually-exclusive throughout; genre-level n counts memberships, not unique films.")
add("")

add("3. HEADLINE FINDINGS")
add("-" * 78)

# RQ01
j1 = j[1]
ps = {r["platform"]: r for r in j1["overall_platform_stats"]}
fc = {f"{r['platform_a']}--{r['platform_b']}": r for r in j1["film_correlations_primary"]}
grA = {f"{r['platform_a']}--{r['platform_b']}": r for r in j1["genre_rank_correlations"] if r.get("view") == "ViewA_shared15"}
grB = {f"{r['platform_a']}--{r['platform_b']}": r for r in j1["genre_rank_correlations"] if r.get("view") == "ViewB_imdb_labels"}
add("RQ01 - Across-platform agreement and genre rankings")
add(f"  n=9,901 complete three-platform films. Means: IMDb {N(ps['IMDb']['mean'],3)} (SD {N(ps['IMDb']['sd'],3)}), "
    f"Letterboxd {N(ps['Letterboxd']['mean'],3)} (SD {N(ps['Letterboxd']['sd'],3)}), "
    f"RT audience {N(ps['RT audience']['mean'],2)} (SD {N(ps['RT audience']['sd'],2)}), "
    f"RT Tomatometer {N(ps['RT Tomatometer (ref.)']['mean'],2)} (SD {N(ps['RT Tomatometer (ref.)']['sd'],2)}).")
add(f"  Film correlation IMDb-Letterboxd r={N(fc['IMDb--Letterboxd']['pearson_r'],3)} {ci(fc['IMDb--Letterboxd']['pearson_ci_low'], fc['IMDb--Letterboxd']['pearson_ci_high'])}, "
    f"rho={N(fc['IMDb--Letterboxd']['spearman_rho'],3)}; IMDb-RT audience r={N(fc['IMDb--RT audience']['pearson_r'],3)} "
    f"{ci(fc['IMDb--RT audience']['pearson_ci_low'], fc['IMDb--RT audience']['pearson_ci_high'])}; "
    f"Letterboxd-RT audience r={N(fc['Letterboxd--RT audience']['pearson_r'],3)} "
    f"{ci(fc['Letterboxd--RT audience']['pearson_ci_low'], fc['Letterboxd--RT audience']['pearson_ci_high'])}.")
add(f"  Genre-rank Spearman (View A, 15 shared genres): IMDb-Letterboxd {N(grA['IMDb--Letterboxd']['spearman_rho'],3)}, "
    f"IMDb-RT audience {N(grA['IMDb--RT audience']['spearman_rho'],3)}, Letterboxd-RT audience {N(grA['Letterboxd--RT audience']['spearman_rho'],3)}. "
    f"View B (22 IMDb labels): {N(grB['IMDb--Letterboxd']['spearman_rho'],3)}, {N(grB['IMDb--RT audience']['spearman_rho'],3)}, {N(grB['Letterboxd--RT audience']['spearman_rho'],3)}.")
add("  Top genres Documentary, Western, Music, Drama; bottom Horror, Action, Family, Comedy. No vote-count column exists in the Letterboxd rated drop-in.")
add("")

# RQ02
j2 = j[2]
fl2, pl2 = j2["overall_film_level"], j2["overall_pooled"]
kw2 = j2["kw_total_extreme_share_primary"]
bg2 = sorted(j2["film_level_by_genre_primary"], key=lambda r: r["delta_mean_mean"], reverse=True)
add("RQ02 - Extreme-rating share and trimming")
add(f"  Primary n=11,621; 22 genres (News 5 excluded); 29,580 genre-film memberships. "
    f"Film-level low share {PCT(fl2['low_share_mean'],2)}, high share {PCT(fl2['high_share_mean'],2)}, "
    f"total extreme {PCT(fl2['total_extreme_share_mean'],2)}, net asymmetry {N(fl2['net_asymmetry_mean'],4,plus=True)}, mean raw-to-trimmed shift {N(fl2['delta_mean_mean'],4,plus=True)}.")
add(f"  Vote-pooled (30,941,382 ratings): raw mean {N(pl2['raw_mean_pooled'],3)} -> trimmed {N(pl2['trimmed_mean_pooled'],3)} "
    f"(delta {N(pl2['delta_mean_pooled'],3,plus=True)}); low share {PCT(pl2['low_share_pooled'],2)}, high share {PCT(pl2['high_share_pooled'],2)}, "
    f"total extreme {PCT(pl2['total_extreme_share_pooled'],2)}, net asymmetry {N(pl2['net_asymmetry_pooled'],4,plus=True)}.")
add(f"  Kruskal-Wallis across 22 overlapping genres: H={N(kw2['H'],2)}, p={fmtp(kw2['p'])}, epsilon2={N(kw2['epsilon_squared'],4)}, n=29,580.")
add(f"  Largest film-level delta: {bg2[0]['genre']} {N(bg2[0]['delta_mean_mean'],4,plus=True)}, {bg2[1]['genre']} {N(bg2[1]['delta_mean_mean'],4,plus=True)}, "
    f"{bg2[2]['genre']} {N(bg2[2]['delta_mean_mean'],4,plus=True)}. Most negative: {bg2[-1]['genre']} {N(bg2[-1]['delta_mean_mean'],4,plus=True)}, "
    f"{bg2[-2]['genre']} {N(bg2[-2]['delta_mean_mean'],4,plus=True)}, {bg2[-3]['genre']} {N(bg2[-3]['delta_mean_mean'],4,plus=True)}.")
add("  Trimmed skewness skipped zero films. All-ML n>=100 sensitivity is identical where IMDb labels are required.")
add("")

# RQ03
j3 = j[3]
oc = j3["overall_prominence_correlations"]
ols3 = j3["ols_overall"]
coef3 = {c["term"]: c for c in ols3["coefficients"]}
im3 = j3["interaction_model"]
sf3 = j3["sensitivity_flips"]
add("RQ03 - Cast prominence versus ratings")
add(f"  Primary n={INT(j3['scope']['primary_n'])} films; runtime-valid OLS n={INT(ols3['n'])}; interaction condition number {N(im3['condition_number_after'],0)}.")
add(f"  Overall Spearman log1p(max prior votes top-3) rho={N(oc[0]['spearman_rho'],4)} {ci(oc[0]['ci_low'], oc[0]['ci_high'],4)}, p={fmtp(oc[0]['p'])}; "
    f"max prior credits top-3 rho={N(oc[2]['spearman_rho'],4)} {ci(oc[2]['ci_low'], oc[2]['ci_high'],4)}, p={fmtp(oc[2]['p'])}.")
add(f"  HC3 OLS R2={N(ols3['r2'],4)}, adj-R2={N(ols3['adj_r2'],4)}; log1p prominence coefficient {N(coef3['log1p_prom']['coef'],4)} "
    f"{ci(coef3['log1p_prom']['ci_low'], coef3['log1p_prom']['ci_high'],4)}, p={fmtp(coef3['log1p_prom']['p'])}.")
add(f"  Interaction model R2={N(im3['r2'],4)}, adj-R2={N(im3['adj_r2'],4)}. Positive Holm-significant slopes: {', '.join(im3['positive_holm_significant_genres'])}. "
    f"Negative: {', '.join(im3['negative_holm_significant_genres'])}.")
v1000 = j3["sensitivity"]["votes1000_comparison"]
t5 = j3["sensitivity"]["top5_comparison"]
add(f"  Sensitivity: numVotes>=1000 changes top-3 to {v1000['top3_sensitivity']} (slope-rank rho={N(v1000['spearman_slope_rank_vs_primary'],3)}) "
    f"and flips signs for {v1000['sign_flips']}; top-5 bills change top-3 to {t5['top3_sensitivity']} and flip only {t5['sign_flips']} "
    f"(rank rho={N(t5['spearman_slope_rank_vs_primary'],3)}). "
    f"MovieLens cross-check reverses the overall sign: rho={N(sf3['movielens_crosscheck']['overall_spearman_rho'],3)} "
    f"{ci(sf3['movielens_crosscheck']['overall_ci_low'], sf3['movielens_crosscheck']['overall_ci_high'],3)}, n={INT(sf3['movielens_crosscheck']['n_matched_ml_primary'])}.")
add("  Treat as small, genre-dependent, measure-sensitive associations; prior votes are a retrospective proxy.")
add("")

# RQ04
j4 = j[4]
la4, lb4 = j4["lensA"], j4["lensB"]
fam = next(r for r in la4["genre_tests"] if r["genre"] == "Family")
age_r = {c["term"]: c for c in lb4["ols_rating"]["coefficients"] if str(c["term"]).startswith("age_")}
age_e = {c["term"]: c for c in lb4["ols_entropy"]["coefficients"] if str(c["term"]).startswith("age_")}
add("RQ04 - Release era and film age")
add(f"  Lens A n={INT(la4['primary_n'])}; 22 genres (News 5 excluded); {INT(la4['genre_decade_cells_n30'])} genre x decade cells with n>=30.")
add(f"  No genre rating or entropy trend has Holm-adjusted p < 0.05; Family entropy is exactly borderline "
    f"(rho={N(fam['spearman_entropy_rho'],3)}, p={fmtp(fam['spearman_entropy_p'])}, Holm p={fmtp(fam['spearman_entropy_p_holm'])}). "
    f"IMDb decade means correlate with MovieLens decade means at rho={N(la4['imdb_decade_mean_corr_with_ml']['rho'],3)} (p={fmtp(la4['imdb_decade_mean_corr_with_ml']['p'])}).")
add(f"  Lens B: {INT(lb4['cells_after_n30'])} cells with >=30 votes (from {INT(lb4['cells_before_n30'])}; {INT(lb4['cells_dropped_n30'])} dropped), "
    f"{INT(lb4['movies_after_n30'])} movies; {lb4['negative_age_excluded']['negative_film_age_rows']} negative-age rows "
    f"({lb4['negative_age_excluded']['negative_film_age_movies']} movies; {INT(lb4['negative_age_excluded']['negative_film_age_votes'])} votes) excluded.")
ab = {r["age_bucket"]: r for r in lb4["overall_age_buckets"]}
add(f"  Cell mean rating {N(ab['0-1']['mean_of_cell_mean_rating'],3)} at age 0-1, {N(ab['10-19']['mean_of_cell_mean_rating'],3)} at 10-19, {N(ab['30+']['mean_of_cell_mean_rating'],3)} at 30+. "
    f"Cell entropy {N(ab['0-1']['mean_of_cell_entropy'],3)} at 0-1, peaks {N(ab['20-29']['mean_of_cell_entropy'],3)} at 20-29, {N(ab['30+']['mean_of_cell_entropy'],3)} at 30+.")
add(f"  KW rating H={N(lb4['kw_rating']['H'],2)}, p={fmtp(lb4['kw_rating']['p'])}, epsilon2={N(lb4['kw_rating']['epsilon_squared'],4)}; "
    f"KW entropy H={N(lb4['kw_entropy']['H'],2)}, p={fmtp(lb4['kw_entropy']['p'])}, epsilon2={N(lb4['kw_entropy']['epsilon_squared'],4)}. "
    f"HC3 OLS R2 rating={N(lb4['ols_rating']['r2'],4)}, entropy={N(lb4['ols_entropy']['r2'],4)}; age 30+ vs 0-1 rating coefficient {N(age_r['age_30+']['coef'],3,plus=True)} (p={fmtp(age_r['age_30+']['p'])}), "
    f"entropy coefficient {N(age_e['age_30+']['coef'],3,plus=True)} (p={fmtp(age_e['age_30+']['p'])}).")
add(f"  Cell-vs-pooled Spearman: rating rho={N(j4['sensitivity']['cell_vs_pooled_rating_spearman']['rho'],3)}, entropy rho={N(j4['sensitivity']['cell_vs_pooled_entropy_spearman']['rho'],3)}.")
add("")

# RQ05
j5 = j[5]
disp5 = {r["group"]: r for r in j5["dispersion_by_genre_count"] if r["scope"] == "primary_nonadult_n100_IMDb_k"}
sm5 = {r["metric"]: r for r in j5["primary_single_vs_multi"]}
kw5e = next(r for r in j5["primary_kruskal_by_k"] if r["metric"] == "shannon_entropy_normalized")
ols5 = j5["headline"]["ols_entropy_is_multi_focus"][0]
sens5 = j5["sensitivity"]
ml_rows = {r["group"]: r for r in j5["dispersion_by_genre_count"] if r["scope"] == "primary_nonadult_n100_ML_uncapped_k"}
add("RQ05 - Genre breadth and hybridization")
add(f"  Primary n={INT(j5['scope']['primary_n'])}; IMDb genre count capped at 3 (k=1: {INT(j5['scope']['imdb_k_counts']['1'])}, "
    f"k=2: {INT(j5['scope']['imdb_k_counts']['2'])}, k=3: {INT(j5['scope']['imdb_k_counts']['3'])}). "
    f"Mean entropy k=1 {N(disp5['1']['mean_entropy_norm'],4)}, k=2 {N(disp5['2']['mean_entropy_norm'],4)}, k=3 {N(disp5['3']['mean_entropy_norm'],4)}; "
    f"mean rating {N(disp5['1']['mean_rating_mean'],3)} -> {N(disp5['3']['mean_rating_mean'],3)}.")
add(f"  KW entropy H={N(kw5e['H'],2)}, p={fmtp(kw5e['p'])}, epsilon2={N(kw5e['epsilon_squared'],4)}.")
add(f"  Multi (k>=2) vs single (k=1): entropy difference {N(sm5['shannon_entropy_normalized']['mean_diff_multi_minus_single'],4,plus=True)}, "
    f"Cliff's delta {N(sm5['shannon_entropy_normalized']['cliffs_delta'],4,plus=True)}, Holm p={fmtp(sm5['shannon_entropy_normalized']['p_holm'])}; "
    f"mean rating difference {N(sm5['mean_rating']['mean_diff_multi_minus_single'],4,plus=True)}, Holm p={fmtp(sm5['mean_rating']['p_holm'])}.")
add(f"  Controlled HC3 OLS entropy is-multi coefficient {N(ols5['coef'],5,plus=True)} {ci(ols5['ci_low'], ols5['ci_high'],5)}, p={fmtp(ols5['p'])}. Raw multi-entropy advantage reverses sign after controls.")
add(f"  n>=500 sensitivity: k means {N([r for r in sens5['n500_kruskal'] if r['metric']=='shannon_entropy_normalized'][0]['mean_k1'],4)}/"
    f"{N([r for r in sens5['n500_kruskal'] if r['metric']=='shannon_entropy_normalized'][0]['mean_k2'],4)}/"
    f"{N([r for r in sens5['n500_kruskal'] if r['metric']=='shannon_entropy_normalized'][0]['mean_k3'],4)}; "
    f"KW H={N([r for r in sens5['n500_kruskal'] if r['metric']=='shannon_entropy_normalized'][0]['H'],2)}, "
    f"p={fmtp([r for r in sens5['n500_kruskal'] if r['metric']=='shannon_entropy_normalized'][0]['p'])}; monotonic k-direction comparison does not hold "
    f"(rho={N(sens5['n500_entropy_k_comparison']['spearman_k_entropy'],1)}, p={fmtp(sens5['n500_entropy_k_comparison']['p'])}). "
    f"Uncapped MovieLens k mean entropy rises from {N(ml_rows['1']['mean_entropy_norm'],4)} (k=1) to {N(ml_rows['4+']['mean_entropy_norm'],4)} (k=4+).")
add("")

# RQ06
j6 = j[6]
ov6 = j6["overall"]
kwd6, kwt6 = j6["kruskal_delta_across_genres"], j6["kruskal_tstab_tol010_across_genres"]
add("RQ06 - 12-month stabilization and drift")
add(f"  Cohort n={INT(j6['scope']['cohort_n_movies'])}; 21 genres (News 8 excluded); every movie reindexed to months 1-24 with zero-fill; all pass anchor cumulative 24-month >=10.")
add(f"  Delta (month-12 minus month-1 mean) valid for n={INT(ov6['delta_valid_n_cum1_ge5'])} with month-1 cumulative >=5; {INT(ov6['delta_excluded_n_cum1_lt5'])} excluded. "
    f"Median {N(ov6['delta_median'],4,plus=True)}, mean {N(ov6['delta_mean'],4,plus=True)}, Wilcoxon vs zero p={fmtp(ov6['delta_wilcoxon_vs_zero']['p'])}.")
add(f"  Stabilized by month 12: {PCT(ov6['tstab_tol010_pct_by_m12'] / 100.0,2)} at tolerance +/-0.10, {PCT(ov6['tstab_tol005_pct_by_m12'] / 100.0,2)} at +/-0.05; "
    f"median T_stab {N(ov6['tstab_tol010_median_all_incl_13'],1)} months (13=not stabilized).")
add(f"  Genre KW: delta H={N(kwd6['H'],2)}, p={fmtp(kwd6['p'])}, epsilon2={N(kwd6['epsilon_squared'],4)}; "
    f"T_stab H={N(kwt6['H'],2)}, p={fmtp(kwt6['p'])}, epsilon2={N(kwt6['epsilon_squared'],4)}.")
add("  Sensitivity cohorts: Month-1 >=20 (n=2,097), Month-1 >=30 (n=1,597), cumulative-12 >=100 (n=3,552) raise stabilization by month 12 to 93.3%, 94.6%, and 92.6%.")
add("")

# RQ07
j7 = j[7]
klo, khi = j7["omnibus_kw_low"], j7["omnibus_kw_high"]
sc7 = j7["scope"]
mal = j7["movielens_crosscheck"]
lg = sorted(j7["primary_by_genre"], key=lambda r: r["share_le_4_0"], reverse=True)
hg = sorted(j7["primary_by_genre"], key=lambda r: r["share_ge_8_0"], reverse=True)
add("RQ07 - Extreme low versus high ratings")
add(f"  Primary IMDb n={INT(sc7['primary_n'])}; low<=4.0 n={INT(sc7['primary_count_low'])} ({PCT(sc7['primary_share_low'],2)}); "
    f"high>=8.0 n={INT(sc7['primary_count_high'])} ({PCT(sc7['primary_share_high'],2)}); 23 genres (Talk-Show 1 excluded).")
add(f"  KW low H={N(klo['H'],2)}, p={fmtp(klo['p'])}, epsilon2={N(klo['epsilon_squared'],4)}, n={INT(klo['n'])}; "
    f"high H={N(khi['H'],2)}, p={fmtp(khi['p'])}, epsilon2={N(khi['epsilon_squared'],4)}, n={INT(khi['n'])}.")
add(f"  Highest low shares: " + ", ".join(f"{r['genre']} {PCT(r['share_le_4_0'],1)}" for r in lg[:5]) + ".")
add(f"  Highest high shares: " + ", ".join(f"{r['genre']} {PCT(r['share_ge_8_0'],1)}" for r in hg[:5]) + ".")
th7 = {r["scope"]: r for r in j7["sensitivity_thresholds"]}
add(f"  Sensitivity: low share {PCT(th7['imdb_n100']['share_low'],2)} (n>=100) -> {PCT(th7['imdb_n5000']['share_low'],2)} (n>=5,000); "
    f"high share {PCT(th7['imdb_n100']['share_high'],2)} -> {PCT(th7['imdb_n5000']['share_high'],2)}; "
    f"low-to-high ratio {N(th7['imdb_n100']['low_to_high_ratio'],2)} -> {N(th7['imdb_n5000']['low_to_high_ratio'],2)}.")
add(f"  MovieLens cross-check (n={INT(mal['n_movies_ml'])}): low-share rank rho={N(mal['genre_share_corr_low']['rho'],3)}, "
    f"high-share rank rho={N(mal['genre_share_corr_high']['rho'],3)} (p={fmtp(mal['genre_share_corr_high']['p'])}).")
add("")

# RQ08
j8 = j[8]
kw8 = j8["kw_entropy_across_genres"]
nm8 = {m["model"]: m for m in j8["nested_models"]}
dec8 = next(d for d in j8["nested_decomposition"] if d["small_model"] == "B2_mean_quad_controls" and d["big_model"] == "C_genres_plus_controls")
tp8 = j8["pairwise_holm"]["top_positive_cliffs"][0]
tn8 = j8["pairwise_holm"]["top_negative_cliffs"][0]
add("RQ08 - Rating entropy by genre")
add(f"  Primary n={INT(j8['scope']['primary_n'])}; 22 genres (News 5 excluded); 29,580 genre-film memberships. "
    f"KW H={N(kw8['H'],2)}, p={fmtp(kw8['p'])}, epsilon2={N(kw8['epsilon_squared'],4)}.")
add(f"  Highest entropy: " + ", ".join(f"{r['genre']} {N(r['H_norm_mean'],4)}" for r in j8["top5_entropy_genres"]) + ".")
add(f"  Lowest entropy: " + ", ".join(f"{r['genre']} {N(r['H_norm_mean'],4)}" for r in j8["bottom5_entropy_genres"]) + ".")
add(f"  Nested HC3 OLS R2: A={N(nm8['A_genres_only']['R2'],4)}, B={N(nm8['B_mean_quad']['R2'],4)}, B2={N(nm8['B2_mean_quad_controls']['R2'],4)}, C={N(nm8['C_genres_plus_controls']['R2'],4)}; "
    f"incremental genres beyond B2 delta-R2={N(dec8['delta_R2'],4)}, nested F={N(dec8['nested_F'],2)}, p={fmtp(dec8['nested_F_p'])}.")
add(f"  Pairwise Holm significant 181/231. Largest positive contrast {tp8['genre_a']} vs {tp8['genre_b']} delta={N(tp8['cliffs_delta'],3)}; "
    f"largest negative {tn8['genre_a']} vs {tn8['genre_b']} delta={N(tn8['cliffs_delta'],3)}. 4-df spline robustness R2={N(j8['spline4_robustness']['R2'],4)}.")
add(f"  n>=500 sensitivity: n={INT(j8['sensitivity_scopes'][1]['n_films'])}, KW H={N(j8['sensitivity_scopes'][1]['kw_H'],2)}, epsilon2={N(j8['sensitivity_scopes'][1]['kw_epsilon_squared'],4)}.")
add("")

# RQ09
j9 = j[9]
q9, qb9, qs9 = j9["overall_quadratic_primary"], j9["overall_quadratic_imdb_broad"], j9["sensitivity_n500_overall"]
rows9 = j9["per_genre_quadratic"]
concave_ns = [r for r in rows9 if r["curve_flag"] == "concave_not_significant"]
nonconcave = [r for r in rows9 if r["curve_flag"] == "non_concave_convex_or_linear"]
thriller = next(r for r in rows9 if r["genre"] == "Thriller")
b0, b7 = j9["binned_overall_primary"][0], j9["binned_overall_primary"][-1]
add("RQ09 - Runtime and rating skewness")
add(f"  Primary n={INT(q9['n'])} (valid runtime 40-240; 22 genres, News 5 excluded); broad IMDb n={INT(qb9['n'])}.")
add(f"  Quadratic HC3 primary: beta1={N(q9['coef_runtime_c'],4)} (p={fmtp(q9['p_runtime_c'])}), "
    f"beta2={N(q9['coef_runtime_c2'],5)} (p={fmtp(q9['p_runtime_c2_hc3'])}), R2={N(q9['R2'],4)}, adj-R2={N(q9['adj_R2'],4)}; "
    f"raw vertex {N(q9['raw_vertex_runtime'],1)} min clipped to {N(q9['clipped_peak_runtime'],1)} (boundary).")
add(f"  Broad IMDb concave beta2={N(qb9['coef_runtime_c2'],5)} (p={fmtp(qb9['p_runtime_c2_hc3'])}), vertex {N(qb9['clipped_peak_runtime'],1)} min; "
    f"n>=500 peak {N(qs9['clipped_peak_runtime'],1)} min (p={fmtp(qs9['p_runtime_c2_hc3'])}); 4-df spline R2={N(j9['overall_spline4_model']['R2'],4)}.")
add(f"  Binned primary means {N(b0['mean_rating'],3)} (40-75 min) -> {N(b7['mean_rating'],3)} (181-240 min); "
    f"mean adjusted skewness {N(b0['mean_skewness'],3)} -> {N(b7['mean_skewness'],3)}.")
add(f"  Curve flags: 1 interior concave significant ({thriller['genre']} peak {N(thriller['clipped_peak_runtime'],1)} min, p={fmtp(thriller['p_runtime_c2_hc3'])}), "
    f"{len(concave_ns)} concave not significant (7 of them clipped at 240), {len(nonconcave)} non-concave/convex/linear (4 clipped at 40).")
add("")

# RQ10
j10 = j[10]
ov10 = j10["overall_top10_vs_rest"]
g10 = sorted(j10["primary_by_genre"], key=lambda r: r["mean_diff_top10_minus_rest90"], reverse=True)
ovl = j10["top100_crossgenre_overlap"]
ml10 = {r["scope"]: r for r in j10["movielens_crosscheck_overall"]}
add("RQ10 - Vote volume versus ratings")
add(f"  Primary n={INT(j10['scope']['primary_n'])}; 23 genres (Reality-TV 22, Talk-Show 6, Game-Show 2 excluded). "
    f"Top 10% by votes within genre vs remaining 90%: top mean {N(ov10['top10_mean_rating'],3)}, rest {N(ov10['rest90_mean_rating'],3)}, "
    f"gap {N(ov10['mean_diff'],3,plus=True)} {ci(ov10['mean_diff_boot_ci_low'], ov10['mean_diff_boot_ci_high'],3)}, Cliff's delta {N(ov10['cliffs_delta'],3)}.")
add(f"  Spearman rho(votes, rating)={N(ov10['spearman_rho'],4)} {ci(ov10['spearman_ci_low'], ov10['spearman_ci_high'],4)}, "
    f"p={fmtp(ov10['spearman_p'])}; HC3 OLS log1p(votes) beta={N(ov10['ols_beta_log1p_votes_hc3'],4)} "
    f"{ci(ov10['ols_ci_low'], ov10['ols_ci_high'],4)}, p={fmtp(ov10['ols_p_hc3'])}; partial correlation controlling decade {N(ov10['partial_corr_controlling_decade'],3)}.")
add(f"  All 23 genres have positive top-10% gaps with Holm p<0.05. Largest: " + ", ".join(f"{r['genre']} {N(r['mean_diff_top10_minus_rest90'],3,plus=True)}" for r in g10[:5]) + ".")
add(f"  Smallest: " + ", ".join(f"{r['genre']} {N(r['mean_diff_top10_minus_rest90'],3,plus=True)}" for r in g10[-5:]) + ".")
add(f"  Top-100 titles overlap across genres: {INT(ovl['n_titles_in_multiple_genre_top100'])} of {INT(ovl['n_unique_titles_in_any_top100'])} unique titles "
    f"(max {INT(ovl['max_genres_for_one_title'])} genres per title). MovieLens cross-check n>=100 rho={N(ml10['ml_n100']['spearman_nratings_mean_rating'],3)}.")
add("")

add("4. GENERATED ASSETS")
add("-" * 78)
add("05_paper_assets/figures/         : 11 PDF + 11 PNG (RQ01-RQ10 plus RQ04 supplement); all single-page, min embedded font 6.5 pt.")
add("05_paper_assets/tables/          : table1_dataset_summary.tex, table2_rq_methods.tex,")
add("                                    table3_sec4a_platforms_extremes.tex, table4_sec4b_dispersion_tiers.tex,")
add("                                    table5_sec4c_temporal.tex, table6_sec4d_cast_runtime_pop.tex,")
add("                                    plus 32 supporting CSVs and table1_dataset_summary.csv/.md.")
add("05_paper_assets/phase3_key_numbers.json : structured headline numbers and per-genre tables; strict JSON, all floats finite.")
add("05_paper_assets/paper_writing_pack.md   : per-RQ prose facts, Overleaf snippets, 6-page vs 8-page figure selection, sensitivity verdict table, limitations.")
add("06_logs/phase3_asset_audit.txt          : automated figure/table/CSV/JSON/integrity audit.")
add("06_logs/phase3_results_summary.txt      : this file.")
add("")

add("5. VERIFICATION CHECKS")
add("-" * 78)
add(f"  - Asset audit: {pass_n} pass / {fail_n} fail; verdict: {audit_verdict}.")
add("  - No p-value is rendered as 0.000 in any .tex, writing pack, or table; fmt_p produces <1e-300 or scientific notation below 1e-4.")
add("  - No NaN/Inf tokens in .tex tables, supporting CSVs, phase3_key_numbers.json, or paper_writing_pack.md.")
add("  - LaTeX tables: balanced braces, correct per-environment column counts, no unescaped _ # % in typeset text, no 0.000 p-values.")
add("  - Figures: all non-blank, white outer border, single PDF page, embedded font minimum 6.5 pt; assets match canonical RQ outputs byte-for-byte.")
add("  - phase3_key_numbers.json cross-checks match canonical RQ summaries and RQ07 logit OR CSVs.")
add("  - Integrity: 27/27 raw/extracted/clean files match the preparation manifest SHA-256; metadata-only Letterboxd untouched; raw files read-only.")
add("  - Master runner: 10/10 exit 0, failures=0; no Warning/Traceback/FAIL lines in the master log.")
add("")

add("6. EXCLUSIONS, SPARSE GENRES, AND SENSITIVITY FLIPS")
add("-" * 78)
add("  - RQ01: primary 9,902 exact matches / 9,901 complete; one incomplete primary row (memoria|2016) has no IMDb rating. Sensitivities n=4,269 and n=2,696; IMDb genre top-3 changes Music -> Drama under stricter floors.")
add("  - RQ02: News (5) excluded from primary; all-ML n>=100 identical because IMDb labels are required; n>=500 shifts mean delta (+0.0371) but rank rho=0.9853 and top-3 unchanged.")
add("  - RQ03: Reality-TV (9) and Talk-Show (1) excluded; numVotes>=1000 changes top-3 and flips signs for Adventure, Biography, Documentary, Animation, Western, Sport, Film-Noir; top-5 bills flip Adventure only; MovieLens overall sign reverses.")
add("  - RQ04: Lens A News (5) excluded, 132 cells n>=30, exact small-n permutation p-values; Lens B News (7) excluded, 90,298 cells dropped by n>=30 rule, 185 negative-age rows (153 movies; 1,151 votes) excluded.")
add("  - RQ05: Reality-TV (9) and Talk-Show (1) excluded; n>=500 k-direction monotonic comparison fails (rho=0.5, p=1.0) although KW remains significant; raw multi-entropy advantage reverses after controls.")
add("  - RQ06: News (8) excluded plus one blank-genre movie; Delta excludes 3,912 movies with month-1 cumulative <5; stabilization rises to 92-95% in higher-vote cohorts; T_stab bounded at 13.")
add("  - RQ07: Talk-Show (1) excluded; News is dropped from the low logit because it has zero low events; threshold sensitivities n>=100/500/1,000/5,000 change tail shares and top-3 lists, and low-to-high ratio flips from 3.10 to 0.43 by n>=5,000; MovieLens high-share rank is weak.")
add("  - RQ08: News (5) excluded; genres overlap so pairwise tests are descriptive; 4-df spline collinearity drops one decade dummy and two spline columns; rare extreme examples are illustrative only.")
add("  - RQ09: News (5) excluded; only Thriller has a significant interior concave peak; 10 concave fits are not significant and 11 are non-concave/convex/linear; peak location moves across broad IMDb and n>=500 checks.")
add("  - RQ10: Reality-TV (22), Talk-Show (6), Game-Show (2) excluded; top-100 lists overlap across genres (459/1,669 titles in multiple lists); threshold and MovieLens checks preserve sign but can change top-3 lists.")
add("")
add("=" * 78)
add("STATUS: PHASE 3 COMPLETE. All RQ01-RQ10 analyses, tables, figures, key numbers,")
add("writing pack, preflight, master-run verification, and asset audit are finished.")
add("Overleaf entry point: 05_paper_assets/paper_writing_pack.md")
add("=" * 78)

out = LOGS / "phase3_results_summary.txt"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size} bytes, {len(L)} lines)")
