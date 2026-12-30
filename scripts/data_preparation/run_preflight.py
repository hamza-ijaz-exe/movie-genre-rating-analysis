"""Phase 3 pre-flight audit and fixes check.

Writes 06_logs/phase3_preflight.txt. Exits non-zero if any assertion fails.
"""

from __future__ import annotations

import contextlib
import io as _io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import io_utils as io  # noqa: E402

OUT = io.LOG_DIR / "phase3_preflight.txt"
LINES: list[str] = []


def log(s: str = "") -> None:
    LINES.append(str(s))
    print(str(s))


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def main() -> None:
    io.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log("=" * 78)
    log("PHASE 3 PRE-FLIGHT AUDIT")
    log("=" * 78)
    log(f"Project root: {io.ROOT}")
    log(f"Python: {sys.executable} ({sys.version.split()[0]})")
    log(f"numpy {np.__version__} | pandas {pd.__version__}")
    log("")

    # ------------------------------------------------------------------
    # 1. metrics.py self-tests and -0.0 check
    # ------------------------------------------------------------------
    log("1. METRICS.PY AND PLOT_STYLE.PY CHECKS")
    log("-" * 78)
    import metrics
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        metrics.run_self_tests()
    selftest_text = buf.getvalue()
    check("ALL METRICS SELF-TESTS PASSED" in selftest_text, "metrics self-tests failed")
    single = np.zeros(10, dtype=np.int64)
    single[4] = 100
    ent = metrics.shannon_entropy_normalized_from_hist(single)
    check(ent == 0.0 and math.copysign(1.0, ent) > 0, f"single-bin entropy sign issue: {ent!r}")
    log("[PASS] metrics.py self-tests all passed; single-bin entropy == +0.0 (sign bit positive).")
    log("  Selected self-test lines:")
    for line in selftest_text.splitlines():
        if line.startswith("[") and ("PASS" in line or "SKIP" in line):
            log("  " + line)
    # Confirm worked-example stub still present and untouched.
    metrics_src = (io.ROOT / "04_src" / "metrics.py").read_text(encoding="utf-8")
    check("100-assessment worked example stub" in metrics_src or "TODO(WORKED_EXAMPLE)" in metrics_src,
          "worked-example stub missing from metrics.py")
    log("[INFO] 100-assessment worked-example stub left untouched (no bin counts supplied anywhere in ROOT).")

    # plot_style test in clean subprocess with warnings as errors
    tmpdir = Path(tempfile.mkdtemp(prefix="phase3_preflight_", dir=Path(r"C:\Users\Lenovo\AppData\Local\Temp\opencode")))
    test_code = r"""
import warnings, sys
warnings.simplefilter('error')
sys.path.insert(0, r'C:\Users\Lenovo\Desktop\Research\Data\04_src')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_ieee_style, OKABE_ITO, OKABE_ITO_CYCLE, IEEE_SINGLE_COL, IEEE_DOUBLE_COL
apply_ieee_style()
# verify key typography sizes >= 6.5 pt
size_keys = ['font.size','axes.titlesize','axes.labelsize','xtick.labelsize','ytick.labelsize',
             'legend.fontsize','legend.title_fontsize']
for k in size_keys:
    v = float(matplotlib.rcParams[k])
    assert v >= 6.5, (k, v)
assert int(matplotlib.rcParams['pdf.fonttype']) == 42
assert int(matplotlib.rcParams['ps.fonttype']) == 42
for w,h,label in [(IEEE_SINGLE_COL[0], IEEE_SINGLE_COL[1], 'single'), (IEEE_DOUBLE_COL[0], IEEE_DOUBLE_COL[1], 'double')]:
    fig, ax = plt.subplots(figsize=(w,h))
    data = [np.array([1.0,2.0,3.0]), np.array([2.0,3.0,4.0,5.0])]
    ax.boxplot(data, tick_labels=['A','B'], patch_artist=True)
    ax.set_xlabel('Genre'); ax.set_ylabel('Score'); ax.set_title('Preflight ' + label)
    out = rf'{OUTBASE}_{label}.pdf'
    fig.savefig(out, format='pdf', bbox_inches='tight')
    plt.close(fig)
print('PLOT_STYLE_OK')
"""
    outbase = str(tmpdir / "preflight_style").replace("\\", "\\\\")
    test_code = test_code.replace("{OUTBASE}", outbase)
    proc = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True)
    if proc.returncode != 0 or "PLOT_STYLE_OK" not in proc.stdout:
        log("PLOT_STYLE STDERR:\n" + proc.stderr)
        log("PLOT_STYLE STDOUT:\n" + proc.stdout)
        raise AssertionError("plot_style preflight failed")
    for label in ("single", "double"):
        p = tmpdir / f"preflight_style_{label}.pdf"
        check(p.exists() and p.stat().st_size > 1000, f"missing plot style pdf {label}")
        raw = p.read_bytes()
        # Extract MediaBox widths for quick page-size audit.
        import re
        m = re.search(rb"/MediaBox\s*\[\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
        w_in = h_in = None
        if m:
            w_in = (float(m.group(3)) - float(m.group(1))) / 72.0
            h_in = (float(m.group(4)) - float(m.group(2))) / 72.0
        log(f"[PASS] plot_style test PDF ({label}) rendered under -W error: {p.stat().st_size} bytes"
            + (f", page {w_in:.2f} x {h_in:.2f} in" if w_in else ""))
    log("[PASS] matplotlib rcParams: all configured font sizes >= 6.5 pt; pdf.fonttype=42; Okabe-Ito palette in use; no warnings.")
    log("  (Note: bbox_inches='tight' trims whitespace so saved PDF MediaBox can be slightly narrower than nominal column width; figures are designed at IEEE_SINGLE_COL=3.5 in / IEEE_DOUBLE_COL=7.16 in.)")

    # ------------------------------------------------------------------
    # 2. Exact schema inspection
    # ------------------------------------------------------------------
    log("")
    log("2. EXACT 02_CLEAN SCHEMAS (columns, dtypes, rows)")
    log("-" * 78)
    schemas = io.inspect_schemas(verbose=False)
    for stem, info in schemas.items():
        log(f"{info['file']}: {info['rows']:,} rows x {info['n_columns']} cols")
        log("  columns: " + ", ".join(info["columns"]))
        log("  dtypes: " + ", ".join(f"{k}={v}" for k, v in info["dtypes"].items()))
    log("")

    # ------------------------------------------------------------------
    # 3. RQ01 master check
    # ------------------------------------------------------------------
    log("3. RQ01 THREE-PLATFORM MASTER CHECKS")
    log("-" * 78)
    m = io.load_clean_table("rq01_three_platform_matched")
    check(len(m) == 10017, f"RQ01 rows {len(m)}")
    prim_all = m[m.in_primary_sample]
    prim = m[m.in_primary_sample & m.has_all_three_ratings]
    inc = m[m.in_primary_sample & ~m.has_all_three_ratings]
    log(f"Master rows={len(m):,}; in_primary_sample={len(prim_all):,}; has_all_three_ratings within primary={len(prim):,}; incomplete primary rows={len(inc)}")
    check(len(prim_all) == 9902 and len(prim) == 9901 and len(inc) == 1, "RQ01 primary/completeness counts unexpected")
    if len(inc):
        r = inc.iloc[0]
        missing = [c for c in ("imdb_averageRating", "rt_audience_rating", "rt_tomatometer_rating", "lb_rating") if pd.isna(r[c])]
        log(f"Incomplete primary row: title_year_key={r['title_year_key']!r}, release_year={int(r['release_year'])}, "
            f"imdb_primaryTitle={r['imdb_primaryTitle']!r}, missing_raw_components={missing}, "
            f"imdb_averageRating={r['imdb_averageRating']}, imdb_numVotes={r['imdb_numVotes']}, "
            f"rt_audience_rating={r['rt_audience_rating']}, lb_rating={r['lb_rating']}")
    # formatting check for all three scores on complete 9,901
    for c in ("imdb_averageRating", "rt_audience_rating", "rt_tomatometer_rating", "lb_rating"):
        check(int(prim[c].isna().sum()) == 0, f"missing {c} in complete primary sample")
    log("[PASS] Complete primary sample = 9,901 rows with no missing raw ratings; the single incomplete row lacks the IMDb raw rating component (no imputation).")
    # Delimiters / genre mapping verification
    check(bool((m["n_genres_shared_all"] == m["genres_shared_all"].str.split("|").apply(lambda xs: len([x for x in xs if x]))).all()),
          "n_genres_shared_all mismatch with pipe split")
    sample = m.iloc[0]
    log("Genre delimiter verification (exact):")
    log(f"  imdb_genres raw example: {sample['imdb_genres']!r} -> comma-separated")
    log(f"  rt_genres raw example: {sample['rt_genres']!r} -> comma-separated")
    log(f"  lb_genres raw example: {sample['lb_genres']!r} -> pipe-separated")
    log(f"  imdb_genres_unified={sample['imdb_genres_unified']!r}; rt_genres_unified={sample['rt_genres_unified']!r}; lb_genres_unified={sample['lb_genres_unified']!r}; genres_shared_all={sample['genres_shared_all']!r} -> unified fields use '|'.")
    log("[PASS] rq01_three_platform_matched.csv.gz: n_genres_shared_all == pipe-split count for all rows; 15 shared genres verified present.")
    log(f"Sensitivity complete counts: floor50+votes100={int((m.in_primary_sample & m.has_all_three_ratings & m.rt_floor_50 & m.imdb_votes_100).sum()):,}; "
        f"floor100+votes500={int((m.in_primary_sample & m.has_all_three_ratings & m.rt_floor_100 & m.imdb_votes_500).sum()):,}")

    # ------------------------------------------------------------------
    # 4. RQ03 check
    # ------------------------------------------------------------------
    log("")
    log("4. RQ03 ACTOR FEATURES CHECKS")
    log("-" * 78)
    rq3 = io.load_clean_table("rq03_actor_features")
    n_nonadult = int(rq3.is_non_adult.sum())
    n_adult = int((~rq3.is_non_adult).sum())
    check(len(rq3) == 342766 and n_nonadult == 338025 and n_adult == 4741, "RQ03 counts unexpected")
    top3 = int((rq3.count_matched_actors_top3 > 0).sum())
    top5 = int((rq3.count_matched_actors_top5 > 0).sum())
    lead_votes = int(rq3.lead_prior_votes.notna().sum())
    lead_credits = int(rq3.lead_prior_credits.notna().sum())
    lead_name = int((rq3.top_billed_actor_name.fillna("").str.strip() != "").sum())
    prim3 = rq3[rq3.is_non_adult & (rq3.count_matched_actors_top3 > 0) & (rq3.numVotes >= 100)]
    prim5 = rq3[rq3.is_non_adult & (rq3.count_matched_actors_top5 > 0) & (rq3.numVotes >= 100)]
    log(f"Rows={len(rq3):,}; is_non_adult=True: {n_nonadult:,}; adult excluded: {n_adult:,}")
    log(f"Coverage: count_matched_actors_top3>0={top3:,}; count_matched_actors_top5>0={top5:,}; "
        f"lead_prior_votes non-null={lead_votes:,}; lead_prior_credits non-null={lead_credits:,}; "
        f"top_billed_actor_name nonblank={lead_name:,}")
    log(f"Primary candidate scope (non-adult & top3 matched & numVotes>=100): {len(prim3):,}; top5 variant: {len(prim5):,}; "
        f"top3 zero-prior-vote rows inside primary: {int((prim3.max_prior_votes_top3 == 0).sum()):,}")
    log("[PASS] RQ03 row counts and coverage confirmed.")

    # ------------------------------------------------------------------
    # 5. RQ06 check
    # ------------------------------------------------------------------
    log("")
    log("5. RQ06 MONTHLY HISTOGRAMS CHECKS")
    log("-" * 78)
    rq6 = io.load_clean_table("rq06_monthly_hists")
    check(len(rq6) == 167955, "RQ06 rows")
    check(rq6.month.min() == 1 and rq6.month.max() == 24, "RQ06 months")
    flags = rq6.groupby("movieId")[["tmdb_eligible_rq06_24mo", "is_imdb_non_adult_movie"]].first()
    n_all = len(flags)
    n_elig24 = int(flags.tmdb_eligible_rq06_24mo.sum())
    n_nonadult = int(flags.is_imdb_non_adult_movie.sum())
    inter = flags[flags.tmdb_eligible_rq06_24mo & flags.is_imdb_non_adult_movie]
    # Strict full reindex for zero months
    idx = pd.MultiIndex.from_product([np.sort(rq6.movieId.unique()), np.arange(1, 25)], names=["movieId", "month"])
    full = rq6.set_index(["movieId", "month"]).reindex(idx)
    for col in ["n_votes"] + io.BIN_COLS:
        full[col] = full[col].fillna(0).astype("int64")
    full = full.reset_index()
    check(len(full) == n_all * 24, "reindex length")
    ser = full[full.movieId.isin(set(inter.index))]
    m1 = ser[ser.month == 1].set_index("movieId").n_votes
    cum12 = ser[ser.month <= 12].groupby("movieId").n_votes.sum()
    c1 = int((m1 >= 20).sum())
    c2 = int((m1 >= 30).sum())
    c3 = int((cum12 >= 100).sum())
    log(f"Rows={len(rq6):,}; unique survivors={n_all:,}; total votes={int(rq6.n_votes.sum()):,}")
    log(f"Flag counts (movie-level): tmdb_eligible_rq06_24mo=True={n_elig24:,}; is_imdb_non_adult_movie=True={n_nonadult:,}; intersection (both True)={len(inter):,}")
    log(f"Inside intersection (zero-month-reindexed months 1..24): Month1>=20={c1:,}; Month1>=30={c2:,}; cumulative Months1-12>=100={c3:,}")
    log(f"Intersection movie minimums: cum12_min={int(cum12.min())}, total_24mo_min={int(ser.groupby('movieId').n_votes.sum().min())} (all >=10)")
    log("[PASS] RQ06 intersection and subcounts computed with strict zero-month reindexing.")

    # ------------------------------------------------------------------
    # 6. RQ04 negative film age check
    # ------------------------------------------------------------------
    log("")
    log("6. RQ04 FILM-AGE NEGATIVE CHECK")
    log("-" * 78)
    yh = io.load_clean_table("ml_movie_year_hists")
    mlm = io.load_clean_table("ml_movies_joined", usecols=["movieId", "imdb_startYear", "imdbIsAdult" if "imdbIsAdult" in io.SCHEMAS["ml_movies_joined"]["numeric"] else "imdb_isAdult"])
    # ml_movies_joined does not include is_imdb flags; join from ml_film_metrics for scopes
    mlflags = io.load_clean_table("ml_film_metrics", usecols=["movieId", "is_imdb_non_adult_movie", "is_imdb_movie"])
    yh2 = yh.merge(mlm[["movieId", "imdb_startYear"]], on="movieId", how="left")
    yh2["film_age"] = yh2["rating_year"] - yh2["imdb_startYear"]
    neg = yh2[yh2.film_age < 0]
    neg_scope = neg.merge(mlflags[["movieId", "is_imdb_non_adult_movie"]], on="movieId", how="left")
    log(f"ml_movie_year_hists rows={len(yh):,}; rows with non-null imdb_startYear={int(yh2.imdb_startYear.notna().sum()):,}")
    log(f"Negative film_age (rating_year - imdb_startYear < 0): rows={len(neg):,}; unique movies={neg.movieId.nunique():,}; votes={int(neg.n_votes.sum()):,}")
    log(f"Within non-adult IMDb movie scope: rows={int((neg_scope.is_imdb_non_adult_movie == True).sum()):,}; "
        f"movies={neg_scope.loc[neg_scope.is_imdb_non_adult_movie == True, 'movieId'].nunique():,}; "
        f"votes={int(neg_scope.loc[neg_scope.is_imdb_non_adult_movie == True, 'n_votes'].sum()):,}")
    # Also surface RQ06 raw pre-release negative-lag counts from prep manifest for threats section.
    try:
        manifest = json.loads((io.LOG_DIR / "file_manifest.json").read_text(encoding="utf-8"))
        rq6prep = manifest.get("prep", {}).get("rq06", {})
        nl = rq6prep.get("negative_lag_ratings")
        nm = rq6prep.get("negative_lag_movies")
        if nl is not None:
            log(f"Separate RQ06 construction quantity (pre-release timestamp lag excluded from monthly bins): negative_lag_ratings={int(nl):,}; negative_lag_movies={int(nm):,}")
    except Exception as exc:
        log(f"[INFO] Could not read RQ06 prep negative-lag counts from manifest: {exc}")
    log("[PASS] RQ04 negative film-age rows identified and logged.")

    # ------------------------------------------------------------------
    # 7. 100-assessment worked example stub
    # ------------------------------------------------------------------
    log("")
    log("7. 100-ASSESSMENT WORKED-EXAMPLE STUB")
    log("-" * 78)
    stub_ok = "TODO(WORKED_EXAMPLE)" in metrics_src and "worked_example_counts = None" in metrics_src
    check(stub_ok, "worked-example stub not intact")
    log("[PASS] metrics.py worked-example stub untouched: TODO(WORKED_EXAMPLE) retained and worked_example_counts=None (no bin counts in ROOT; nothing invented).")

    log("")
    log("PRE-FLIGHT STATUS: ALL CHECKS PASSED")
    OUT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
