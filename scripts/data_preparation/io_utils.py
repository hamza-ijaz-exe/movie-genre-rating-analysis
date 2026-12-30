"""Shared I/O, schema, genre, statistics, and formatting helpers for Phase 3.

All clean inputs live in ROOT/02_clean as gzip-compressed CSV (no Parquet).
String columns are read with keep_default_na=False and kept as literal strings
(so titles such as "None", "NA", "N/A" are never converted to nulls).
Only explicitly declared numeric columns have blank strings converted to NaN.
Only explicitly declared boolean flag columns are parsed as booleans.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "02_clean"
LOG_DIR = ROOT / "06_logs"
PAPER_DIR = ROOT / "05_paper_assets"
SEED = 20261229


# ---------------------------------------------------------------------------
# Explicit schemas (verified by inspecting exact headers/dtypes before Phase 3)
# ---------------------------------------------------------------------------
SCHEMAS: Dict[str, Dict[str, List[str]]] = {
    "imdb_movies": {
        "numeric": ["isAdult", "startYear", "runtimeMinutes", "averageRating", "numVotes"],
        "bool": ["is_non_adult", "has_valid_year", "has_genres", "valid_runtime_40_240"],
        "date": [],
    },
    "ml_film_metrics": {
        "numeric": [
            "movieId", "n_ratings",
            "bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
            "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0",
            "mean_rating", "std_rating", "skewness_adj_fp", "low_share", "high_share",
            "total_extreme_share", "trimmed_mean", "trimmed_std", "trimmed_skewness",
            "gini_simpson_unrescaled", "shannon_entropy_normalized", "median_rating",
            "min_timestamp_epoch", "max_timestamp_epoch", "ml_release_year", "imdbId",
            "tmdbId", "imdb_startYear", "imdb_runtimeMinutes", "imdb_isAdult",
            "imdb_averageRating", "imdb_numVotes", "ml_genre_count", "imdb_genre_count",
        ],
        "bool": [
            "tmdb_eligible_rq06_12mo", "tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021",
            "ml_is_single_genre", "imdb_is_single_genre", "is_imdb_movie",
            "is_imdb_non_adult_movie", "imdb_valid_runtime_40_240",
        ],
        "date": ["tmdb_release_date"],
    },
    "ml_movie_year_hists": {
        "numeric": [
            "movieId", "rating_year", "n_votes",
            "bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
            "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0",
        ],
        "bool": [],
        "date": [],
    },
    "ml_movies_joined": {
        "numeric": [
            "movieId", "ml_release_year", "imdbId", "tmdbId", "imdb_startYear",
            "imdb_runtimeMinutes", "imdb_isAdult", "imdb_averageRating", "imdb_numVotes",
            "ml_genre_count", "imdb_genre_count",
        ],
        "bool": [
            "tmdb_eligible_rq06_12mo", "tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021",
            "ml_is_single_genre", "imdb_is_single_genre",
        ],
        "date": ["tmdb_release_date"],
    },
    "rq01_letterboxd_clean": {
        "numeric": ["id", "date", "minute", "rating", "release_year", "lb_key_count", "genre_count"],
        "bool": [
            "lb_key_unique", "lb_key_duplicate_collision", "cutoff_le_2019",
            "valid_runtime_40_240", "is_single_genre",
        ],
        "date": [],
    },
    "rq01_rt_clean": {
        "numeric": [
            "runtime", "tomatometer_rating", "tomatometer_count", "audience_rating",
            "audience_count", "tomatometer_top_critics_count", "tomatometer_fresh_critics_count",
            "tomatometer_rotten_critics_count", "release_year", "rt_key_count",
        ],
        "bool": [
            "rt_key_unique", "rt_key_duplicate_collision", "cutoff_le_2019",
            "audience_count_ge_5", "audience_count_ge_50", "audience_count_ge_100",
            "audience_count_ge_500", "tomatometer_count_ge_5", "tomatometer_count_ge_10",
            "tomatometer_count_ge_20",
        ],
        "date": ["original_release_date", "streaming_release_date"],
    },
    "rq01_three_platform_matched": {
        "numeric": [
            "release_year", "imdb_startYear", "imdb_runtimeMinutes", "imdb_averageRating",
            "imdb_numVotes", "imdb_isAdult", "imdb_norm01", "rt_runtime", "rt_audience_rating",
            "rt_audience_count", "rt_tomatometer_rating", "rt_tomatometer_count",
            "rt_aud_norm01", "lb_id", "lb_date", "lb_minute", "lb_rating", "lb_genre_count",
            "lb_norm01", "n_genres_shared_all", "imdb_key_count", "imdb_nonadult_key_count",
        ],
        "bool": [
            "imdb_valid_runtime_40_240", "lb_is_single_genre", "is_imdb_non_adult",
            "cutoff_le_2019", "rt_floor_5", "rt_floor_50", "rt_floor_100",
            "imdb_votes_100", "imdb_votes_500", "imdb_votes_1000",
            "has_all_three_ratings", "in_primary_sample",
        ],
        "date": ["rt_original_release_date"],
    },
    "rq03_actor_credits": {
        "numeric": ["ordering", "startYear", "prior_credits", "prior_votes", "prior_weighted_avg_rating"],
        "bool": [],
        "date": [],
    },
    "rq03_actor_features": {
        "numeric": [
            "startYear", "numVotes", "averageRating", "count_matched_actors_top3",
            "max_prior_votes_top3", "mean_prior_votes_top3", "max_prior_credits_top3",
            "mean_prior_credits_top3", "count_matched_actors_top5", "max_prior_votes_top5",
            "mean_prior_votes_top5", "max_prior_credits_top5", "mean_prior_credits_top5",
            "lead_prior_credits", "lead_prior_votes", "lead_prior_weighted_avg_rating",
            "isAdult",
        ],
        "bool": ["is_non_adult", "valid_runtime_40_240"],
        "date": [],
    },
    "rq06_monthly_hists": {
        "numeric": [
            "movieId", "month", "n_votes",
            "bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
            "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0",
        ],
        "bool": [
            "tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021",
            "is_imdb_movie", "is_imdb_non_adult_movie",
        ],
        "date": [],
    },
    "tmdb_release_dates": {
        "numeric": ["id", "runtime", "vote_count", "vote_average"],
        "bool": ["adult", "eligible_rq06_12mo", "eligible_rq06_24mo", "is_modern_1996_2021"],
        "date": ["release_date"],
    },
}

BIN_COLS = ["bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
            "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0"]


def clean_name(name: str) -> str:
    """Accept either table stem or filename."""
    n = str(name)
    if n.endswith(".csv.gz"):
        n = n[:-7]
    return n


def _parse_bool_series(s: pd.Series) -> pd.Series:
    """Parse explicit boolean columns; blank/unknown treated as False."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(bool)
    low = s.fillna("").astype(str).str.strip().str.lower()
    return low.isin(["true", "1", "t", "yes"]).astype(bool)


def load_clean_table(name: str, usecols: Sequence[str] | None = None) -> pd.DataFrame:
    """Safely load a 02_clean table with explicit schema conversion.

    Strings are read literally (keep_default_na=False); only numeric/date
    columns have blank strings mapped to NaN. Boolean flags are parsed from
    True/False with blanks -> False. Raises on unknown clean table.
    """
    stem = clean_name(name)
    if stem not in SCHEMAS:
        raise KeyError(f"Unknown clean table {name!r}; known: {sorted(SCHEMAS)}")
    p = CLEAN_DIR / f"{stem}.csv.gz"
    if not p.exists():
        raise FileNotFoundError(p)
    schema = SCHEMAS[stem]
    requested = list(usecols) if usecols is not None else None
    df = pd.read_csv(
        p,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        usecols=requested,
    )
    for col in schema["numeric"]:
        if col in df.columns:
            vals = df[col].replace("", np.nan)
            df[col] = pd.to_numeric(vals, errors="coerce")
    for col in schema["bool"]:
        if col in df.columns:
            df[col] = _parse_bool_series(df[col])
    for col in schema["date"]:
        if col in df.columns and col in df.columns:
            # Keep date columns as nullable datetime only if the column is
            # explicitly a date column; blank becomes NaT.
            conv = pd.to_datetime(df[col].replace("", np.nan), errors="coerce")
            df[col] = conv
    return df


def inspect_schemas(verbose: bool = True) -> Dict[str, Dict[str, Any]]:
    """Load every 02_clean CSV.GZ and return + print columns, dtypes, rows."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in sorted(CLEAN_DIR.glob("*.csv.gz")):
        stem = clean_name(p.name)
        df = load_clean_table(stem)
        info = {
            "file": p.name,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "n_columns": int(df.shape[1]),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        }
        out[stem] = info
        if verbose:
            print(f"\n=== {p.name}: {info['rows']:,} rows x {info['n_columns']} cols ===")
            print("columns:", info["columns"])
            print("dtypes:", info["dtypes"])
    return out


# ---------------------------------------------------------------------------
# Genre parsing
# ---------------------------------------------------------------------------
def parse_genres(
    series: pd.Series,
    sep: str = "|",
    min_count: int = 30,
    prefix: str = "",
    return_info: bool = False,
):
    """Return binary genre indicator DataFrame for genres with >= min_count films.

    Delimiter must match the table: IMDb raw genres use ','; MovieLens raw
    genres and all unified/Letterboxd/RQ01 shared genre fields use '|'.
    Sparse genres (< min_count) are excluded and logged (never silently).
    """
    s = series.fillna("").astype(str).str.strip()
    # Normalise optional surrounding whitespace around the delimiter.
    if sep == "|":
        s = s.str.replace(r"\s*\|\s*", "|", regex=True)
    elif sep == ",":
        s = s.str.replace(r"\s*,\s*", ",", regex=True)
    else:
        s = s.str.replace(r"\s*" + re.escape(sep) + r"\s*", sep, regex=True)
    dummies = s.str.get_dummies(sep=sep)
    # Drop empty-string dummy column if present.
    if "" in dummies.columns:
        dummies = dummies.drop(columns=[""])
    counts = dummies.sum(axis=0).astype(int).sort_values(ascending=False)
    keep = counts[counts >= min_count]
    excluded = {str(k): int(v) for k, v in counts[counts < min_count].items()}
    out = dummies[list(keep.index)].astype(np.int8)
    if prefix:
        out.columns = [f"{prefix}{c}" for c in out.columns]
    out.columns.name = None
    out.index = series.index
    if return_info:
        info = {
            "delimiter": sep,
            "min_count": int(min_count),
            "n_genres_total": int(len(counts)),
            "n_genres_included": int(len(keep)),
            "included_counts": {str(k): int(v) for k, v in keep.items()},
            "excluded_sparse": excluded,
        }
        return out, info
    return out


# ---------------------------------------------------------------------------
# Multiple testing, effect sizes
# ---------------------------------------------------------------------------
def holm_bonferroni(pvals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as input; NaN preserved)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite_idx = np.where(np.isfinite(p))[0]
    m = len(finite_idx)
    if m == 0:
        return out
    order = finite_idx[np.argsort(p[finite_idx], kind="mergesort")]
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[rank] = min(1.0, running)
    out[order] = adj
    return out


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta = P(X>Y)-P(X<Y) in [-1,1], from Mann-Whitney U for X."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    try:
        u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    except ValueError:
        return float("nan")
    return float((2.0 * u) / (len(a) * len(b)) - 1.0)


def rank_biserial_from_u(u: float, n1: int, n2: int) -> float:
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    return float((2.0 * u) / (n1 * n2) - 1.0)


def matched_rank_biserial(diff: Sequence[float]) -> float:
    """Matched-pairs rank-biserial r = (W+ - W-)/(W+ + W-)."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total > 0 else float("nan")


def epsilon_squared_kw(h: float, n: int, k: int) -> float:
    """Kruskal-Wallis epsilon^2 = (H - k + 1)/(n - k), clipped to [0,1]."""
    if n <= k or k < 2 or not np.isfinite(h):
        return float("nan")
    return float(np.clip((h - k + 1.0) / (n - k), 0.0, 1.0))


def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Analytic Fisher-z 95% CI for a correlation (clipped to [-1,1])."""
    if not np.isfinite(r) or n <= 3:
        return (float("nan"), float("nan"))
    r_c = float(np.clip(r, -0.999999, 0.999999))
    z = np.arctanh(r_c)
    se = 1.0 / math.sqrt(n - 3)
    zcrit = stats.norm.ppf(1.0 - alpha / 2.0)
    return (float(np.tanh(z - zcrit * se)), float(np.tanh(z + zcrit * se)))


def wilson_ci(k: float, n: float, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    if lo < 1e-15:
        lo = 0.0
    if hi > 1.0 - 1e-15:
        hi = 1.0
    return (float(lo), float(hi))


# ---------------------------------------------------------------------------
# Vectorized bootstrap helpers (numpy arrays; fixed seed)
# ---------------------------------------------------------------------------
def _as_1d_finite(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def bootstrap_ci_1d(
    x: Sequence[float],
    stat: str = "mean",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Dict[str, float]:
    """Vectorized percentile bootstrap CI for mean/median (deterministic seed).

    Uses chunked index sampling so memory stays bounded for large samples.
    """
    arr = _as_1d_finite(x)
    n = len(arr)
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=float)
    if stat == "mean":
        est = float(np.mean(arr))
        chunk = max(1, min(100, int(5_000_000 // max(n, 1))))
        for start in range(0, n_boot, chunk):
            b = min(chunk, n_boot - start)
            idx = rng.integers(0, n, size=(b, n))
            reps[start:start + b] = arr[idx].mean(axis=1)
    elif stat == "median":
        est = float(np.median(arr))
        chunk = max(1, min(50, int(3_000_000 // max(n, 1))))
        for start in range(0, n_boot, chunk):
            b = min(chunk, n_boot - start)
            idx = rng.integers(0, n, size=(b, n))
            reps[start:start + b] = np.median(arr[idx], axis=1)
    else:
        raise ValueError("stat must be 'mean' or 'median'")
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def bootstrap_ols_lstsq(
    X: np.ndarray,
    y: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> np.ndarray:
    """Row-resampling OLS bootstrap using numpy.linalg.lstsq (B x p coeffs).

    For repeated large-design calls, callers may compute derived quantities
    (e.g., quadratic vertex) from the returned coefficient matrix.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, p), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        beta, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        out[b] = beta
    return out


# ---------------------------------------------------------------------------
# Design matrix checks / OLS helper
# ---------------------------------------------------------------------------
def design_rank_condition(X: np.ndarray) -> Tuple[int, float, np.ndarray]:
    """Return rank, 2-norm condition number, singular values."""
    X = np.asarray(X, dtype=float)
    sv = np.linalg.svd(X, compute_uv=False)
    r = int(np.linalg.matrix_rank(X))
    cond = float(sv[0] / sv[-1]) if len(sv) and sv[-1] > 0 else float("inf")
    return r, cond, sv


def drop_collinear_columns(X: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Greedy QR-based removal of exact collinear non-intercept columns.

    Keeps earlier columns; intercept protected if present. Returns X_kept,
    dropped names, and diagnostics (original/kept rank, condition numbers).
    """
    Xc = X.astype(float).copy()
    orig_cols = list(Xc.columns)
    rank0, cond0, _ = design_rank_condition(Xc.to_numpy())
    dropped: List[str] = []
    # Iteratively test whether remaining matrix loses rank; only acts if needed.
    while True:
        arr = Xc.to_numpy()
        rank_now = int(np.linalg.matrix_rank(arr))
        if rank_now == arr.shape[1]:
            break
        # Find last-addable independent column using QR on current matrix;
        # drop the latest column not necessary for rank.
        kept = []
        basis = None
        for j, col in enumerate(Xc.columns):
            v = arr[:, j].astype(float)
            if basis is None:
                if np.linalg.norm(v) > 1e-12:
                    kept.append(col)
                    basis = v.reshape(-1, 1)
                else:
                    dropped.append(col)
                continue
            # Residual norm against existing orthonormal-like basis (QR)
            q, _ = np.linalg.qr(basis)
            resid = v - q @ (q.T @ v)
            if np.linalg.norm(resid) > 1e-9 * max(1.0, np.linalg.norm(v)):
                kept.append(col)
                basis = np.column_stack([basis, v])
            else:
                dropped.append(col)
        Xc = Xc[kept]
        if len(kept) == len(orig_cols):
            break
        if len(kept) == 0:
            break
        # loop ends once full rank
        if int(np.linalg.matrix_rank(Xc.to_numpy())) == Xc.shape[1]:
            break
    rank1, cond1, _ = design_rank_condition(Xc.to_numpy()) if Xc.shape[1] else (0, float("nan"), np.array([]))
    diag = {
        "original_columns": orig_cols,
        "retained_columns": list(Xc.columns),
        "dropped_columns": dropped,
        "rank_before": rank0,
        "rank_after": rank1,
        "n_columns_before": int(len(orig_cols)),
        "n_columns_after": int(Xc.shape[1]),
        "condition_number_before": cond0,
        "condition_number_after": cond1,
    }
    return Xc, dropped, diag


def fit_ols_hc3(y: np.ndarray, X: pd.DataFrame) -> Tuple[Any, Dict[str, Any]]:
    """Fit statsmodels OLS with HC3; checks rank and drops exact collinearity."""
    import statsmodels.api as sm

    Xc, dropped, diag = drop_collinear_columns(X)
    yv = np.asarray(y, dtype=float)
    model = sm.OLS(yv, Xc.to_numpy(dtype=float)).fit(cov_type="HC3")
    return model, {"design": diag, "exog_names": list(Xc.columns), "n": int(len(yv))}


def ols_coef_table(model: Any, info: Mapping[str, Any]) -> pd.DataFrame:
    """Extract coefficient table (HC3) from a fitted statsmodels model."""
    names = list(info["exog_names"])
    params = np.asarray(model.params, dtype=float)
    bse = np.asarray(model.bse, dtype=float)
    tvals = np.asarray(model.tvalues, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    conf = np.asarray(model.conf_int(alpha=0.05), dtype=float)
    return pd.DataFrame({
        "term": names,
        "coef": params,
        "std_err_hc3": bse,
        "t_or_z": tvals,
        "p": pvals,
        "ci_low": conf[:, 0],
        "ci_high": conf[:, 1],
        "n": int(info["n"]),
    })


def matched_wilcoxon(x: Sequence[float], y: Sequence[float] | None = None) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test with matched rank-biserial and Z effect."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float) if y is not None else np.zeros_like(a)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    d = a - b
    n_pairs = int(len(d))
    nz = d[d != 0]
    n_nz = int(len(nz))
    if n_pairs == 0:
        return {"n_pairs": 0, "n_nonzero": 0, "statistic": float("nan"), "p": float("nan"),
                "median_diff": float("nan"), "mean_diff": float("nan"),
                "matched_rank_biserial": float("nan"), "r_z_over_sqrt_n": float("nan")}
    if n_nz == 0:
        return {"n_pairs": n_pairs, "n_nonzero": 0, "statistic": 0.0, "p": 1.0,
                "median_diff": 0.0, "mean_diff": 0.0,
                "matched_rank_biserial": 0.0, "r_z_over_sqrt_n": 0.0}
    try:
        res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        stat = float(res.statistic)
        p = float(res.pvalue)
    except ValueError:
        stat, p = float("nan"), float("nan")
    eff = matched_rank_biserial(d)
    # Normal approximation Z for r = Z/sqrt(n_nonzero)
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(ranks[nz > 0].sum())
    mean_w = n_nz * (n_nz + 1) / 4.0
    sd_w = math.sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0)
    z = (w_pos - mean_w) / sd_w if sd_w > 0 else float("nan")
    return {
        "n_pairs": n_pairs,
        "n_nonzero": n_nz,
        "statistic": stat,
        "p": p,
        "median_diff": float(np.median(d)),
        "mean_diff": float(np.mean(d)),
        "matched_rank_biserial": eff,
        "r_z_over_sqrt_n": float(z / math.sqrt(n_nz)) if np.isfinite(z) else float("nan"),
    }


def mann_whitney_full(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Mann-Whitney U with Cliff's delta / rank-biserial effect."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"n1": n1, "n2": n2, "U": float("nan"), "p": float("nan"),
                "cliffs_delta": float("nan"), "rank_biserial": float("nan"),
                "median_diff": float("nan"), "mean_diff": float("nan")}
    try:
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        u = float(res.statistic)
        p = float(res.pvalue)
    except ValueError:
        u, p = float("nan"), float("nan")
    delta = rank_biserial_from_u(u, n1, n2) if np.isfinite(u) else float("nan")
    return {
        "n1": n1,
        "n2": n2,
        "U": u,
        "p": p,
        "cliffs_delta": delta,
        "rank_biserial": delta,
        "median_diff": float(np.median(a) - np.median(b)),
        "mean_diff": float(np.mean(a) - np.mean(b)),
    }


def _spearman_exact_p(a: np.ndarray, b: np.ndarray, rho_obs: float) -> float:
    """Exact two-sided permutation p for Spearman rho over all n! rank pairings.

    Used only for very small n (<=8), where the asymptotic t approximation
    (and SciPy's default) can return p=0 for perfect rank ordering.
    """
    n = len(a)
    ra = stats.rankdata(a)
    rb = stats.rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt(float(np.dot(ra, ra)) * float(np.dot(rb, rb)))
    if denom <= 0 or not np.isfinite(rho_obs):
        return float("nan")
    perms = np.asarray(list(itertools.permutations(rb.tolist())), dtype=float)
    rho_perm = (perms @ ra) / denom
    extreme = int(np.sum(np.abs(rho_perm) >= abs(rho_obs) - 1e-12))
    return float(extreme / len(rho_perm))


def spearman_full(x: Sequence[float], y: Sequence[float], ci: bool = True) -> Dict[str, Any]:
    """Spearman rho with two-sided p and optional Fisher-z 95% CI."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(len(a))
    if n < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return {"n": n, "rho": float("nan"), "p": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    res = stats.spearmanr(a, b)
    rho = float(res.statistic)
    p = float(res.pvalue)
    if n <= 8:
        # Exact permutation p avoids invalid asymptotic p=0 for tiny cell counts.
        p = _spearman_exact_p(a, b, rho)
    lo, hi = fisher_z_ci(rho, n) if ci else (float("nan"), float("nan"))
    return {"n": n, "rho": rho, "p": p, "ci_low": lo, "ci_high": hi}


def kendall_full(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(len(a))
    if n < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return {"n": n, "tau": float("nan"), "p": float("nan")}
    res = stats.kendalltau(a, b)
    return {"n": n, "tau": float(res.statistic), "p": float(res.pvalue)}


def kruskal_full(groups: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """Kruskal-Wallis H with epsilon^2 across non-empty groups."""
    arrs = []
    for g in groups:
        a = np.asarray(g, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) > 0:
            arrs.append(a)
    k = len(arrs)
    n = int(sum(len(a) for a in arrs))
    if k < 2 or n <= k:
        return {"n": n, "k": k, "H": float("nan"), "p": float("nan"), "epsilon_squared": float("nan")}
    # If all values identical, H undefined / 0
    allv = np.concatenate(arrs)
    if np.unique(allv).size < 2:
        return {"n": n, "k": k, "H": 0.0, "p": 1.0, "epsilon_squared": 0.0}
    try:
        res = stats.kruskal(*arrs)
        h = float(res.statistic)
        p = float(res.pvalue)
    except ValueError:
        h, p = float("nan"), float("nan")
    return {"n": n, "k": k, "H": h, "p": p, "epsilon_squared": epsilon_squared_kw(h, n, k)}


def decade_label(year: float, style: str = "rq04") -> str:
    """Map a release year to a cohort decade label."""
    if not np.isfinite(year):
        return "unknown"
    y = int(year)
    if style == "rq04":
        if y <= 1959:
            return "<=1959"
        if y >= 2020:
            return "2020-2023"
        return f"{(y // 10) * 10}s"
    d = (y // 10) * 10
    if d < 1960:
        return "<=1959"
    return f"{d}s"


def add_decade_dummies(df: pd.DataFrame, year_col: str, prefix: str = "decade") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create decade dummy DataFrame (k-1 columns, drop first sorted) for OLS."""
    yrs = pd.to_numeric(df[year_col], errors="coerce")
    dec = (yrs // 10) * 10
    labels = dec.map(lambda v: "missing" if pd.isna(v) else f"{int(v)}s")
    dm = pd.get_dummies(labels, prefix=prefix, dtype=float)
    if dm.shape[1] > 0:
        dm = dm.drop(columns=[dm.columns[0]])
    return dm, {"levels": sorted(labels.unique().tolist()), "reference_dropped": dm.columns[0] if False else labels.sort_values().unique()[0] if len(labels) else None}


def write_json(path: Path, obj: Any) -> None:
    save_json(path, obj)



# ---------------------------------------------------------------------------
# Formatting / JSON safety
# ---------------------------------------------------------------------------
def fmt_p(p: Any) -> str:
    """Format p-value without ever printing 0.000."""
    try:
        v = float(p)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    if v <= 0:
        return "<1e-300"
    if v < 1e-4:
        return f"{v:.2e}"
    return f"{v:.4f}"


def fmt_num(x: Any, nd: int = 3) -> str:
    """Format finite numeric for text/tables; non-finite -> 'n/a'."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def escape_tex(s: Any) -> str:
    """Escape plain text for LaTeX body cells (not for LaTeX commands)."""
    if s is None:
        return ""
    txt = str(s)
    # Order matters: backslash first, then special characters.
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in txt)


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars; replace NaN/Inf with None."""
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (int,)):
        return int(obj)
    if obj is None:
        return None
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, str):
        return obj
    return str(obj)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def safe_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8", lineterminator="\n")


def ensure_rq_dirs(rq_folder: str) -> Dict[str, Path]:
    base = ROOT / "03_rqs" / rq_folder
    dirs = {
        "base": base,
        "scripts": base / "scripts",
        "outputs": base / "outputs",
        "figures": base / "figures",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


if __name__ == "__main__":
    inspect_schemas(verbose=True)
