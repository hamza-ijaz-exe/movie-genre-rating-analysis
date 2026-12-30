"""Shared rating-histogram metrics for the movie-ratings research project.

All histogram helpers operate on a length-10 count vector corresponding to the
MovieLens half-star support [0.5, 1.0, 1.5, ..., 5.0].  Counts may be any
non-negative numeric sequence; internally they are converted to float64 numpy
arrays.  Empty histograms return NaN where a statistic is undefined.

Notes
-----
* ``std_from_hist(..., ddof=1)`` is the sample standard deviation (ddof=1 by
  default).
* ``skewness_adj_fp_from_hist`` returns the unbiased adjusted Fisher-Pearson
  standardized moment coefficient g1, matching
  ``scipy.stats.skew(raw, bias=False)`` (when scipy is available).  It returns
  NaN when n < 3 or the variance is zero.
* ``js_divergence`` uses base-2 logarithms and returns Jensen-Shannon divergence
  in [0, 1] (bits).
* Pure Python + numpy only; scipy is optional and used only in the self-test.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

BIN_VALUES = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64)
K_BINS = 10


def _clean_zero(val: float) -> float:
    """Normalize negative zero (-0.0) to positive 0.0."""
    return float(0.0 if val == 0.0 else val)


def _as_counts(counts: Sequence[float]) -> np.ndarray:
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("counts must be a 1-D sequence")
    if np.any(arr < 0):
        raise ValueError("counts must be non-negative")
    return arr


def mean_from_hist(counts: Sequence[float], bin_values: Sequence[float] = BIN_VALUES) -> float:
    """Weighted mean of discrete histogram bins."""
    arr = _as_counts(counts)
    values = np.asarray(bin_values, dtype=np.float64)
    n = arr.sum()
    if n <= 0:
        return float("nan")
    return float(np.dot(arr, values) / n)


def std_from_hist(
    counts: Sequence[float],
    ddof: int = 1,
    bin_values: Sequence[float] = BIN_VALUES,
) -> float:
    """Standard deviation from a discrete histogram (sample ddof=1 by default)."""
    arr = _as_counts(counts)
    values = np.asarray(bin_values, dtype=np.float64)
    n = arr.sum()
    if n <= ddof or n <= 0:
        return float("nan")
    mean = np.dot(arr, values) / n
    ss = np.dot(arr, (values - mean) ** 2)
    return float(math.sqrt(max(ss, 0.0) / (n - ddof)))


def skewness_adj_fp_from_hist(
    counts: Sequence[float],
    bin_values: Sequence[float] = BIN_VALUES,
) -> float:
    """Exact unbiased adjusted Fisher-Pearson g1 from a histogram.

    Matches scipy.stats.skew(raw, bias=False).  Returns NaN if n < 3 or if the
    variance is zero.
    """
    arr = _as_counts(counts)
    values = np.asarray(bin_values, dtype=np.float64)
    n = arr.sum()
    if n < 3:
        return float("nan")
    mean = np.dot(arr, values) / n
    d = values - mean
    m2 = np.dot(arr, d**2) / n
    if m2 <= 0:
        return float("nan")
    m3 = np.dot(arr, d**3) / n
    g1_biased = m3 / (m2 ** 1.5)
    g1_adjusted = g1_biased * math.sqrt(n * (n - 1.0)) / (n - 2.0)
    return _clean_zero(float(g1_adjusted))


def extreme_share_from_hist(
    counts: Sequence[float],
    low_bins: Sequence[int] = (0, 1),
    high_bins: Sequence[int] = (9,),
) -> Dict[str, float]:
    """Shares in user-supplied lower/upper extreme bins.

    Defaults: low_bins=(0, 1) => 0.5-1.0 stars; high_bins=(9,) => 5.0 stars.
    Returns dict with low_share, high_share, total_extreme_share.
    """
    arr = _as_counts(counts)
    n = arr.sum()
    if n <= 0:
        nan = float("nan")
        return {"low_share": nan, "high_share": nan, "total_extreme_share": nan}
    low = float(sum(arr[i] for i in low_bins))
    high = float(sum(arr[i] for i in high_bins))
    total = low + high
    return {
        "low_share": float(low / n),
        "high_share": float(high / n),
        "total_extreme_share": float(total / n),
    }


def trimmed_stats_from_hist(
    counts: Sequence[float],
    low_bins: Sequence[int] = (0, 1),
    high_bins: Sequence[int] = (9,),
    bin_values: Sequence[float] = BIN_VALUES,
) -> Dict[str, float]:
    """Mean/std/skewness after dropping specified extreme bins (for RQ2)."""
    arr = _as_counts(counts).copy()
    for i in list(low_bins) + list(high_bins):
        arr[i] = 0.0
    n_trimmed = float(arr.sum())
    if n_trimmed <= 0:
        nan = float("nan")
        return {"n_trimmed": 0.0, "mean": nan, "std": nan, "skewness": nan}
    return {
        "n_trimmed": n_trimmed,
        "mean": mean_from_hist(arr, bin_values),
        "std": std_from_hist(arr, ddof=1, bin_values=bin_values),
        "skewness": skewness_adj_fp_from_hist(arr, bin_values),
    }


def gini_simpson_unrescaled_from_hist(counts: Sequence[float]) -> float:
    """Unrescaled Gini-Simpson index: 1 - sum_k p_k^2 (0..1 for 10 bins)."""
    arr = _as_counts(counts)
    n = arr.sum()
    if n <= 0:
        return float("nan")
    p = arr / n
    return _clean_zero(float(1.0 - np.sum(p**2)))


def shannon_entropy_normalized_from_hist(counts: Sequence[float], k: int = K_BINS) -> float:
    """Normalized Shannon entropy: -sum_k p_k ln(p_k) / ln(k), zero bins ignored."""
    arr = _as_counts(counts)
    n = arr.sum()
    if n <= 0 or k <= 1:
        return float("nan")
    p = arr[arr > 0] / n
    h = -np.sum(p * np.log(p))
    return _clean_zero(float(h / math.log(k)))


def _weighted_kth(values: np.ndarray, counts: np.ndarray, k: float) -> float:
    """Return the value at the k-th observation (1-based) in a weighted discrete distribution."""
    cum = np.cumsum(counts)
    idx = int(np.searchsorted(cum, k, side="left"))
    idx = min(idx, len(values) - 1)
    return float(values[idx])


def median_from_hist(
    counts: Sequence[float],
    bin_values: Sequence[float] = BIN_VALUES,
) -> float:
    """Weighted median of discrete bin values (average of two middle order stats if even n)."""
    arr = _as_counts(counts)
    values = np.asarray(bin_values, dtype=np.float64)
    n = int(round(float(arr.sum())))
    if n <= 0:
        return float("nan")
    if n % 2 == 1:
        return _weighted_kth(values, arr, (n + 1) / 2.0)
    return 0.5 * (_weighted_kth(values, arr, n / 2.0) + _weighted_kth(values, arr, n / 2.0 + 1.0))


def _probabilities(counts: Sequence[float]) -> np.ndarray | None:
    arr = _as_counts(counts)
    n = arr.sum()
    if n <= 0:
        return None
    return arr / n


def js_divergence(p_counts: Sequence[float], q_counts: Sequence[float]) -> float:
    """Jensen-Shannon divergence between two count histograms, log base 2 (bits).

    JSD(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M), M=(P+Q)/2, in [0, 1].
    """
    p = _probabilities(p_counts)
    q = _probabilities(q_counts)
    if p is None or q is None or p.shape != q.shape:
        return float("nan")
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    val = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return _clean_zero(float(max(0.0, val)))


def ks_distance_hist(p_counts: Sequence[float], q_counts: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov distance = max |CDF_p - CDF_q|."""
    p = _probabilities(p_counts)
    q = _probabilities(q_counts)
    if p is None or q is None or p.shape != q.shape:
        return float("nan")
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return _clean_zero(float(np.max(np.abs(cdf_p - cdf_q))))


def wilson_ci(k: float, n: float, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (default 95% z)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    # Eliminate tiny floating-point residue at exact boundaries (e.g. k=0).
    if lower < 1e-15:
        lower = 0.0
    if upper > 1.0 - 1e-15:
        upper = 1.0
    return (lower, upper)


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    failures = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    # 1) Uniform 10-bin histogram
    uniform = np.full(10, 100, dtype=np.int64)
    u_mean = mean_from_hist(uniform)
    u_ent = shannon_entropy_normalized_from_hist(uniform)
    u_gini = gini_simpson_unrescaled_from_hist(uniform)
    u_skew = skewness_adj_fp_from_hist(uniform)
    print(f"uniform histogram checks: mean={u_mean:.12g}, entropy={u_ent:.12g}, gini={u_gini:.12g}, skewness={u_skew:.12g}")
    check("uniform mean == 2.75", math.isclose(u_mean, 2.75, rel_tol=0, abs_tol=1e-12), f"{u_mean}")
    check("uniform normalized entropy == 1.0", math.isclose(u_ent, 1.0, rel_tol=0, abs_tol=1e-12), f"{u_ent}")
    check("uniform gini-simpson == 0.90", math.isclose(u_gini, 0.90, rel_tol=0, abs_tol=1e-12), f"{u_gini}")
    check("uniform skewness == 0.0", abs(u_skew) < 1e-12, f"{u_skew}")

    # 2) Single-bin histogram
    single = np.zeros(10, dtype=np.int64)
    single[4] = 100  # all ratings in 2.5-star bin
    s_std = std_from_hist(single, ddof=1)
    s_skew = skewness_adj_fp_from_hist(single)
    s_ent = shannon_entropy_normalized_from_hist(single)
    s_gini = gini_simpson_unrescaled_from_hist(single)
    print(f"single-bin checks: std={s_std}, skewness={s_skew}, entropy={s_ent}, gini={s_gini}")
    check("single-bin std == 0.0", s_std == 0.0, f"{s_std}")
    check("single-bin skewness is NaN", math.isnan(s_skew), f"{s_skew}")
    check("single-bin entropy == 0.0", s_ent == 0.0, f"{s_ent}")
    check("single-bin gini-simpson == 0.0", s_gini == 0.0, f"{s_gini}")

    # 3) Exact agreement between histogram metrics and expanded raw array
    rng = np.random.default_rng(20261229)
    raw = np.array([0.5] * 3 + [1.0] * 8 + [1.5] * 12 + [2.0] * 20 + [2.5] * 17 +
                   [3.0] * 25 + [3.5] * 9 + [4.0] * 14 + [4.5] * 5 + [5.0] * 6,
                   dtype=np.float64)
    # add a few random draws from the half-star support to make it less toy-like
    extra = rng.choice(BIN_VALUES, size=315, p=None)
    raw = np.concatenate([raw, extra])
    idx = np.rint(raw * 2).astype(int) - 1
    h = np.bincount(idx, minlength=10).astype(np.float64)
    n = raw.size
    raw_mean = float(np.mean(raw))
    raw_std = float(np.std(raw, ddof=1))
    raw_m2 = np.mean((raw - raw_mean) ** 2)
    raw_m3 = np.mean((raw - raw_mean) ** 3)
    raw_g1_adj = float((raw_m3 / raw_m2**1.5) * math.sqrt(n * (n - 1)) / (n - 2))
    h_mean = mean_from_hist(h)
    h_std = std_from_hist(h, ddof=1)
    h_skew = skewness_adj_fp_from_hist(h)
    print(f"raw vs histogram (n={n}): mean {raw_mean:.15g} vs {h_mean:.15g}; std {raw_std:.15g} vs {h_std:.15g}; skew {raw_g1_adj:.15g} vs {h_skew:.15g}")
    check("histogram mean == raw mean", math.isclose(h_mean, raw_mean, rel_tol=0, abs_tol=1e-12))
    check("histogram std == raw std (ddof=1)", math.isclose(h_std, raw_std, rel_tol=0, abs_tol=1e-12))
    check("histogram skewness == direct adjusted Fisher-Pearson", math.isclose(h_skew, raw_g1_adj, rel_tol=0, abs_tol=1e-12))
    try:
        from scipy.stats import skew as scipy_skew  # type: ignore
        scipy_val = float(scipy_skew(raw, bias=False))
        print(f"scipy.stats.skew(raw, bias=False) = {scipy_val:.15g}")
        check("histogram skewness == scipy.stats.skew(raw, bias=False)", math.isclose(h_skew, scipy_val, rel_tol=1e-12, abs_tol=1e-12))
    except Exception as exc:
        print(f"[INFO] scipy not installed or unavailable ({exc}); compared against direct raw-array formula instead.")

    # 4) Wilson CI sanity bounds
    w0 = wilson_ci(0, 100)
    w50 = wilson_ci(50, 100)
    print(f"wilson_ci(0,100) = ({w0[0]:.12g}, {w0[1]:.12g})")
    print(f"wilson_ci(50,100) = ({w50[0]:.12g}, {w50[1]:.12g})")
    check("wilson(0,100) bounds", 0.0 <= w0[0] <= w0[1] <= 1.0 and w0[0] == 0.0 and w0[1] > 0.0)
    check("wilson(50,100) bounds around 0.5", 0.0 <= w50[0] < 0.5 < w50[1] <= 1.0)

    # 5) Extra diagnostics: extreme shares and trimmed stats
    ext_default = extreme_share_from_hist(h)
    ext_low_only = extreme_share_from_hist(h, low_bins=(0,), high_bins=(9,))
    print(f"extreme shares default={ext_default}; low_bins=(0,)={ext_low_only}")
    check("extreme share total equals low+high shares", math.isclose(ext_default["total_extreme_share"], ext_default["low_share"] + ext_default["high_share"]))
    check("low_bins=(0,) share <= low_bins=(0,1) share", ext_low_only["low_share"] <= ext_default["low_share"])
    trimmed = trimmed_stats_from_hist(h)
    print(f"trimmed stats after dropping bins (0,1,9) = {trimmed}")
    check("trimmed n == n - extremes", math.isclose(trimmed["n_trimmed"], float(h.sum() - h[0] - h[1] - h[9])))

    # 6) Skewness on data with nonzero skew, compare with direct raw formula
    raw2 = np.array([0.5, 0.5, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0])
    h2 = np.bincount(np.rint(raw2 * 2).astype(int) - 1, minlength=10).astype(float)
    n2 = raw2.size
    m = raw2.mean()
    m2 = np.mean((raw2 - m) ** 2)
    m3 = np.mean((raw2 - m) ** 3)
    ref2 = (m3 / m2**1.5) * math.sqrt(n2 * (n2 - 1)) / (n2 - 2)
    hs2 = skewness_adj_fp_from_hist(h2)
    print(f"skewed sample check: hist={hs2:.15g}, direct={ref2:.15g}")
    check("skewed histogram skewness == direct formula", math.isclose(hs2, ref2, rel_tol=0, abs_tol=1e-12))

    # 7) Clearly commented placeholder test stub for the paper's worked example.
    # TODO(WORKED_EXAMPLE): When the paper's 100-assessment worked example bin counts
    # are supplied (10 bins: 0.5, 1.0, ..., 5.0), plug those counts here and assert
    # the published/pencilled mean, std, entropy, Gini-Simpson, and skewness values.
    # Example template (currently skipped because counts are not yet supplied):
    # worked_example_counts = None  # replace with length-10 list once available
    # if worked_example_counts is not None:
    #     assert math.isclose(mean_from_hist(worked_example_counts), EXPECTED_MEAN)
    #     ...
    print("[SKIP] 100-assessment worked example stub pending bin counts from paper (placeholder commented in metrics.py).")

    # 8) Other helper sanity checks
    p = [10, 20, 30, 40, 0, 0, 0, 0, 0, 0]
    q = p[::-1]
    check("js divergence identical == 0", abs(js_divergence(p, p)) < 1e-15)
    check("js divergence symmetric", math.isclose(js_divergence(p, q), js_divergence(q, p), rel_tol=1e-12, abs_tol=1e-15))
    check("ks distance in [0,1]", 0.0 <= ks_distance_hist(p, q) <= 1.0)
    check("median uniform == 2.75", math.isclose(median_from_hist(uniform), 2.75, rel_tol=0, abs_tol=1e-12))

    if failures:
        print(f"\nFAILED {len(failures)} self-test(s): {failures}")
        raise SystemExit(1)
    print("\nALL METRICS SELF-TESTS PASSED")


if __name__ == "__main__":
    run_self_tests()
