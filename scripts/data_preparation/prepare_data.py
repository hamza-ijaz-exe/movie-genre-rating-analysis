"""Reproducible, chunked cleaning/preparation pipeline for the movie-ratings paper.

Environment note (2026-12-29): pandas, scipy, pyarrow, and statsmodels are NOT
installed; numpy and matplotlib are installed. This script uses the Python
standard library (csv/gzip/streaming) + numpy and writes cleaned tables as
gzip-compressed CSV (.csv.gz) in 02_clean/. It NEVER writes to 00_raw/ or
01_extracted/.

IMDb TSV reading: all .tsv.gz files are read with tab delimiter, literal "\\N"
converted to missing/None, and csv.QUOTE_NONE (equivalent to pandas quoting=3)
so unescaped double quotes inside titles/characters never merge rows.
MovieLens links.csv is read as text so imdbId leading zeros are preserved:
    tconst = "tt" + imdbId.strip().zfill(7)
tmdbId is parsed as a nullable integer.

Run:
    python 04_src/prepare_data.py
"""

from __future__ import annotations

import bisect
import calendar
import csv
import ctypes
import datetime as dt
import gc
import gzip
import importlib.metadata
import importlib.util
import itertools
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import metrics as M  # noqa: E402

CFG_PATH = ROOT / "data_config.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
CLEAN_DIR = ROOT / "02_clean"
TABLES_DIR = ROOT / "05_paper_assets" / "tables"
LOGS_DIR = ROOT / "06_logs"
TEMP_ROOT = Path(r"C:\Users\Lenovo\AppData\Local\Temp\opencode")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path(tempfile.mkdtemp(prefix="movie_prep_", dir=str(TEMP_ROOT)))
RUN_LOG_PATH = LOGS_DIR / "prepare_data_run.log"
REPORT_PATH = LOGS_DIR / "fix_and_prep_report.txt"
MANIFEST_PATH = LOGS_DIR / "file_manifest.json"
TABLE1_CSV = TABLES_DIR / "table1_dataset_summary.csv"
TABLE1_MD = TABLES_DIR / "table1_dataset_summary.md"


def ds_path(key: str) -> Path:
    val = CFG["datasets"][key]
    if isinstance(val, dict):
        return Path(val["path"])
    if val is None:
        raise ValueError(f"Dataset slot {key!r} is null/pending")
    return Path(val)


PATHS = {
    "imdb_basics": ds_path("imdb_basics"),
    "imdb_ratings": ds_path("imdb_ratings"),
    "imdb_principals": ds_path("imdb_principals"),
    "imdb_names": ds_path("imdb_names"),
    "ml_ratings": ds_path("movielens_ratings"),
    "ml_movies": ds_path("movielens_movies"),
    "ml_links": ds_path("movielens_links"),
    "ml_tags": ds_path("movielens_tags"),
    "letterboxd_meta": ds_path("letterboxd_metadata_only"),
    "rotten_tomatoes": ds_path("rotten_tomatoes"),
    "tmdb": ds_path("tmdb"),
}

CUT = CFG["cutoffs"]
DATE_MIN_ML = dt.date.fromisoformat(CUT["movielens_min_utc"])
DATE_MAX_ML = dt.date.fromisoformat(CUT["movielens_max_utc"])
DATE_RT_ORIG_MAX = dt.date.fromisoformat(CUT["rq01_rt_max_original_release"])
DATE_RT_STREAM_MAX = dt.date.fromisoformat(CUT["rq01_rt_max_streaming_release"])
DATE_RT_CUTOFF = dt.date.fromisoformat(CUT["rq01_recommended_release_cutoff"])
DATE_RQ06_12MO = dt.date.fromisoformat(CUT["rq06_max_release_for_12mo"])
DATE_RQ06_24MO = dt.date.fromisoformat(CUT["rq06_max_release_for_24mo_anchor"])
DATE_RQ06_MODERN_MIN = dt.date.fromisoformat(CUT["rq06_min_release_modern"])
TMDB_MIN_DATE = dt.date(CUT["tmdb_valid_year_range"][0], 1, 1)
TMDB_MAX_DATE = dt.date(CUT["tmdb_valid_year_range"][1], 12, 31)
TMDB_SENTINEL_HIGH = dt.date(2026, 12, 29)  # explicit script flag bound per prompt
RUNTIME_MIN, RUNTIME_MAX = CUT["runtime_valid_range_min"]
EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()  # 719163
ML_MIN_YEAR, ML_MAX_YEAR = 1995, 2023
YEAR_OFFSETS = ML_MAX_YEAR - ML_MIN_YEAR + 1  # 29

EXPECTED_RAW_ROWS = {
    "00_raw/imdb/title.basics.tsv.gz": 13107535,
    "00_raw/imdb/title.ratings.tsv.gz": 1748594,
    "00_raw/imdb/title.principals.tsv.gz": 103689119,
    "00_raw/imdb/name.basics.tsv.gz": 15932667,
    "00_raw/letterboxd/letterboxd_movies_dataset.csv": 16246,
    "01_extracted/rotten_tomatoes/rotten_tomatoes_movies.csv": 17712,
    "00_raw/tmdb/TMDB_movie_dataset_v11.csv": 1567245,
    "01_extracted/movielens/ml-32m/ratings.csv": 32000204,
    "01_extracted/movielens/ml-32m/movies.csv": 87585,
    "01_extracted/movielens/ml-32m/links.csv": 87585,
    "01_extracted/movielens/ml-32m/tags.csv": 2000072,
}

BIN_NAMES = ["bin_0_5", "bin_1_0", "bin_1_5", "bin_2_0", "bin_2_5",
             "bin_3_0", "bin_3_5", "bin_4_0", "bin_4_5", "bin_5_0"]

IMDB_MOVIES_HEADER = [
    "tconst", "titleType", "primaryTitle", "originalTitle", "isAdult",
    "startYear", "runtimeMinutes", "genres", "averageRating", "numVotes",
    "is_non_adult", "has_valid_year", "has_genres", "valid_runtime_40_240",
]
TMDB_HEADER = [
    "id", "imdb_id", "title", "status", "release_date", "runtime", "adult",
    "vote_count", "vote_average", "original_language", "genres",
    "eligible_rq06_12mo", "eligible_rq06_24mo", "is_modern_1996_2021",
]
ML_JOINED_HEADER = [
    "movieId", "title", "genres", "ml_release_year", "imdbId", "tconst", "tmdbId",
    "imdb_startYear", "imdb_runtimeMinutes", "imdb_isAdult", "imdb_genres",
    "imdb_averageRating", "imdb_numVotes", "imdb_titleType",
    "tmdb_release_date", "tmdb_status", "tmdb_eligible_rq06_12mo",
    "tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021",
    "ml_genre_count", "ml_is_single_genre", "imdb_genre_count", "imdb_is_single_genre",
]
METRIC_COLS = [
    "movieId", "n_ratings", *BIN_NAMES,
    "mean_rating", "std_rating", "skewness_adj_fp",
    "low_share", "high_share", "total_extreme_share",
    "trimmed_mean", "trimmed_std", "trimmed_skewness",
    "gini_simpson_unrescaled", "shannon_entropy_normalized", "median_rating",
    "min_timestamp_epoch", "max_timestamp_epoch", "min_timestamp_utc", "max_timestamp_utc",
]
ML_JOINED_META_COLS = [c for c in ML_JOINED_HEADER if c != "movieId"]
ML_FILM_METRICS_HEADER = METRIC_COLS + ML_JOINED_META_COLS
ML_YEAR_HIST_HEADER = ["movieId", "rating_year", "n_votes", *BIN_NAMES]
RQ06_MONTH_HIST_HEADER = ["movieId", "month", "n_votes", *BIN_NAMES]
RQ03_ACTOR_FEATURES_HEADER = [
    "tconst", "primaryTitle", "startYear", "numVotes", "averageRating",
    "count_matched_actors_top3", "max_prior_votes_top3", "mean_prior_votes_top3",
    "max_prior_credits_top3", "mean_prior_credits_top3",
    "count_matched_actors_top5", "max_prior_votes_top5", "mean_prior_votes_top5",
    "max_prior_credits_top5", "mean_prior_credits_top5",
    "top_billed_actor_name", "lead_prior_credits", "lead_prior_votes",
    "lead_prior_weighted_avg_rating",
]
RQ03_CREDITS_HEADER = [
    "tconst", "nconst", "primaryName", "category", "ordering", "startYear",
    "prior_credits", "prior_votes", "prior_weighted_avg_rating",
]

LOG_LINES: List[str] = []
TIMINGS: Dict[str, float] = {}
STATS: Dict[str, Any] = {}
WARNINGS: List[str] = []
_T0 = time.perf_counter()


def log(msg: str) -> None:
    LOG_LINES.append(msg)
    print(f"[{time.perf_counter() - _T0:8.1f}s] {msg}", flush=True)


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    log(f"WARNING: {msg}")


def stage_timer(name: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            log(f"START {name}")
            return self

        def __exit__(self, exc_type, exc, tb):
            elapsed = time.perf_counter() - self.t0
            TIMINGS[name] = elapsed
            log(f"END   {name} ({elapsed:.2f}s)")
    return _Timer()


def peak_memory_mb() -> Optional[float]:
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi = ctypes.windll.psapi
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        return None
    return None


def fmt_float(x: Any, sig: int = 12) -> str:
    if x is None:
        return ""
    try:
        fx = float(x)
    except Exception:
        return str(x).strip()
    if math.isnan(fx) or math.isinf(fx):
        return ""
    return f"{fx:.{sig}g}"


def fmt_int(x: Any) -> str:
    if x is None or x == "":
        return ""
    try:
        return str(int(x))
    except Exception:
        return ""


def fmt_bool(x: Any) -> str:
    return "True" if bool(x) else "False"


def parse_int_or_none(s: Any) -> Optional[int]:
    if s is None:
        return None
    t = str(s).strip()
    if t == "" or t == r"\N" or t.lower() in ("none", "nan", "null"):
        return None
    try:
        return int(t)
    except Exception:
        try:
            return int(float(t))
        except Exception:
            return None


def parse_float_or_none(s: Any) -> Optional[float]:
    if s is None:
        return None
    t = str(s).strip()
    if t == "" or t == r"\N" or t.lower() in ("none", "nan", "null"):
        return None
    try:
        v = float(t)
        return None if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return None


def parse_iso_date(s: Any) -> Optional[dt.date]:
    if s is None:
        return None
    t = str(s).strip()
    if not t or t == r"\N" or t.lower() in ("none", "nan", "null"):
        return None
    try:
        return dt.date.fromisoformat(t[:10])
    except Exception:
        return None


def normalize_title_key(title: Any) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace; keep alphanumerics."""
    if title is None:
        return ""
    s = unicodedata.normalize("NFKD", str(title))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[\W_]+", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def parse_trailing_title_year(title: str) -> Optional[int]:
    m = re.search(r"\((\d{4})\)\s*$", title or "")
    if not m:
        return None
    y = int(m.group(1))
    return y if 1870 <= y <= 2100 else None


def clean_imdb_text(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v)
    if s == r"\N" or s == "":
        return None
    return s


def open_csv_gz_writer(path: Path, header: Sequence[str]):
    f = gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=5)
    w = csv.writer(f, lineterminator="\n")
    w.writerow(list(header))
    return f, w


def read_tsv_gz_reader(path: Path):
    f = gzip.open(path, "rt", encoding="utf-8", newline="")
    r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(r)
    return f, r, header


def file_size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def record_audit(rel_key: str, rows: int, malformed: int, note: str = "") -> None:
    expected = EXPECTED_RAW_ROWS.get(rel_key)
    match = (rows == expected) if expected is not None else None
    STATS.setdefault("audits", {})[rel_key] = {
        "rows_excl_header": rows,
        "expected_previous": expected,
        "matches_previous": match,
        "malformed_or_short_rows": malformed,
        "note": note,
    }
    if match is False:
        warn(f"Row count mismatch for {rel_key}: {rows} vs expected {expected}")
    log(f"AUDIT {rel_key}: rows(excl. header)={rows:,}, malformed/short={malformed}"
        + (f", expected={expected:,}, match={match}" if expected is not None else ""))

RT_COMPOSITE_TO_UNIFIED = {
    "Action & Adventure": ["Action", "Adventure"],
    "Anime & Manga": ["Animation", "Anime"],
    "Art House & International": ["Art House & International"],
    "Classics": ["Classics"],
    "Comedy": ["Comedy"],
    "Cult Movies": ["Cult Movies"],
    "Documentary": ["Documentary"],
    "Drama": ["Drama"],
    "Faith & Spirituality": ["Faith & Spirituality"],
    "Gay & Lesbian": ["Gay & Lesbian"],
    "Horror": ["Horror"],
    "Kids & Family": ["Family"],
    "Musical & Performing Arts": ["Music", "Musical"],
    "Mystery & Suspense": ["Mystery", "Thriller"],
    "Romance": ["Romance"],
    "Science Fiction & Fantasy": ["Sci-Fi", "Fantasy"],
    "Special Interest": ["Special Interest"],
    "Sports & Fitness": ["Sport"],
    "Television": ["Television"],
    "Western": ["Western"],
    "Animation": ["Animation"],
}
IMDB_GENRES = [
    "Action", "Adult", "Adventure", "Animation", "Biography", "Comedy", "Crime",
    "Documentary", "Drama", "Family", "Fantasy", "Film-Noir", "Game-Show",
    "History", "Horror", "Music", "Musical", "Mystery", "News", "Reality-TV",
    "Romance", "Sci-Fi", "Short", "Sport", "Talk-Show", "Thriller", "War", "Western",
]
IMDB_GENRE_TO_UNIFIED = {g: [g] for g in IMDB_GENRES}
UNMAPPED_RT_GENRES = set()


def write_genre_mapping() -> Dict[str, Any]:
    unified = set()
    for vals in RT_COMPOSITE_TO_UNIFIED.values():
        unified.update(vals)
    for vals in IMDB_GENRE_TO_UNIFIED.values():
        unified.update(vals)
    payload = {
        "description": "Transparent genre harmonization map for RQ01. Raw genres columns are preserved; mapped labels are additive and can be recomputed from this JSON.",
        "title_key_normalization": "Unicode NFKC-like NFKD accent removal, lowercase, replace non-alphanumeric runs with spaces, collapse whitespace.",
        "rt_composite_to_unified": RT_COMPOSITE_TO_UNIFIED,
        "imdb_genre_to_unified": IMDB_GENRE_TO_UNIFIED,
        "unified_label_set": sorted(unified),
        "unmapped_fallback": "Keep original component label unchanged (logged if encountered).",
        "examples": {
            "Action & Adventure": ["Action", "Adventure"],
            "Science Fiction & Fantasy": ["Sci-Fi", "Fantasy"],
            "Kids & Family": ["Family"],
            "Mystery & Suspense": ["Mystery", "Thriller"],
            "Musical & Performing Arts": ["Music", "Musical"],
        },
    }
    path = CLEAN_DIR / "rq01_genre_mapping.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def map_rt_genre_string(raw: Optional[str]) -> str:
    if not raw:
        return ""
    labels = set()
    for comp in raw.split(","):
        c = comp.strip()
        if not c:
            continue
        vals = RT_COMPOSITE_TO_UNIFIED.get(c)
        if vals is None:
            UNMAPPED_RT_GENRES.add(c)
            labels.add(c)
        else:
            labels.update(vals)
    return "|".join(sorted(labels))


def load_rt_records(path: Path) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    total = 0
    malformed = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        ncol = len(header)
        for row in r:
            total += 1
            if len(row) != ncol:
                malformed += 1
                continue
            rec = {header[i]: row[i] for i in range(ncol)}
            orig_d = parse_iso_date(rec.get("original_release_date"))
            stream_d = parse_iso_date(rec.get("streaming_release_date"))
            rec["_orig_d"] = orig_d
            rec["_stream_d"] = stream_d
            rec["_release_year"] = orig_d.year if orig_d else None
            rec["_title_key"] = normalize_title_key(rec.get("movie_title"))
            rec["_title_year_key"] = (
                f"{rec['_title_key']}|{rec['_release_year']}"
                if rec["_title_key"] and rec["_release_year"] is not None else ""
            )
            rec["_audience_count"] = parse_int_or_none(rec.get("audience_count"))
            rec["_tomatometer_count"] = parse_int_or_none(rec.get("tomatometer_count"))
            rec["_genres_unified"] = map_rt_genre_string(rec.get("genres"))
            rows.append(rec)
    orig_dates = [r["_orig_d"] for r in rows if r["_orig_d"] is not None]
    stream_dates = [r["_stream_d"] for r in rows if r["_stream_d"] is not None]
    audit = {
        "rows": total, "malformed": malformed,
        "orig_min": min(orig_dates).isoformat() if orig_dates else None,
        "orig_max": max(orig_dates).isoformat() if orig_dates else None,
        "orig_nulls": len(rows) - len(orig_dates),
        "stream_min": min(stream_dates).isoformat() if stream_dates else None,
        "stream_max": max(stream_dates).isoformat() if stream_dates else None,
        "stream_nulls": len(rows) - len(stream_dates),
    }
    record_audit("01_extracted/rotten_tomatoes/rotten_tomatoes_movies.csv", total, malformed,
                 "RT snapshot Oct 2020; malformed rows skipped")
    log(f"RT dates: original {audit['orig_min']}..{audit['orig_max']} (nulls {audit['orig_nulls']}); "
        f"streaming {audit['stream_min']}..{audit['stream_max']} (nulls {audit['stream_nulls']})")
    return rows, header, audit


def audit_letterboxd_metadata(path: Path) -> Dict[str, Any]:
    total = 0
    malformed = 0
    years: List[int] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        ncol = len(header)
        year_idx = header.index("year") if "year" in header else None
        for row in r:
            total += 1
            if len(row) != ncol:
                malformed += 1
                continue
            if year_idx is not None:
                try:
                    years.append(int(float(row[year_idx])))
                except Exception:
                    pass
    rating_cols = [c for c in header if any(t in c.lower() for t in ("rating", "score", "vote", "review"))]
    info = {
        "rows": total, "columns": len(header), "column_names": header,
        "malformed": malformed, "rating_like_columns": rating_cols,
        "has_ratings": len(rating_cols) > 0,
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
    }
    record_audit("00_raw/letterboxd/letterboxd_movies_dataset.csv", total, malformed,
                 f"metadata-only; {len(header)} columns; rating-like columns={rating_cols}")
    log(f"Letterboxd metadata-only: {total:,} rows, {len(header)} cols, rating-like cols={rating_cols}, "
        f"year range {info['year_min']}..{info['year_max']}")
    if rating_cols:
        warn(f"Letterboxd metadata-only unexpectedly has rating-like columns: {rating_cols}")
    return info


def load_ml_static(movies_path: Path, links_path: Path, tags_path: Path):
    movies: List[Tuple[int, str, str, Optional[int]]] = []
    total = 0
    malformed = 0
    with open(movies_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        idx_mid = header.index("movieId")
        idx_title = header.index("title")
        idx_genres = header.index("genres")
        for row in r:
            total += 1
            if len(row) != len(header):
                malformed += 1
                continue
            mid = int(row[idx_mid])
            title = row[idx_title]
            genres = row[idx_genres]
            movies.append((mid, title, genres, parse_trailing_title_year(title)))
    record_audit("01_extracted/movielens/ml-32m/movies.csv", total, malformed,
                 "87,585 catalog rows; trailing (YYYY) parsed where present")
    log(f"MovieLens movies: {total:,} rows, malformed={malformed}, release years parsed={sum(1 for m in movies if m[3] is not None):,}")

    links: Dict[int, Tuple[str, Optional[str], Optional[int]]] = {}
    total_l = 0
    malformed_l = 0
    imdb_nulls = 0
    tmdb_nulls = 0
    with open(links_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        idx_mid = header.index("movieId")
        idx_imdb = header.index("imdbId")
        idx_tmdb = header.index("tmdbId")
        for row in r:
            total_l += 1
            if len(row) != len(header):
                malformed_l += 1
                continue
            mid = int(row[idx_mid])
            imdb_raw = row[idx_imdb].strip()
            tconst = None
            if imdb_raw != "":
                tconst = "tt" + imdb_raw.zfill(7)
            else:
                imdb_nulls += 1
            tmdb_id = parse_int_or_none(row[idx_tmdb])
            if tmdb_id is None:
                tmdb_nulls += 1
            links[mid] = (imdb_raw, tconst, tmdb_id)
    record_audit("01_extracted/movielens/ml-32m/links.csv", total_l, malformed_l,
                 "imdbId read as str, zero-padded to tconst; tmdbId nullable Int64")
    log(f"MovieLens links: {total_l:,} rows, malformed={malformed_l}, imdbId nulls={imdb_nulls}, tmdbId nulls={tmdb_nulls}")

    # Audit tags.csv exact data rows (not used further in this pipeline).
    total_t = 0
    malformed_t = 0
    with open(tags_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header_t = next(r)
        for row in r:
            total_t += 1
            if len(row) != len(header_t):
                malformed_t += 1
    record_audit("01_extracted/movielens/ml-32m/tags.csv", total_t, malformed_t, "audit only")
    log(f"MovieLens tags: {total_t:,} rows, malformed={malformed_t}")
    return movies, links, {
        "movies_rows": total, "movies_malformed": malformed,
        "links_rows": total_l, "links_malformed": malformed_l,
        "imdb_id_nulls": imdb_nulls, "tmdb_id_nulls": tmdb_nulls,
        "tags_rows": total_t,
        "movies_year_parsed": sum(1 for m in movies if m[3] is not None),
    }

def load_imdb_ratings(path: Path) -> Tuple[Dict[str, Tuple[Optional[float], Optional[int]]], Dict[str, Any]]:
    f, r, header = read_tsv_gz_reader(path)
    total = 0
    malformed = 0
    missing_avg = 0
    missing_votes = 0
    ratings: Dict[str, Tuple[Optional[float], Optional[int]]] = {}
    try:
        idx_t = header.index("tconst")
        idx_a = header.index("averageRating")
        idx_v = header.index("numVotes")
        ncol = len(header)
        for row in r:
            total += 1
            if len(row) != ncol:
                malformed += 1
                continue
            tconst = row[idx_t]
            avg = parse_float_or_none(row[idx_a])
            votes = parse_int_or_none(row[idx_v])
            if avg is None:
                missing_avg += 1
            if votes is None:
                missing_votes += 1
            ratings[tconst] = (avg, votes)
    finally:
        f.close()
    record_audit("00_raw/imdb/title.ratings.tsv.gz", total, malformed,
                 f"TSV quoting=csv.QUOTE_NONE, na_values=\\N; missing avg={missing_avg}, missing votes={missing_votes}")
    log(f"IMDb ratings loaded: {total:,} rows, malformed={malformed}, unique tconst={len(ratings):,}")
    return ratings, {"rows": total, "malformed": malformed, "unique_tconst": len(ratings),
                     "missing_averageRating": missing_avg, "missing_numVotes": missing_votes}


def process_imdb_basics(
    path: Path,
    ratings: Dict[str, Tuple[Optional[float], Optional[int]]],
    ml_tconst_set: set,
    rt_key_set: set,
    rt_years_set: set,
) -> Dict[str, Any]:
    out_path = CLEAN_DIR / "imdb_movies.csv.gz"
    f_out, w_out = open_csv_gz_writer(out_path, IMDB_MOVIES_HEADER)
    f, r, header = read_tsv_gz_reader(path)
    idx = {name: i for i, name in enumerate(header)}
    ncol = len(header)
    req = ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult",
           "startYear", "runtimeMinutes", "genres"]
    for c in req:
        if c not in idx:
            raise ValueError(f"Missing column {c} in title.basics header {header}")

    total = 0
    malformed = 0
    movies = 0
    after_nonadult = 0
    after_year_genres = 0
    after_has_ratings = 0
    votes_ge = {100: 0, 500: 0, 1000: 0, 5000: 0}
    ratings_join_matches = 0
    ml_imdb_info: Dict[str, Tuple[Any, ...]] = {}
    target_tconst: List[str] = []
    target_titles: List[str] = []
    target_years: List[int] = []
    target_votes: List[int] = []
    target_avgs: List[float] = []
    target_index: Dict[str, int] = {}
    rt_counts: Dict[str, int] = {}
    rt_nonadult_counts: Dict[str, int] = {}
    rt_keys_checked = 0
    progress_step = 2_000_000
    next_progress = progress_step

    try:
        for row in r:
            total += 1
            if total >= next_progress:
                log(f"  title.basics progress: {total:,} rows, movies kept={movies:,}")
                next_progress += progress_step
            if len(row) != ncol:
                malformed += 1
                continue
            tt = row[idx["titleType"]]
            if tt != "movie":
                continue
            movies += 1
            tconst = row[idx["tconst"]]
            primary_title = clean_imdb_text(row[idx["primaryTitle"]]) or ""
            original_title_raw = row[idx["originalTitle"]]
            original_title = None if original_title_raw == r"\N" else original_title_raw
            is_adult_val = parse_int_or_none(row[idx["isAdult"]])
            is_non_adult = (is_adult_val == 0)
            start_year = parse_int_or_none(row[idx["startYear"]])
            runtime = parse_float_or_none(row[idx["runtimeMinutes"]])
            genres = clean_imdb_text(row[idx["genres"]])
            has_valid_year = (start_year is not None and start_year <= 2026)
            has_genres = (genres is not None and genres != "")
            valid_runtime = (runtime is not None and RUNTIME_MIN <= runtime <= RUNTIME_MAX)
            rating_rec = ratings.get(tconst)
            avg = rating_rec[0] if rating_rec is not None else None
            votes = rating_rec[1] if rating_rec is not None else None
            if avg is not None and votes is not None:
                ratings_join_matches += 1

            w_out.writerow([
                tconst, "movie", primary_title, original_title or "",
                fmt_int(is_adult_val), fmt_int(start_year), fmt_float(runtime, 8), genres or "",
                fmt_float(avg, 8), fmt_int(votes), fmt_bool(is_non_adult), fmt_bool(has_valid_year),
                fmt_bool(has_genres), fmt_bool(valid_runtime),
            ])

            if is_non_adult:
                after_nonadult += 1
                if has_valid_year and has_genres:
                    after_year_genres += 1
                    if avg is not None and votes is not None:
                        after_has_ratings += 1
                        for th in (100, 500, 1000, 5000):
                            if votes >= th:
                                votes_ge[th] += 1

            if tconst in ml_tconst_set:
                ml_imdb_info[tconst] = (start_year, runtime, is_adult_val, genres, avg, votes, "movie")

            # RQ03 target universe: imdb_movies with valid year, genres, non-null rating+votes.
            if has_valid_year and has_genres and avg is not None and votes is not None:
                tidx = len(target_tconst)
                target_index[tconst] = tidx
                target_tconst.append(tconst)
                target_titles.append(primary_title)
                target_years.append(int(start_year))
                target_votes.append(int(votes))
                target_avgs.append(float(avg))

            # RQ01 diagnostic overlap: count IMDb movie keys for RT title+year keys.
            if has_valid_year and has_genres and start_year in rt_years_set:
                key = normalize_title_key(primary_title) + "|" + str(start_year)
                if key in rt_key_set:
                    rt_keys_checked += 1
                    rt_counts[key] = rt_counts.get(key, 0) + 1
                    if is_non_adult:
                        rt_nonadult_counts[key] = rt_nonadult_counts.get(key, 0) + 1
    finally:
        f.close()
        f_out.close()

    record_audit("00_raw/imdb/title.basics.tsv.gz", total, malformed,
                 "TSV quoting=csv.QUOTE_NONE, na_values=\\N; all title types counted for audit")
    attr = {
        "all_titles": total,
        "movies_titleType": movies,
        "movies_non_adult": after_nonadult,
        "non_adult_valid_year_and_genres": after_year_genres,
        "has_ratings": after_has_ratings,
        "numVotes_ge_100": votes_ge[100],
        "numVotes_ge_500": votes_ge[500],
        "numVotes_ge_1000": votes_ge[1000],
        "numVotes_ge_5000": votes_ge[5000],
    }
    log(f"title.basics: total={total:,}, malformed={malformed:,}, movies={movies:,}, non-adult={after_nonadult:,}, "
        f"valid-year+genres={after_year_genres:,}, has_ratings={after_has_ratings:,}, "
        f">=100={votes_ge[100]:,}, >=500={votes_ge[500]:,}, >=1000={votes_ge[1000]:,}, >=5000={votes_ge[5000]:,}")
    log(f"IMDb movie output rows={movies:,}; ratings-joined movie rows={ratings_join_matches:,}; "
        f"RQ03 target movies={len(target_tconst):,}; RQ01 RT key hits (row counts)={rt_keys_checked:,}")
    return {
        "audit": {"rows": total, "malformed": malformed, "movies": movies},
        "attrition": attr,
        "ratings_join_matches": ratings_join_matches,
        "ml_imdb_info": ml_imdb_info,
        "target_tconst": target_tconst,
        "target_titles": target_titles,
        "target_years": target_years,
        "target_votes": target_votes,
        "target_avgs": target_avgs,
        "target_index": target_index,
        "rt_counts": rt_counts,
        "rt_nonadult_counts": rt_nonadult_counts,
        "out_path": out_path,
    }

def write_rq01_rt_clean(
    rt_rows: List[Dict[str, Any]],
    rt_header: List[str],
    rt_audit: Dict[str, Any],
    imdb_rt_counts: Dict[str, int],
    imdb_rt_nonadult_counts: Dict[str, int],
) -> Dict[str, Any]:
    key_counter = Counter(rec["_title_year_key"] for rec in rt_rows if rec["_title_year_key"])
    derived_cols = [
        "release_year", "title_key", "title_year_key", "rt_key_count", "rt_key_unique",
        "rt_key_duplicate_collision", "cutoff_le_2019",
        "audience_count_ge_5", "audience_count_ge_50", "audience_count_ge_100",
        "audience_count_ge_500", "tomatometer_count_ge_5", "tomatometer_count_ge_10",
        "tomatometer_count_ge_20", "genres_unified",
    ]
    out_path = CLEAN_DIR / "rq01_rt_clean.csv.gz"
    f_out, w_out = open_csv_gz_writer(out_path, rt_header + derived_cols)
    unique_keys_all = set()
    unique_keys_le2019 = set()
    unique_keys_le2019_floor = set()
    n_cutoff = 0
    n_aud50 = n_aud100 = n_aud500 = 0
    n_tom10 = n_tom20 = 0
    n_duplicate_rows = 0
    n_unique_rows = 0
    try:
        for rec in rt_rows:
            key = rec["_title_year_key"]
            kc = key_counter.get(key, 0) if key else 0
            is_unique = (kc == 1)
            is_dup = (kc > 1)
            if is_unique:
                n_unique_rows += 1
                unique_keys_all.add(key)
            if is_dup:
                n_duplicate_rows += 1
            ry = rec["_release_year"]
            cutoff = (ry is not None and ry <= 2019)
            if cutoff:
                n_cutoff += 1
            aud = rec["_audience_count"]
            tom = rec["_tomatometer_count"]
            aud5 = aud is not None and aud >= 5
            aud50 = aud is not None and aud >= 50
            aud100 = aud is not None and aud >= 100
            aud500 = aud is not None and aud >= 500
            tom5 = tom is not None and tom >= 5
            tom10 = tom is not None and tom >= 10
            tom20 = tom is not None and tom >= 20
            if aud50:
                n_aud50 += 1
            if aud100:
                n_aud100 += 1
            if aud500:
                n_aud500 += 1
            if tom10:
                n_tom10 += 1
            if tom20:
                n_tom20 += 1
            if is_unique and cutoff:
                unique_keys_le2019.add(key)
                if aud5 and tom5:
                    unique_keys_le2019_floor.add(key)
            raw_vals = [rec.get(h, "") for h in rt_header]
            w_out.writerow(raw_vals + [
                fmt_int(ry), rec["_title_key"], key, str(kc), fmt_bool(is_unique),
                fmt_bool(is_dup), fmt_bool(cutoff), fmt_bool(aud5), fmt_bool(aud50),
                fmt_bool(aud100), fmt_bool(aud500), fmt_bool(tom5), fmt_bool(tom10),
                fmt_bool(tom20), rec["_genres_unified"],
            ])
    finally:
        f_out.close()

    match_all = sum(1 for k in unique_keys_le2019 if imdb_rt_counts.get(k, 0) == 1)
    match_nonadult = sum(1 for k in unique_keys_le2019 if imdb_rt_nonadult_counts.get(k, 0) == 1)
    match_floor_all = sum(1 for k in unique_keys_le2019_floor if imdb_rt_counts.get(k, 0) == 1)
    match_floor_nonadult = sum(1 for k in unique_keys_le2019_floor if imdb_rt_nonadult_counts.get(k, 0) == 1)
    match_all_years = sum(1 for k in unique_keys_all if imdb_rt_counts.get(k, 0) == 1)
    stats = {
        "rows": len(rt_rows),
        "malformed": rt_audit["malformed"],
        "unique_title_year_keys_all": len(unique_keys_all),
        "duplicate_collision_rows": n_duplicate_rows,
        "unique_rows": n_unique_rows,
        "cutoff_le_2019_rows": n_cutoff,
        "cutoff_le_2019_unique_keys": len(unique_keys_le2019),
        "cutoff_le_2019_unique_keys_with_count_floor_5": len(unique_keys_le2019_floor),
        "audience_count_ge_50": n_aud50,
        "audience_count_ge_100": n_aud100,
        "audience_count_ge_500": n_aud500,
        "tomatometer_count_ge_10": n_tom10,
        "tomatometer_count_ge_20": n_tom20,
        "imdb_2platform_exact_1to1_le2019_all_imdb_movies": match_all,
        "imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies": match_nonadult,
        "imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies": match_floor_all,
        "imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies": match_floor_nonadult,
        "imdb_2platform_exact_1to1_all_rt_years_all_imdb_movies": match_all_years,
        "unmapped_rt_genre_components": sorted(UNMAPPED_RT_GENRES),
    }
    log(f"RQ01 RT clean: rows={len(rt_rows):,}, unique title+year keys={len(unique_keys_all):,}, "
        f"duplicate-collision rows={n_duplicate_rows:,}, cutoff<=2019={n_cutoff:,}")
    log(f"RQ01 RT->IMDb exact 1-to-1 matches (<=2019): all IMDb movies={match_all:,}, "
        f"non-adult IMDb movies={match_nonadult:,}; with RT count floors >=5: all={match_floor_all:,}, "
        f"non-adult={match_floor_nonadult:,}; all RT years={match_all_years:,}")
    if UNMAPPED_RT_GENRES:
        warn(f"Unmapped RT genre components: {sorted(UNMAPPED_RT_GENRES)}")
    return stats


def clean_tmdb(path: Path) -> Tuple[Path, Dict[int, Tuple[str, bool, bool, bool]], Dict[str, Any]]:
    usecols = ["id", "imdb_id", "title", "status", "release_date", "runtime", "adult",
               "vote_count", "vote_average", "original_language", "genres"]
    # First pass: audits, sentinel flags, and winner row per duplicate id.
    total = 0
    malformed = 0
    status_counts: Counter = Counter()
    blank_date = 0
    invalid_nonblank_date = 0
    sentinel_low = 0
    sentinel_high = 0
    sentinel_1800 = 0
    sentinel_2099 = 0
    valid_dates = 0
    post_ml_max_dates = 0
    imdb_blank = 0
    imdb_literal_none = 0
    id_invalid = 0
    released_valid = 0
    best: Dict[int, Tuple[int, int, int]] = {}  # id -> (vote_count_key, imdb_nonnull, row_index)
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        ncol = len(header)
        idx = {name: i for i, name in enumerate(header)}
        for c in usecols:
            if c not in idx:
                raise ValueError(f"TMDB column missing: {c}")
        for row in r:
            total += 1
            if len(row) != ncol:
                malformed += 1
                continue
            id_val = parse_int_or_none(row[idx["id"]])
            if id_val is None:
                id_invalid += 1
                continue
            status = row[idx["status"]].strip()
            status_counts[status] += 1
            raw_date = row[idx["release_date"]].strip()
            d: Optional[dt.date] = None
            if raw_date == "":
                blank_date += 1
            else:
                try:
                    d = dt.date.fromisoformat(raw_date[:10])
                except Exception:
                    invalid_nonblank_date += 1
                    d = None
                if d is not None:
                    if d < TMDB_MIN_DATE or d > TMDB_SENTINEL_HIGH:
                        if d < TMDB_MIN_DATE:
                            sentinel_low += 1
                        else:
                            sentinel_high += 1
                        if d == dt.date(1800, 1, 1):
                            sentinel_1800 += 1
                        if d == dt.date(2099, 12, 31):
                            sentinel_2099 += 1
                        d = None
                    else:
                        valid_dates += 1
                        if d > DATE_MAX_ML:
                            post_ml_max_dates += 1
            raw_imdb = row[idx["imdb_id"]].strip()
            if raw_imdb == "":
                imdb_blank += 1
                imdb_clean = ""
            elif raw_imdb == "None":
                imdb_literal_none += 1
                imdb_clean = ""
            else:
                imdb_clean = raw_imdb
            if status == "Released" and d is not None:
                released_valid += 1
                vc = parse_int_or_none(row[idx["vote_count"]])
                vc_key = vc if vc is not None else -1
                nonnull = 1 if imdb_clean else 0
                prev = best.get(id_val)
                if prev is None or (vc_key, nonnull) > (prev[0], prev[1]):
                    best[id_val] = (vc_key, nonnull, total)
    dup_dropped = released_valid - len(best)
    record_audit("00_raw/tmdb/TMDB_movie_dataset_v11.csv", total, malformed,
                 "Released + valid non-sentinel date filter; duplicate id resolved by max vote_count then non-null imdb_id")
    log(f"TMDB pass1: rows={total:,}, malformed={malformed}, released-valid={released_valid:,}, "
        f"unique ids={len(best):,}, duplicates dropped={dup_dropped:,}")
    log(f"TMDB dates: blank={blank_date:,}, invalid-nonblank={invalid_nonblank_date:,}, sentinel-low={sentinel_low:,}, "
        f"sentinel-high={sentinel_high:,} (1800-01-01={sentinel_1800:,}, 2099-12-31={sentinel_2099:,}), "
        f"valid-non-sentinel={valid_dates:,}, >2023-10-13 among valid={post_ml_max_dates:,}")
    log(f"TMDB imdb_id: blank={imdb_blank:,}, literal-None={imdb_literal_none:,}, total missing={imdb_blank + imdb_literal_none:,}")

    # Second pass: emit winners and build lookup for MovieLens join.
    out_path = CLEAN_DIR / "tmdb_release_dates.csv.gz"
    f_out, w_out = open_csv_gz_writer(out_path, TMDB_HEADER)
    lookup: Dict[int, Tuple[str, bool, bool, bool]] = {}
    total2 = 0
    written = 0
    elig12_count = 0
    elig24_count = 0
    modern_count = 0
    min_out_date: Optional[dt.date] = None
    max_out_date: Optional[dt.date] = None
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            header = next(r)
            idx = {name: i for i, name in enumerate(header)}
            for row in r:
                total2 += 1
                if len(row) != len(header):
                    continue
                id_val = parse_int_or_none(row[idx["id"]])
                if id_val is None:
                    continue
                b = best.get(id_val)
                if b is None or b[2] != total2:
                    continue
                d = parse_iso_date(row[idx["release_date"]])
                if d is None:
                    continue
                raw_imdb = row[idx["imdb_id"]].strip()
                imdb_clean = "" if raw_imdb in ("", "None") else raw_imdb
                status = row[idx["status"]].strip()
                runtime = parse_float_or_none(row[idx["runtime"]])
                vc = parse_int_or_none(row[idx["vote_count"]])
                va = parse_float_or_none(row[idx["vote_average"]])
                adult_raw = row[idx["adult"]].strip().lower()
                adult_bool = adult_raw in ("true", "1", "yes")
                lang = row[idx["original_language"]].strip()
                if lang == "None":
                    lang = ""
                genres = row[idx["genres"]].strip()
                eligible12 = DATE_MIN_ML <= d <= DATE_RQ06_12MO
                eligible24 = DATE_MIN_ML <= d <= DATE_RQ06_24MO
                modern = DATE_RQ06_MODERN_MIN <= d <= DATE_RQ06_24MO
                if eligible12:
                    elig12_count += 1
                if eligible24:
                    elig24_count += 1
                if modern:
                    modern_count += 1
                if min_out_date is None or d < min_out_date:
                    min_out_date = d
                if max_out_date is None or d > max_out_date:
                    max_out_date = d
                dstr = d.isoformat()
                lookup[id_val] = (dstr, eligible12, eligible24, modern)
                w_out.writerow([
                    id_val, imdb_clean, row[idx["title"]], status, dstr,
                    fmt_float(runtime, 8), fmt_bool(adult_bool), fmt_int(vc),
                    fmt_float(va, 8), lang, genres, fmt_bool(eligible12),
                    fmt_bool(eligible24), fmt_bool(modern),
                ])
                written += 1
    finally:
        f_out.close()
    if written != len(best):
        warn(f"TMDB written rows {written} != unique winner ids {len(best)}")
    log(f"TMDB clean written: {written:,} rows; date range {min_out_date}..{max_out_date}; "
        f"eligible RQ06 12mo={elig12_count:,}, 24mo={elig24_count:,}, modern 1996-2021={modern_count:,}")
    stats = {
        "rows_total": total, "malformed": malformed,
        "status_counts": dict(status_counts),
        "blank_release_date": blank_date, "invalid_nonblank_date": invalid_nonblank_date,
        "sentinel_low_lt_1888": sentinel_low, "sentinel_high_gt_2026_12_29": sentinel_high,
        "sentinel_1800_01_01_count": sentinel_1800, "sentinel_2099_12_31_count": sentinel_2099,
        "valid_non_sentinel_rows": valid_dates, "valid_dates_after_2023_10_13": post_ml_max_dates,
        "imdb_id_blank": imdb_blank, "imdb_id_literal_None": imdb_literal_none,
        "imdb_id_missing_total": imdb_blank + imdb_literal_none,
        "id_invalid": id_invalid,
        "released_valid_before_dedupe": released_valid,
        "unique_ids_written": len(best), "duplicate_id_rows_dropped": dup_dropped,
        "written_rows": written, "written_min_date": min_out_date.isoformat() if min_out_date else None,
        "written_max_date": max_out_date.isoformat() if max_out_date else None,
        "eligible_rq06_12mo_count": elig12_count,
        "eligible_rq06_24mo_count": elig24_count,
        "is_modern_1996_2021_count": modern_count,
    }
    return out_path, lookup, stats

def build_ml_movies_joined(
    movies: List[Tuple[int, str, str, Optional[int]]],
    links: Dict[int, Tuple[str, Optional[str], Optional[int]]],
    ml_imdb_info: Dict[str, Tuple[Any, ...]],
    tmdb_lookup: Dict[int, Tuple[str, bool, bool, bool]],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    out_path = CLEAN_DIR / "ml_movies_joined.csv.gz"
    f_out, w_out = open_csv_gz_writer(out_path, ML_JOINED_HEADER)
    n = len(movies)
    movie_ids = np.empty(n, dtype=np.int64)
    release_ord = np.full(n, -1, dtype=np.int32)
    imdb_hits = 0
    tmdb_hits = 0
    tmdb_elig12 = 0
    tmdb_elig24 = 0
    tmdb_modern = 0
    ml_year_present = 0
    year_agree = 0
    year_disagree = 0
    year_one_missing = 0
    tconst_count = 0
    tmdb_id_count = 0
    try:
        for idx, (mid, title, genres, ml_year) in enumerate(movies):
            movie_ids[idx] = mid
            imdb_raw, tconst, tmdb_id = links.get(mid, ("", None, None))
            if tconst is not None:
                tconst_count += 1
            if tmdb_id is not None:
                tmdb_id_count += 1
            if ml_year is not None:
                ml_year_present += 1
            imdb = ml_imdb_info.get(tconst) if tconst is not None else None
            if imdb is not None:
                imdb_hits += 1
                (i_start, i_runtime, i_adult, i_genres, i_avg, i_votes, i_titletype) = imdb
            else:
                i_start = i_runtime = i_adult = i_genres = i_avg = i_votes = None
                i_titletype = None
            tmdb = tmdb_lookup.get(tmdb_id) if tmdb_id is not None else None
            if tmdb is not None:
                tmdb_hits += 1
                t_date, t_e12, t_e24, t_modern = tmdb
                if t_e12:
                    tmdb_elig12 += 1
                    release_ord[idx] = dt.date.fromisoformat(t_date).toordinal()
                if t_e24:
                    tmdb_elig24 += 1
                if t_modern:
                    tmdb_modern += 1
            else:
                t_date = None
                t_e12 = t_e24 = t_modern = False

            gs = (genres or "").strip()
            if gs == "" or gs == "(no genres listed)":
                ml_gcount = 0
            else:
                ml_gcount = len([x for x in gs.split("|") if x.strip()])
            ml_single = (ml_gcount == 1)
            if i_genres:
                imdb_gcount = len([x for x in i_genres.split(",") if x.strip()])
            else:
                imdb_gcount = 0
            imdb_single = (imdb_gcount == 1)

            if ml_year is not None or i_start is not None:
                if ml_year is not None and i_start is not None:
                    if int(ml_year) == int(i_start):
                        year_agree += 1
                    else:
                        year_disagree += 1
                else:
                    year_one_missing += 1

            w_out.writerow([
                mid, title, genres, fmt_int(ml_year), imdb_raw, tconst or "", fmt_int(tmdb_id),
                fmt_int(i_start), fmt_float(i_runtime, 8), fmt_int(i_adult), i_genres or "",
                fmt_float(i_avg, 8), fmt_int(i_votes), i_titletype or "",
                t_date or "", "Released" if tmdb is not None else "",
                fmt_bool(t_e12) if tmdb is not None else "",
                fmt_bool(t_e24) if tmdb is not None else "",
                fmt_bool(t_modern) if tmdb is not None else "",
                ml_gcount, fmt_bool(ml_single), imdb_gcount, fmt_bool(imdb_single),
            ])
    finally:
        f_out.close()

    max_mid = int(movie_ids.max()) if n else 0
    mid_to_idx = np.full(max_mid + 1, -1, dtype=np.int32)
    for i, mid in enumerate(movie_ids):
        mid_to_idx[int(mid)] = i

    total = n
    stats = {
        "catalog_rows": total,
        "ml_year_present": ml_year_present,
        "tconst_constructed": tconst_count,
        "tmdb_id_nonnull": tmdb_id_count,
        "imdb_feature_movie_matches": imdb_hits,
        "imdb_match_rate_pct_of_catalog": round(100.0 * imdb_hits / total, 2) if total else None,
        "tmdb_clean_release_matches": tmdb_hits,
        "tmdb_match_rate_pct_of_catalog": round(100.0 * tmdb_hits / total, 2) if total else None,
        "tmdb_match_rate_pct_of_linked_tmdbId": round(100.0 * tmdb_hits / tmdb_id_count, 2) if tmdb_id_count else None,
        "tmdb_eligible_rq06_12mo_movies": tmdb_elig12,
        "tmdb_eligible_rq06_24mo_movies": tmdb_elig24,
        "tmdb_modern_1996_2021_movies": tmdb_modern,
        "year_agree_with_imdb_startYear": year_agree,
        "year_disagree_with_imdb_startYear": year_disagree,
        "year_one_side_missing": year_one_missing,
        "out_size_bytes": file_size(out_path),
    }
    log(f"MovieLens joined: catalog={total:,}; tconst constructed={tconst_count:,}; "
        f"IMDb movie matches={imdb_hits:,} ({stats['imdb_match_rate_pct_of_catalog']}% of catalog); "
        f"TMDb clean-release matches={tmdb_hits:,} ({stats['tmdb_match_rate_pct_of_catalog']}% of catalog, "
        f"{stats['tmdb_match_rate_pct_of_linked_tmdbId']}% of linked tmdbId); "
        f"RQ06 eligible 12mo={tmdb_elig12:,}, 24mo={tmdb_elig24:,}")
    log(f"MovieLens title-year backup comparison: agree={year_agree:,}, disagree={year_disagree:,}, one-missing={year_one_missing:,}")
    return stats, movie_ids, mid_to_idx, release_ord

def stream_ratings(
    ratings_path: Path,
    release_ord: np.ndarray,
    mid_to_idx: np.ndarray,
    n_movies: int,
) -> Dict[str, Any]:
    CHUNK_ROWS = 1_000_000
    min_ts = np.full(n_movies, np.iinfo(np.int64).max, dtype=np.int64)
    max_ts = np.full(n_movies, -1, dtype=np.int64)
    hist = [[0] * 10 for _ in range(n_movies)]
    year_hist = np.zeros(n_movies * YEAR_OFFSETS * 10, dtype=np.int32)
    month_hist = np.zeros(n_movies * 24 * 10, dtype=np.int32)
    neg_lag_movies = np.zeros(n_movies, dtype=bool)

    year_axis = list(range(1990, 2031))
    year_bounds = [calendar.timegm((y, 1, 1, 0, 0, 0)) for y in year_axis]
    br = bisect.bisect_right
    total = malformed = unknown_movies = bad_rating = out_of_year_range = 0
    neg_lag = post24 = monthly_included = 0
    chunks = 0
    max_mid = len(mid_to_idx) - 1

    t_start = time.perf_counter()
    with open(ratings_path, "r", encoding="utf-8", newline="") as f:
        header_line = f.readline().strip()
        if header_line != "userId,movieId,rating,timestamp":
            warn(f"Unexpected ratings.csv header: {header_line!r}")
        while True:
            chunk_n = 0
            for line in itertools.islice(f, CHUNK_ROWS):
                chunk_n += 1
                total += 1
                parts = line.split(",")
                if len(parts) != 4:
                    malformed += 1
                    continue
                mid = int(parts[1])
                idx = int(mid_to_idx[mid]) if 0 <= mid <= max_mid else -1
                if idx < 0:
                    unknown_movies += 1
                    continue
                r = float(parts[2])
                b = int(round(r * 2.0)) - 1
                if b < 0 or b > 9:
                    bad_rating += 1
                    continue
                ts = int(parts[3])
                hist[idx][b] += 1
                if ts < min_ts[idx]:
                    min_ts[idx] = ts
                if ts > max_ts[idx]:
                    max_ts[idx] = ts
                yi = br(year_bounds, ts) - 1
                if 0 <= yi < len(year_axis):
                    y = year_axis[yi]
                    if ML_MIN_YEAR <= y <= ML_MAX_YEAR:
                        year_hist[((idx * YEAR_OFFSETS) + (y - ML_MIN_YEAR)) * 10 + b] += 1
                    else:
                        out_of_year_range += 1
                else:
                    out_of_year_range += 1
                ro = int(release_ord[idx])
                if ro >= 0:
                    dsr = (ts // 86400 + EPOCH_ORDINAL) - ro
                    if dsr < 0:
                        neg_lag += 1
                        neg_lag_movies[idx] = True
                    else:
                        month = dsr // 30 + 1
                        if month <= 24:
                            month_hist[((idx * 24) + (month - 1)) * 10 + b] += 1
                            monthly_included += 1
                        else:
                            post24 += 1
            if chunk_n == 0:
                break
            chunks += 1
            if chunks % 4 == 0:
                log(f"  ratings progress: {total:,} rows in {time.perf_counter() - t_start:.1f}s, "
                    f"chunks={chunks}, neg_lag={neg_lag:,}")

    if bad_rating != 0:
        raise AssertionError(f"Out-of-range rating bins detected: {bad_rating}")
    if total != EXPECTED_RAW_ROWS["01_extracted/movielens/ml-32m/ratings.csv"]:
        warn(f"ratings.csv row count {total} != expected 32000204")
    record_audit("01_extracted/movielens/ml-32m/ratings.csv", total, malformed,
                 "streamed in 1,000,000-row chunks; exact discrete bin idx=int(round(r*2))-1; bad bins asserted zero")
    elapsed = time.perf_counter() - t_start
    log(f"ratings streamed: {total:,} rows in {elapsed:.1f}s, malformed={malformed}, unknown_movieIds={unknown_movies}, "
        f"bad_bins={bad_rating}, out_of_year_range={out_of_year_range}, neg_lag={neg_lag:,}, post24={post24:,}, "
        f"monthly_included={monthly_included:,}")
    return {
        "hist": hist,
        "min_ts": min_ts,
        "max_ts": max_ts,
        "year_hist": year_hist,
        "month_hist": month_hist,
        "stats": {
            "ratings_rows": total, "malformed": malformed, "unknown_movies": unknown_movies,
            "bad_rating_bins": bad_rating, "out_of_year_range": out_of_year_range,
            "negative_lag_ratings": neg_lag,
            "negative_lag_movies": int(neg_lag_movies.sum()),
            "ratings_excluded_after_month24": post24,
            "ratings_in_months_1_24_eligible_movies": monthly_included,
            "stream_seconds": round(elapsed, 2),
            "chunks_of_1m": chunks,
        },
    }


def write_ml_year_hists(year_hist: np.ndarray, movie_ids: np.ndarray) -> Tuple[Path, int]:
    out_path = CLEAN_DIR / "ml_movie_year_hists.csv.gz"
    n = len(movie_ids)
    sums = year_hist.reshape(n, YEAR_OFFSETS, 10).sum(axis=2)
    f_out, w_out = open_csv_gz_writer(out_path, ML_YEAR_HIST_HEADER)
    rows_written = 0
    try:
        nz = np.argwhere(sums > 0)
        for idx, yi in nz:
            idx = int(idx)
            yi = int(yi)
            base = (idx * YEAR_OFFSETS + yi) * 10
            counts = year_hist[base:base + 10]
            w_out.writerow([int(movie_ids[idx]), ML_MIN_YEAR + yi, int(sums[idx, yi]),
                            *[int(x) for x in counts]])
            rows_written += 1
    finally:
        f_out.close()
    log(f"ml_movie_year_hists written: {rows_written:,} (movieId, rating_year) rows")
    return out_path, rows_written


def finalize_rq06_write(
    month_hist: np.ndarray,
    movie_ids: np.ndarray,
    release_ord: np.ndarray,
    stream_stats: Dict[str, Any],
) -> Tuple[Path, Dict[str, Any]]:
    out_path = CLEAN_DIR / "rq06_monthly_hists.csv.gz"
    n = len(movie_ids)
    month_sums = month_hist.reshape(n, 24, 10).sum(axis=2)  # shape (N, 24)
    total_1_12 = month_sums[:, :12].sum(axis=1)
    total_1_24 = month_sums.sum(axis=1)
    eligible_mask = release_ord >= 0
    survivors_mask = total_1_12 >= 10
    survivors_idx = np.nonzero(survivors_mask)[0]
    month1 = month_sums[:, 0]
    stats = {
        "eligible_rq06_12mo_movies": int(eligible_mask.sum()),
        "eligible_movies_with_any_month_1_24_rating": int(((total_1_24 > 0) & eligible_mask).sum()),
        "movies_with_any_month_1_12_rating": int(((total_1_12 > 0) & eligible_mask).sum()),
        "movies_surviving_ge10_ratings_months1_12": int(survivors_mask.sum()),
        "movies_month1_ge10": int((month1 >= 10).sum()),
        "movies_month1_ge20": int((month1 >= 20).sum()),
        "movies_month1_ge30": int((month1 >= 30).sum()),
        "movies_cumulative_month12_ge100": int((total_1_12 >= 100).sum()),
        "movies_month12_bin_nonzero": int((month_sums[:, 11] > 0).sum()),
        **stream_stats,
    }
    f_out, w_out = open_csv_gz_writer(out_path, RQ06_MONTH_HIST_HEADER)
    rows_written = 0
    try:
        for idx in survivors_idx:
            idx = int(idx)
            for m in range(24):
                nv = int(month_sums[idx, m])
                if nv <= 0:
                    continue
                base = (idx * 24 + m) * 10
                counts = month_hist[base:base + 10]
                w_out.writerow([int(movie_ids[idx]), m + 1, nv, *[int(x) for x in counts]])
                rows_written += 1
    finally:
        f_out.close()
    stats["monthly_hist_rows_written"] = rows_written
    log(f"RQ06 monthly hists: survivors(>=10 ratings months1-12)={stats['movies_surviving_ge10_ratings_months1_12']:,}; "
        f"month1>=20: {stats['movies_month1_ge20']:,}, month1>=30: {stats['movies_month1_ge30']:,}, "
        f"cumulative month12>=100: {stats['movies_cumulative_month12_ge100']:,}; rows={rows_written:,}")
    return out_path, stats

def write_ml_film_metrics(
    hist: List[List[int]],
    min_ts: np.ndarray,
    max_ts: np.ndarray,
    mid_to_idx: np.ndarray,
    joined_path: Path,
    movie_ids: np.ndarray,
    n_catalog: int,
) -> Tuple[Path, Dict[str, Any]]:
    out_path = CLEAN_DIR / "ml_film_metrics.csv.gz"
    joined_rows: List[Optional[Dict[str, str]]] = [None] * n_catalog
    loaded = 0
    with gzip.open(joined_path, "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            mid = int(row["movieId"])
            if 0 <= mid < len(mid_to_idx):
                idx = int(mid_to_idx[mid])
                if idx >= 0:
                    joined_rows[idx] = row
                    loaded += 1
    if loaded != n_catalog:
        warn(f"ml_film_metrics metadata load: {loaded} != catalog {n_catalog}")

    f_out, w_out = open_csv_gz_writer(out_path, ML_FILM_METRICS_HEADER)
    rated = 0
    ge100 = ge500 = ge1000 = ge5000 = 0
    try:
        for idx in range(n_catalog):
            counts = hist[idx]
            n = int(sum(counts))
            if n <= 0:
                continue
            rated += 1
            if n >= 100:
                ge100 += 1
            if n >= 500:
                ge500 += 1
            if n >= 1000:
                ge1000 += 1
            if n >= 5000:
                ge5000 += 1
            mean_v = M.mean_from_hist(counts)
            std_v = M.std_from_hist(counts, ddof=1)
            skew_v = M.skewness_adj_fp_from_hist(counts)
            ext = M.extreme_share_from_hist(counts)
            trim = M.trimmed_stats_from_hist(counts)
            gini_v = M.gini_simpson_unrescaled_from_hist(counts)
            ent_v = M.shannon_entropy_normalized_from_hist(counts, k=10)
            med_v = M.median_from_hist(counts)
            mn = int(min_ts[idx])
            mx = int(max_ts[idx])
            mn_utc = dt.datetime.fromtimestamp(mn, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            mx_utc = dt.datetime.fromtimestamp(mx, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            meta_row = joined_rows[idx]
            if meta_row is None:
                meta_vals = [""] * len(ML_JOINED_META_COLS)
            else:
                meta_vals = [meta_row.get(c, "") for c in ML_JOINED_META_COLS]
            w_out.writerow([
                int(movie_ids[idx]), n, *[int(x) for x in counts],
                fmt_float(mean_v, 12), fmt_float(std_v, 12), fmt_float(skew_v, 12),
                fmt_float(ext["low_share"], 12), fmt_float(ext["high_share"], 12),
                fmt_float(ext["total_extreme_share"], 12),
                fmt_float(trim["mean"], 12), fmt_float(trim["std"], 12),
                fmt_float(trim["skewness"], 12),
                fmt_float(gini_v, 12), fmt_float(ent_v, 12), fmt_float(med_v, 12),
                mn, mx, mn_utc, mx_utc,
                *meta_vals,
            ])
    finally:
        f_out.close()
    stats = {
        "rated_movies": rated,
        "catalog_movies_unrated": n_catalog - rated,
        "rated_movies_ge_100": ge100,
        "rated_movies_ge_500": ge500,
        "rated_movies_ge_1000": ge1000,
        "rated_movies_ge_5000": ge5000,
    }
    log(f"ml_film_metrics written: rated movies={rated:,} of {n_catalog:,} catalog "
        f"(unrated={n_catalog - rated:,}); >=100={ge100:,}, >=500={ge500:,}, >=1000={ge1000:,}, >=5000={ge5000:,}")
    return out_path, stats

def build_rq03_actor_features(
    target_tconst: List[str],
    target_titles: List[str],
    target_years_list: List[int],
    target_votes_list: List[int],
    target_avgs_list: List[float],
    target_index: Dict[str, int],
) -> Dict[str, Any]:
    """Build leak-free actor prominence features using strictly prior release years.

    Universe: target IMDb movies (titleType=='movie', valid startYear<=2026,
    has genres, non-null averageRating and numVotes). Filtered principals:
    category in {actor, actress}, ordering <= 5. Prior-year prominence uses only
    credits from target movies with startYear strictly less than the current
    movie's startYear. The same target-movie universe defines the catalog-level
    cumulative actor credit totals.
    """
    n_target = len(target_tconst)
    tyears = np.asarray(target_years_list, dtype=np.int32)
    tvotes = np.asarray(target_votes_list, dtype=np.int64)
    tavgs = np.asarray(target_avgs_list, dtype=np.float64)
    REC = struct.Struct("<IIB")
    tmp_bin = TMP_DIR / "rq03_credits.bin"

    actor_to_id: Dict[str, int] = {}
    actor_nconsts: List[str] = []
    actor_year: Dict[int, List[float]] = {}
    movie_has_credit = bytearray(n_target)
    credits_kept = 0
    total = 0
    malformed = 0
    progress_step = 20_000_000
    next_progress = progress_step
    buf = bytearray()
    t0 = time.perf_counter()

    f_princ, r_princ, header_p = read_tsv_gz_reader(PATHS["imdb_principals"])
    idx_p = {name: i for i, name in enumerate(header_p)}
    ncol_p = len(header_p)
    for c in ("tconst", "ordering", "nconst", "category"):
        if c not in idx_p:
            raise ValueError(f"Missing column {c} in title.principals header")
    with open(tmp_bin, "wb") as f_tmp:
        try:
            for row in r_princ:
                total += 1
                if total >= next_progress:
                    log(f"  title.principals progress: {total:,} rows, credits kept={credits_kept:,}, "
                        f"actors={len(actor_nconsts):,}, elapsed={time.perf_counter() - t0:.1f}s")
                    next_progress += progress_step
                if len(row) != ncol_p:
                    malformed += 1
                    continue
                midx = target_index.get(row[idx_p["tconst"]])
                if midx is None:
                    continue
                cat = row[idx_p["category"]]
                if cat != "actor" and cat != "actress":
                    continue
                try:
                    ordering = int(row[idx_p["ordering"]])
                except Exception:
                    continue
                if ordering < 1 or ordering > 5:
                    continue
                nconst = row[idx_p["nconst"]]
                if not nconst or nconst == r"\N":
                    continue
                aid = actor_to_id.get(nconst)
                if aid is None:
                    aid = len(actor_nconsts)
                    actor_to_id[nconst] = aid
                    actor_nconsts.append(nconst)
                code = ordering | (16 if cat == "actress" else 0)
                buf += REC.pack(midx, aid, code)
                if len(buf) >= (1 << 20):
                    f_tmp.write(buf)
                    buf.clear()
                movie_has_credit[midx] = 1
                credits_kept += 1
                yr = int(tyears[midx])
                v = int(tvotes[midx])
                av = float(tavgs[midx])
                key = aid * 10000 + yr
                cell = actor_year.get(key)
                if cell is None:
                    actor_year[key] = [1, v, v * av]
                else:
                    cell[0] += 1
                    cell[1] += v
                    cell[2] += v * av
        finally:
            f_princ.close()
        if buf:
            f_tmp.write(buf)
            buf.clear()

    record_audit("00_raw/imdb/title.principals.tsv.gz", total, malformed,
                 "TSV quoting=csv.QUOTE_NONE; filtered to RQ03 target movies, actor/actress, ordering<=5")
    log(f"title.principals streamed: {total:,} rows, malformed={malformed:,}, credits kept={credits_kept:,}, "
        f"unique actors={len(actor_nconsts):,}, elapsed={time.perf_counter() - t0:.1f}s")

    movies_covered = int(sum(movie_has_credit))
    target_index.clear()  # release large lookup dictionary; no longer needed
    del movie_has_credit

    # Strictly shifted prior-year cumulative actor prominence.
    keys_sorted = sorted(actor_year.keys())
    cur_aid = -1
    cum_c = 0
    cum_v = 0
    cum_w = 0.0
    for key in keys_sorted:
        aid = key // 10000
        if aid != cur_aid:
            cur_aid = aid
            cum_c = 0
            cum_v = 0
            cum_w = 0.0
        c, v, w = actor_year[key]
        prior_avg = (cum_w / cum_v) if cum_v > 0 else float("nan")
        actor_year[key] = (cum_c, cum_v, prior_avg)
        cum_c += int(c)
        cum_v += int(v)
        cum_w += float(w)
    del keys_sorted
    log(f"RQ03 prior-year prominence computed for {len(actor_nconsts):,} actors; "
        f"movie coverage={movies_covered:,}/{n_target:,}")

    # Load primaryName only for actors appearing in filtered credits.
    names: List[str] = [""] * len(actor_nconsts)
    names_matched = 0
    name_total = 0
    name_malformed = 0
    f_names, r_names, header_n = read_tsv_gz_reader(PATHS["imdb_names"])
    idx_n = {name: i for i, name in enumerate(header_n)}
    ncol_n = len(header_n)
    try:
        for row in r_names:
            name_total += 1
            if len(row) != ncol_n:
                name_malformed += 1
                continue
            aid = actor_to_id.get(row[idx_n["nconst"]])
            if aid is not None:
                raw_name = clean_imdb_text(row[idx_n["primaryName"]])
                if raw_name is not None:
                    names[aid] = raw_name
                    names_matched += 1
    finally:
        f_names.close()
    record_audit("00_raw/imdb/name.basics.tsv.gz", name_total, name_malformed,
                 "TSV quoting=csv.QUOTE_NONE; primaryName joined only for filtered RQ03 actor nconsts")
    log(f"name.basics streamed: {name_total:,} rows, malformed={name_malformed:,}; "
        f"primaryName matched for {names_matched:,}/{len(actor_nconsts):,} filtered actors")
    actor_to_id.clear()
    del actor_to_id

    # Movie-level aggregate arrays.
    cnt3 = np.zeros(n_target, dtype=np.int32)
    sum_v3 = np.zeros(n_target, dtype=np.int64)
    max_v3 = np.full(n_target, -1, dtype=np.int64)
    sum_c3 = np.zeros(n_target, dtype=np.int64)
    max_c3 = np.full(n_target, -1, dtype=np.int64)
    cnt5 = np.zeros(n_target, dtype=np.int32)
    sum_v5 = np.zeros(n_target, dtype=np.int64)
    max_v5 = np.full(n_target, -1, dtype=np.int64)
    sum_c5 = np.zeros(n_target, dtype=np.int64)
    max_c5 = np.full(n_target, -1, dtype=np.int64)
    lead_aid = np.full(n_target, -1, dtype=np.int64)
    lead_pc = np.zeros(n_target, dtype=np.int64)
    lead_pv = np.zeros(n_target, dtype=np.int64)
    lead_pw = np.full(n_target, np.nan, dtype=np.float64)

    credits_out = CLEAN_DIR / "rq03_actor_credits.csv.gz"
    fcred, wcred = open_csv_gz_writer(credits_out, RQ03_CREDITS_HEADER)
    records_read = 0
    try:
        with open(tmp_bin, "rb") as f_tmp:
            while True:
                data = f_tmp.read(REC.size * 200_000)
                if not data:
                    break
                for midx, aid, code in REC.iter_unpack(data):
                    records_read += 1
                    ordering = code & 15
                    cat = "actress" if (code & 16) else "actor"
                    yr = int(tyears[midx])
                    key = int(aid) * 10000 + yr
                    pc, pv, pavg = actor_year[key]
                    pv = int(pv)
                    pc = int(pc)
                    cnt5[midx] += 1
                    sum_v5[midx] += pv
                    sum_c5[midx] += pc
                    if pv > max_v5[midx]:
                        max_v5[midx] = pv
                    if pc > max_c5[midx]:
                        max_c5[midx] = pc
                    if ordering <= 3:
                        cnt3[midx] += 1
                        sum_v3[midx] += pv
                        sum_c3[midx] += pc
                        if pv > max_v3[midx]:
                            max_v3[midx] = pv
                        if pc > max_c3[midx]:
                            max_c3[midx] = pc
                    if ordering == 1 and lead_aid[midx] < 0:
                        lead_aid[midx] = aid
                        lead_pc[midx] = pc
                        lead_pv[midx] = pv
                        lead_pw[midx] = pavg
                    wcred.writerow([
                        target_tconst[midx], actor_nconsts[aid], names[aid], cat,
                        ordering, yr, pc, pv, fmt_float(pavg, 8),
                    ])
    finally:
        fcred.close()
    try:
        tmp_bin.unlink()
    except Exception:
        pass
    log(f"RQ03 credits pass2: {records_read:,} credit records; temporary file removed")

    feat_out = CLEAN_DIR / "rq03_actor_features.csv.gz"
    ffeat, wfeat = open_csv_gz_writer(feat_out, RQ03_ACTOR_FEATURES_HEADER)
    top_sanity: List[Tuple[int, Dict[str, Any]]] = []
    movies_top3 = movies_top5 = movies_lead = 0
    try:
        for idx in range(n_target):
            c3 = int(cnt3[idx])
            c5 = int(cnt5[idx])
            if c3 > 0:
                movies_top3 += 1
            if c5 > 0:
                movies_top5 += 1
            la = int(lead_aid[idx])
            if la >= 0:
                movies_lead += 1
            top_name = names[la] if la >= 0 else ""
            mv3 = (int(sum_v3[idx]) / c3) if c3 > 0 else float("nan")
            mc3 = (int(sum_c3[idx]) / c3) if c3 > 0 else float("nan")
            mv5 = (int(sum_v5[idx]) / c5) if c5 > 0 else float("nan")
            mc5 = (int(sum_c5[idx]) / c5) if c5 > 0 else float("nan")
            row = [
                target_tconst[idx], target_titles[idx], int(tyears[idx]),
                int(tvotes[idx]), fmt_float(tavgs[idx], 8),
                c3,
                int(max_v3[idx]) if c3 > 0 else "",
                fmt_float(mv3, 8),
                int(max_c3[idx]) if c3 > 0 else "",
                fmt_float(mc3, 8),
                c5,
                int(max_v5[idx]) if c5 > 0 else "",
                fmt_float(mv5, 8),
                int(max_c5[idx]) if c5 > 0 else "",
                fmt_float(mc5, 8),
                top_name,
                int(lead_pc[idx]) if la >= 0 else "",
                int(lead_pv[idx]) if la >= 0 else "",
                fmt_float(lead_pw[idx], 8) if la >= 0 else "",
            ]
            wfeat.writerow(row)
            if la >= 0 and int(lead_pv[idx]) > 0:
                rec = {
                    "tconst": target_tconst[idx], "title": target_titles[idx],
                    "startYear": int(tyears[idx]), "numVotes": int(tvotes[idx]),
                    "averageRating": float(tavgs[idx]), "top_billed_actor_name": top_name,
                    "lead_prior_credits": int(lead_pc[idx]),
                    "lead_prior_votes": int(lead_pv[idx]),
                    "lead_prior_weighted_avg_rating": float(lead_pw[idx]) if not math.isnan(float(lead_pw[idx])) else None,
                }
                if len(top_sanity) < 5:
                    top_sanity.append((int(tvotes[idx]), rec))
                    top_sanity.sort(key=lambda x: x[0], reverse=True)
                elif int(tvotes[idx]) > top_sanity[-1][0]:
                    top_sanity[-1] = (int(tvotes[idx]), rec)
                    top_sanity.sort(key=lambda x: x[0], reverse=True)
    finally:
        ffeat.close()
    top_sanity_records = [r for _, r in sorted(top_sanity, key=lambda x: x[0], reverse=True)]
    stats = {
        "target_movies_universe": n_target,
        "principals_rows_scanned": total,
        "principals_malformed": malformed,
        "actor_credit_rows_kept": credits_kept,
        "unique_actors": len(actor_nconsts),
        "actors_primaryName_matched": names_matched,
        "actors_primaryName_missing": len(actor_nconsts) - names_matched,
        "target_movies_with_any_top5_credit": movies_covered,
        "target_movies_without_top5_credit": n_target - movies_covered,
        "movies_with_top3_credits": movies_top3,
        "movies_with_top5_credits": movies_top5,
        "movies_with_lead_ordering1": movies_lead,
        "name_basics_rows_scanned": name_total,
        "name_basics_malformed": name_malformed,
        "top5_sanity_rows": top_sanity_records,
    }
    log(f"RQ03 features written: movies={n_target:,}, credits={credits_kept:,}, unique actors={stats['unique_actors']:,}, "
        f"movies covered={movies_covered:,} ({100.0 * movies_covered / n_target if n_target else 0:.2f}%), "
        f"missing primaryName actors={stats['actors_primaryName_missing']:,}")
    return stats

def _audit_rows(key: str) -> int:
    return int(STATS.get("audits", {}).get(key, {}).get("rows_excl_header", 0))


def build_table1_rows() -> List[Dict[str, Any]]:
    imdb = STATS["imdb"]
    attr = imdb["attrition"]
    tmdb = STATS["tmdb"]
    mlj = STATS["ml_join"]
    r01 = STATS["rq01"]
    r03 = STATS["rq03"]
    rat = STATS["ratings"]
    met = STATS["metrics"]
    lb = STATS["letterboxd"]
    rt_aud = STATS["rt_audit"]
    audits = STATS["audits"]

    def status_note(key: str, extra: str) -> str:
        a = audits.get(key, {})
        return f"Verified; SHA-256 matched Phase 1; exact rows={a.get('rows_excl_header', 0):,} (excl. header); malformed/short={a.get('malformed_or_short_rows', 0)}; {extra}"

    rows = [
        {
            "Source": "IMDb title.basics",
            "File(s)": "00_raw\\imdb\\title.basics.tsv.gz",
            "Raw Size (Bytes)": file_size(PATHS["imdb_basics"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/imdb/title.basics.tsv.gz"),
            "Filtered/Eligible Rows": f"{attr['movies_titleType']:,} movie titles; {attr['movies_non_adult']:,} non-adult; {attr['non_adult_valid_year_and_genres']:,} non-adult with valid year & genres",
            "Coverage / Cutoff": "titleType=='movie'; startYear <= 2026; runtime 40-240 flagged; isAdult retained plus is_non_adult flag",
            "Status / Key Note": status_note("00_raw/imdb/title.basics.tsv.gz", "TSV read with quoting=3 equivalent (csv.QUOTE_NONE), na_values=\\N"),
        },
        {
            "Source": "IMDb title.ratings",
            "File(s)": "00_raw\\imdb\\title.ratings.tsv.gz",
            "Raw Size (Bytes)": file_size(PATHS["imdb_ratings"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/imdb/title.ratings.tsv.gz"),
            "Filtered/Eligible Rows": f"{imdb['ratings_join_matches']:,} IMDb movie rows joined to ratings; {attr['has_ratings']:,} non-adult valid-year+genre movies with ratings; >=100 votes={attr['numVotes_ge_100']:,}, >=500={attr['numVotes_ge_500']:,}, >=1000={attr['numVotes_ge_1000']:,}, >=5000={attr['numVotes_ge_5000']:,}",
            "Coverage / Cutoff": "tconst join to title.basics; rating 1-10; numVotes thresholds logged",
            "Status / Key Note": status_note("00_raw/imdb/title.ratings.tsv.gz", "TSV quoting=3 equivalent"),
        },
        {
            "Source": "IMDb title.principals",
            "File(s)": "00_raw\\imdb\\title.principals.tsv.gz",
            "Raw Size (Bytes)": file_size(PATHS["imdb_principals"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/imdb/title.principals.tsv.gz"),
            "Filtered/Eligible Rows": f"{r03['actor_credit_rows_kept']:,} actor/actress credits (ordering<=5) for {r03['target_movies_universe']:,} target movies; {r03['target_movies_with_any_top5_credit']:,} movies covered",
            "Coverage / Cutoff": "RQ03 target movies: valid startYear<=2026, genres, non-null avgRating/numVotes; prior-year prominence strictly excludes current/future years",
            "Status / Key Note": status_note("00_raw/imdb/title.principals.tsv.gz", "actor/actress only; ordering<=5; quoting=3 equivalent"),
        },
        {
            "Source": "IMDb name.basics",
            "File(s)": "00_raw\\imdb\\name.basics.tsv.gz",
            "Raw Size (Bytes)": file_size(PATHS["imdb_names"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/imdb/name.basics.tsv.gz"),
            "Filtered/Eligible Rows": f"{r03['actors_primaryName_matched']:,} primaryName matches for {r03['unique_actors']:,} unique filtered actors ({r03['actors_primaryName_missing']:,} missing)",
            "Coverage / Cutoff": "name.basics read only to join primaryName for nconsts appearing in RQ03 filtered credits",
            "Status / Key Note": status_note("00_raw/imdb/name.basics.tsv.gz", "TSV quoting=3 equivalent"),
        },
        {
            "Source": "MovieLens ratings",
            "File(s)": "01_extracted\\movielens\\ml-32m\\ratings.csv (from 00_raw\\movielens\\ml-32m.zip)",
            "Raw Size (Bytes)": file_size(PATHS["ml_ratings"]),
            "Raw Data Rows (excl. header)": _audit_rows("01_extracted/movielens/ml-32m/ratings.csv"),
            "Filtered/Eligible Rows": f"{met['rated_movies']:,} unique rated movies of {mlj['catalog_rows']:,} catalog rows; movies >=100 ratings={met['rated_movies_ge_100']:,}, >=500={met['rated_movies_ge_500']:,}, >=1000={met['rated_movies_ge_1000']:,}; exact 10-bin histograms saved",
            "Coverage / Cutoff": f"{CUT['movielens_min_utc']} to {CUT['movielens_max_utc']} UTC; ratings 0.5-5.0 half-star bins; negative-lag RQ06 ratings excluded from month bins",
            "Status / Key Note": status_note("01_extracted/movielens/ml-32m/ratings.csv", "streamed in 1,000,000-row chunks; zero out-of-range rating bins asserted; bad_bins=" + str(rat['bad_rating_bins'])),
        },
        {
            "Source": "MovieLens movies",
            "File(s)": "01_extracted\\movielens\\ml-32m\\movies.csv",
            "Raw Size (Bytes)": file_size(PATHS["ml_movies"]),
            "Raw Data Rows (excl. header)": _audit_rows("01_extracted/movielens/ml-32m/movies.csv"),
            "Filtered/Eligible Rows": f"{mlj['catalog_rows']:,} catalog rows; {mlj['ml_year_present']:,} trailing (YYYY) release years parsed; {met['catalog_movies_unrated']:,} catalog films have zero ratings",
            "Coverage / Cutoff": "movieId joins ratings; genres pipe-separated; ml_release_year parsed from trailing title '(YYYY)' as backup to IMDb startYear",
            "Status / Key Note": status_note("01_extracted/movielens/ml-32m/movies.csv", "title-year agreement with IMDb=" + f"{mlj['year_agree_with_imdb_startYear']:,} agree / {mlj['year_disagree_with_imdb_startYear']:,} disagree"),
        },
        {
            "Source": "MovieLens links",
            "File(s)": "01_extracted\\movielens\\ml-32m\\links.csv",
            "Raw Size (Bytes)": file_size(PATHS["ml_links"]),
            "Raw Data Rows (excl. header)": _audit_rows("01_extracted/movielens/ml-32m/links.csv"),
            "Filtered/Eligible Rows": f"{mlj['tconst_constructed']:,} tconst constructed; {mlj['imdb_feature_movie_matches']:,} IMDb movie matches; {mlj['tmdb_clean_release_matches']:,} TMDb clean Released-date matches; tmdbId nulls={STATS['ml_static']['tmdb_id_nulls']}",
            "Coverage / Cutoff": "imdbId read as str -> tconst='tt'+zfill(7); tmdbId nullable Int64; TMDb joined via links.tmdbId -> TMDB.id (not TMDB.imdb_id)",
            "Status / Key Note": status_note("01_extracted/movielens/ml-32m/links.csv", "leading-zero imdbIds preserved; tmdbId missing rows stay blank"),
        },
        {
            "Source": "Letterboxd metadata-only",
            "File(s)": "00_raw\\letterboxd\\letterboxd_movies_dataset.csv",
            "Raw Size (Bytes)": file_size(PATHS["letterboxd_meta"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/letterboxd/letterboxd_movies_dataset.csv"),
            "Filtered/Eligible Rows": f"0 rating rows; {lb['rows']:,} metadata rows ({lb['columns']} columns); has_ratings=false",
            "Coverage / Cutoff": f"raw year range {lb['year_min']}..{lb['year_max']}; no rating/vote/review columns; rated gsimonx37 drop-in absent",
            "Status / Key Note": "WARNING metadata/genre only; do NOT use for cross-platform rating comparison. Rated drop-in expected under 00_raw\\letterboxd\\rated\\ (letterboxd_rated=null).",
        },
        {
            "Source": "Rotten Tomatoes movies",
            "File(s)": "01_extracted\\rotten_tomatoes\\rotten_tomatoes_movies.csv (from 00_raw\\rotten_tomatoes\\rotten_tomatoes_movies.csv.zip)",
            "Raw Size (Bytes)": file_size(PATHS["rotten_tomatoes"]),
            "Raw Data Rows (excl. header)": _audit_rows("01_extracted/rotten_tomatoes/rotten_tomatoes_movies.csv"),
            "Filtered/Eligible Rows": f"{r01['cutoff_le_2019_rows']:,} rows with release_year<=2019; {r01['cutoff_le_2019_unique_keys']:,} unique title+year keys <=2019; {r01['imdb_2platform_exact_1to1_le2019_all_imdb_movies']:,} exact 1-to-1 IMDb matches (all IMDb movies; {r01['imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies']:,} non-adult); audience>=50={r01['audience_count_ge_50']:,}, tomatometer>=10={r01['tomatometer_count_ge_10']:,}",
            "Coverage / Cutoff": f"original release {rt_aud['orig_min']}..{rt_aud['orig_max']} (nulls {rt_aud['orig_nulls']:,}); streaming {rt_aud['stream_min']}..{rt_aud['stream_max']} (nulls {rt_aud['stream_nulls']:,}); recommended overlap cap <= {CUT['rq01_recommended_release_cutoff']}; floor >=5",
            "Status / Key Note": status_note("01_extracted/rotten_tomatoes/rotten_tomatoes_movies.csv", "snapshot Oct 2020; audience_rating is 0-100 positive-share percentage NOT a mean; audience_count/tomatometer_count floor=5; raw genres preserved plus harmonized genres_unified"),
        },
        {
            "Source": "TMDb movie dataset v11",
            "File(s)": "00_raw\\tmdb\\TMDB_movie_dataset_v11.csv",
            "Raw Size (Bytes)": file_size(PATHS["tmdb"]),
            "Raw Data Rows (excl. header)": _audit_rows("00_raw/tmdb/TMDB_movie_dataset_v11.csv"),
            "Filtered/Eligible Rows": f"{tmdb['written_rows']:,} clean Released valid-date rows after dedupe; RQ06 eligible 12mo={tmdb['eligible_rq06_12mo_count']:,}, 24mo={tmdb['eligible_rq06_24mo_count']:,}, modern 1996-2021={tmdb['is_modern_1996_2021_count']:,}",
            "Coverage / Cutoff": f"status=='Released'; valid non-sentinel {TMDB_MIN_DATE}..{TMDB_SENTINEL_HIGH} (1800-01-01/2099-12-31 excluded); RQ06 <= {CUT['rq06_max_release_for_12mo']} (12mo) / <= {CUT['rq06_max_release_for_24mo_anchor']} (24mo); modern >= {CUT['rq06_min_release_modern']}",
            "Status / Key Note": status_note("00_raw/tmdb/TMDB_movie_dataset_v11.csv", f"duplicate id rows dropped={tmdb['duplicate_id_rows_dropped']:,}; imdb_id missing/None={tmdb['imdb_id_missing_total']:,}; join via tmdbId->id; dates >2023-10-13 among clean rows={tmdb['valid_dates_after_2023_10_13']:,}"),
        },
    ]
    return rows


def write_table1(rows: List[Dict[str, Any]]) -> None:
    cols = ["Source", "File(s)", "Raw Size (Bytes)", "Raw Data Rows (excl. header)",
            "Filtered/Eligible Rows", "Coverage / Cutoff", "Status / Key Note"]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE1_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    md_lines = ["# Table I. Dataset Summary", "", "| " + " | ".join(cols) + " |",
                "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if c in ("Raw Size (Bytes)", "Raw Data Rows (excl. header)"):
                v = f"{int(v):,}"
            vals.append(str(v).replace("|", "\\|").replace("\n", " "))
        md_lines.append("| " + " | ".join(vals) + " |")
    TABLE1_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    log(f"Table I written: {TABLE1_CSV} and {TABLE1_MD}")


def write_manifest_and_report(metrics_output: str, elapsed_total: float, peak_mb: Optional[float]) -> Tuple[List[str], Dict[str, Any]]:
    imdb = STATS["imdb"]
    tmdb = STATS["tmdb"]
    mlj = STATS["ml_join"]
    r01 = STATS["rq01"]
    r03 = STATS["rq03"]
    rat = STATS["ratings"]
    rq06 = STATS["rq06"]
    met = STATS["metrics"]
    rt_aud = STATS["rt_audit"]
    lb = STATS["letterboxd"]
    pkg = STATS["packages"]
    TIMINGS["TOTAL"] = elapsed_total

    # Clean output metadata for manifest/report.
    clean_entries = [
        ("imdb_movies.csv.gz", imdb["audit"]["movies"], len(IMDB_MOVIES_HEADER)),
        ("tmdb_release_dates.csv.gz", tmdb["written_rows"], len(TMDB_HEADER)),
        ("ml_movies_joined.csv.gz", mlj["catalog_rows"], len(ML_JOINED_HEADER)),
        ("ml_film_metrics.csv.gz", met["rated_movies"], len(ML_FILM_METRICS_HEADER)),
        ("ml_movie_year_hists.csv.gz", STATS["year_hists_rows"], len(ML_YEAR_HIST_HEADER)),
        ("rq06_monthly_hists.csv.gz", rq06["monthly_hist_rows_written"], len(RQ06_MONTH_HIST_HEADER)),
        ("rq03_actor_features.csv.gz", r03["target_movies_universe"], len(RQ03_ACTOR_FEATURES_HEADER)),
        ("rq03_actor_credits.csv.gz", r03["actor_credit_rows_kept"], len(RQ03_CREDITS_HEADER)),
        ("rq01_rt_clean.csv.gz", r01["rows"], r01["output_columns"]),
    ]
    clean_outputs: Dict[str, Any] = {}
    for fname, nrows, ncols in clean_entries:
        p = CLEAN_DIR / fname
        clean_outputs[f"02_clean/{fname}"] = {
            "rows": int(nrows), "columns": int(ncols), "size_bytes": file_size(p),
        }
    gmap_path = CLEAN_DIR / "rq01_genre_mapping.json"
    clean_outputs["02_clean/rq01_genre_mapping.json"] = {
        "rows": None, "columns": None, "size_bytes": file_size(gmap_path),
    }

    exact_row_counts = {k: v.get("rows_excl_header") for k, v in STATS.get("audits", {}).items()}
    all_rows_match = all(v.get("matches_previous") is not False for v in STATS.get("audits", {}).values())

    # Load/update manifest preserving earlier verification content.
    manifest: Dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest["prep_generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest["root"] = str(ROOT)
    manifest["cutoffs"] = CFG["cutoffs"]
    manifest["storage_format_02_clean"] = {
        "format": "csv.gz",
        "parquet_used": False,
        "pyarrow_installed": pkg.get("pyarrow", False),
        "note": "pyarrow is not installed; pipeline used .csv.gz fallback (nothing installed).",
    }
    manifest["exact_header_excluded_row_counts"] = exact_row_counts
    manifest["all_raw_row_counts_match_previous"] = all_rows_match
    manifest["prep"] = {
        "script": "04_src/prepare_data.py",
        "metrics_module": "04_src/metrics.py",
        "plot_style_module": "04_src/plot_style.py",
        "packages_checked": pkg,
        "metrics_selftest_exit_code": STATS["metrics_selftest_rc"],
        "cutoffs": CFG["cutoffs"],
        "clean_outputs": clean_outputs,
        "letterboxd_metadata_only": lb,
        "ml_static": STATS["ml_static"],
        "imdb_ratings_audit": STATS["imdb_ratings_audit"],
        "imdb_movie_attrition": imdb["attrition"],
        "rq01": r01,
        "rq01_rt_dates": rt_aud,
        "tmdb": tmdb,
        "ml_join": mlj,
        "ratings_stream": rat,
        "ml_film_metrics": met,
        "rq06": rq06,
        "rq03": r03,
        "timings_seconds": {k: round(v, 2) for k, v in TIMINGS.items()},
        "total_runtime_seconds": round(elapsed_total, 2),
        "peak_memory_mb": peak_mb,
        "warnings": WARNINGS,
    }
    old_warn = manifest.get("warnings", [])
    if not isinstance(old_warn, list):
        old_warn = []
    # Drop stale pre-fix warnings that still mention the retired old RQ06 cutoff.
    old_warn = [w for w in old_warn if "2023-10-31" not in str(w)]
    combined = list(old_warn)
    for w in WARNINGS:
        if w not in combined:
            combined.append(w)
    manifest["warnings"] = combined
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    # Build report text.
    L: List[str] = []
    L.append("=" * 80)
    L.append("FIX & PREP REPORT - METADATA/CUTOFF FIXES + CLEAN DATA PIPELINE")
    L.append("=" * 80)
    L.append(f"Generated UTC: {manifest['prep_generated_at_utc']}")
    L.append(f"ROOT: {ROOT}")
    L.append(f"Script: {SCRIPT_DIR / 'prepare_data.py'}")
    L.append("")
    L.append("ENVIRONMENT / PACKAGE CHECK (nothing installed without asking)")
    for m in ("pandas", "numpy", "scipy", "pyarrow", "statsmodels", "matplotlib"):
        L.append(f"  {m:12s}: {'INSTALLED' if pkg.get(m) else 'NOT INSTALLED'}")
    L.append("  Storage format for 02_clean: .csv.gz (pyarrow not installed; Parquet fallback not used).")
    L.append("  Implementation: Python stdlib csv/gzip streaming + numpy; IMDb TSV read with delim tab, \\N=missing, QUOTE_NONE (quoting=3 equivalent).")
    L.append("")
    L.append("1. EXACT RAW ROW AUDIT (data rows excluding header line)")
    for k, a in STATS.get("audits", {}).items():
        L.append(f"  {k}: rows={a['rows_excl_header']:,}; malformed/short={a['malformed_or_short_rows']}; "
                 f"expected_previous={a['expected_previous']}; match={a['matches_previous']}")
    L.append(f"  ALL RAW ROW COUNTS MATCH PREVIOUS VERIFIED COUNTS: {all_rows_match}")
    L.append(f"  Letterboxd metadata-only: {lb['rows']:,} rows, {lb['columns']} columns, rating-like columns={lb['rating_like_columns']}, year range {lb['year_min']}..{lb['year_max']} -> has_ratings={lb['has_ratings']}")
    L.append("")
    L.append("2. EXACT ATTRITION / FILTER TABLES")
    L.append("  IMDb movie cascade:")
    for k in ("all_titles", "movies_titleType", "movies_non_adult", "non_adult_valid_year_and_genres",
              "has_ratings", "numVotes_ge_100", "numVotes_ge_500", "numVotes_ge_1000", "numVotes_ge_5000"):
        L.append(f"    {k:38s}: {imdb['attrition'][k]:,}")
    L.append(f"    ratings-joined movie rows (all movies)     : {imdb['ratings_join_matches']:,}")
    L.append(f"    RQ03 target movie universe                : {r03['target_movies_universe']:,}")
    L.append("  TMDb:")
    for k in ("rows_total", "malformed", "blank_release_date", "invalid_nonblank_date",
              "sentinel_low_lt_1888", "sentinel_high_gt_2026_12_29", "sentinel_1800_01_01_count",
              "sentinel_2099_12_31_count", "valid_non_sentinel_rows", "valid_dates_after_2023_10_13",
              "imdb_id_blank", "imdb_id_literal_None", "imdb_id_missing_total", "id_invalid",
              "released_valid_before_dedupe", "unique_ids_written", "duplicate_id_rows_dropped",
              "written_rows", "eligible_rq06_12mo_count", "eligible_rq06_24mo_count", "is_modern_1996_2021_count"):
        v = tmdb.get(k)
        L.append(f"    {k:38s}: {v if isinstance(v, str) else (f'{v:,}' if isinstance(v, int) else v)}")
    L.append(f"    status_counts: {tmdb['status_counts']}")
    L.append(f"    written release_date range: {tmdb['written_min_date']} .. {tmdb['written_max_date']}")
    L.append("  MovieLens:")
    for k, v in STATS["ml_static"].items():
        L.append(f"    {k:38s}: {v:,}")
    L.append(f"    {'MovieLens -> IMDb tconst constructed':38s}: {mlj['tconst_constructed']:,}")
    L.append(f"    {'MovieLens -> IMDb movie subset matched':38s}: {mlj['imdb_feature_movie_matches']:,} ({mlj['imdb_match_rate_pct_of_catalog']}% of catalog)")
    L.append(f"    {'MovieLens -> TMDb clean release matched':38s}: {mlj['tmdb_clean_release_matches']:,} ({mlj['tmdb_match_rate_pct_of_catalog']}% of catalog; {mlj['tmdb_match_rate_pct_of_linked_tmdbId']}% of linked tmdbId)")
    L.append(f"    {'MovieLens -> TMDb eligible 12mo':38s}: {mlj['tmdb_eligible_rq06_12mo_movies']:,}")
    L.append(f"    {'MovieLens -> TMDb eligible 24mo':38s}: {mlj['tmdb_eligible_rq06_24mo_movies']:,}")
    L.append(f"    {'MovieLens -> TMDb modern 1996-2021':38s}: {mlj['tmdb_modern_1996_2021_movies']:,}")
    L.append(f"    {'title-year backup vs IMDb startYear':38s}: agree={mlj['year_agree_with_imdb_startYear']:,}, disagree={mlj['year_disagree_with_imdb_startYear']:,}, one-missing={mlj['year_one_side_missing']:,}")
    for k in ("ratings_rows", "malformed", "unknown_movies", "bad_rating_bins", "out_of_year_range", "negative_lag_ratings", "negative_lag_movies", "ratings_excluded_after_month24", "ratings_in_months_1_24_eligible_movies", "stream_seconds"):
        L.append(f"    {k:38s}: {rat[k]}")
    L.append(f"    {'rated movies / catalog':38s}: {met['rated_movies']:,} / {mlj['catalog_rows']:,} (unrated catalog={met['catalog_movies_unrated']:,})")
    L.append(f"    {'rated movies thresholds':38s}: >=100={met['rated_movies_ge_100']:,}, >=500={met['rated_movies_ge_500']:,}, >=1000={met['rated_movies_ge_1000']:,}, >=5000={met['rated_movies_ge_5000']:,}")
    L.append(f"    {'ml_movie_year_hists rows':38s}: {STATS['year_hists_rows']:,}")
    L.append("  RQ06 monthly survival:")
    for k in ("eligible_rq06_12mo_movies", "eligible_movies_with_any_month_1_24_rating", "movies_with_any_month_1_12_rating", "movies_surviving_ge10_ratings_months1_12", "movies_month1_ge10", "movies_month1_ge20", "movies_month1_ge30", "movies_cumulative_month12_ge100", "movies_month12_bin_nonzero", "monthly_hist_rows_written"):
        L.append(f"    {k:44s}: {rq06[k]:,}")
    L.append("  RQ01 RT / overlap:")
    for k in ("rows", "malformed", "unique_title_year_keys_all", "duplicate_collision_rows", "unique_rows",
              "cutoff_le_2019_rows", "cutoff_le_2019_unique_keys", "cutoff_le_2019_unique_keys_with_count_floor_5",
              "audience_count_ge_50", "audience_count_ge_100", "audience_count_ge_500",
              "tomatometer_count_ge_10", "tomatometer_count_ge_20",
              "imdb_2platform_exact_1to1_le2019_all_imdb_movies",
              "imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies",
              "imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies",
              "imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies",
              "imdb_2platform_exact_1to1_all_rt_years_all_imdb_movies"):
        L.append(f"    {k:58s}: {r01[k]:,}")
    L.append(f"    RT dates: original {rt_aud['orig_min']}..{rt_aud['orig_max']} (nulls {rt_aud['orig_nulls']:,}); streaming {rt_aud['stream_min']}..{rt_aud['stream_max']} (nulls {rt_aud['stream_nulls']:,})")
    L.append("  RQ03 actors:")
    for k in ("target_movies_universe", "principals_rows_scanned", "principals_malformed", "actor_credit_rows_kept",
              "unique_actors", "actors_primaryName_matched", "actors_primaryName_missing",
              "target_movies_with_any_top5_credit", "target_movies_without_top5_credit",
              "movies_with_top3_credits", "movies_with_top5_credits", "movies_with_lead_ordering1",
              "name_basics_rows_scanned", "name_basics_malformed"):
        L.append(f"    {k:44s}: {r03[k]:,}")
    L.append("")
    L.append("3. METRICS.PY SELF-TEST OUTPUT (exit code " + str(STATS["metrics_selftest_rc"]) + ")")
    L.append(metrics_output.rstrip())
    L.append("")
    L.append("4. RQ06 NEGATIVE-LAG AND SAMPLE COUNTS")
    L.append(f"  Negative-lag ratings (pre-release/festival, excluded from monthly bins): {rq06['negative_lag_ratings']:,} ratings across {rq06['negative_lag_movies']:,} movies.")
    L.append(f"  Ratings excluded after 24-month window: {rq06['ratings_excluded_after_month24']:,}.")
    L.append(f"  Eligible RQ06 12-month movies: {rq06['eligible_rq06_12mo_movies']:,}; movies with any month 1-24 rating: {rq06['eligible_movies_with_any_month_1_24_rating']:,}; with any month 1-12 rating: {rq06['movies_with_any_month_1_12_rating']:,}.")
    L.append(f"  Surviving >=10 ratings in Months 1-12: {rq06['movies_surviving_ge10_ratings_months1_12']:,} movies.")
    L.append(f"  Month 1 >= 20 ratings: {rq06['movies_month1_ge20']:,} movies; Month 1 >= 30 ratings: {rq06['movies_month1_ge30']:,} movies.")
    L.append(f"  Cumulative Months 1-12 >= 100 ratings: {rq06['movies_cumulative_month12_ge100']:,} movies.")
    L.append("  Monthly bins are non-cumulative 30-day months: month=(days_since_release//30)+1; months 1..24 saved for survivors.")
    L.append("")
    L.append("5. RQ03 ACTOR FEATURES SANITY CHECK")
    L.append(f"  Total actor-credit rows kept: {r03['actor_credit_rows_kept']:,}")
    L.append(f"  Unique actors: {r03['unique_actors']:,} (primaryName matched {r03['actors_primaryName_matched']:,}; missing {r03['actors_primaryName_missing']:,})")
    L.append(f"  Movies covered: {r03['target_movies_with_any_top5_credit']:,} of {r03['target_movies_universe']:,} target movies ({100.0 * r03['target_movies_with_any_top5_credit'] / r03['target_movies_universe'] if r03['target_movies_universe'] else 0:.2f}%)")
    L.append("  Exact movie universe: IMDb titleType=='movie' with valid startYear<=2026, has genres, non-null averageRating and numVotes.")
    L.append("  Leakage guard: prior_credits/prior_votes/prior_weighted_avg_rating are strictly shifted cumulative sums over startYear < current movie startYear only.")
    L.append("  Top 5 sanity-check rows (highest numVotes with lead prior_votes>0; prior votes come strictly from earlier release years):")
    for i, rec in enumerate(r03.get("top5_sanity_rows", []), 1):
        L.append(f"    {i}. {rec['title']} ({rec['tconst']}, {rec['startYear']}, numVotes={rec['numVotes']:,}, avg={rec['averageRating']:.1f}) "
                 f"lead={rec['top_billed_actor_name']}; lead_prior_credits={rec['lead_prior_credits']:,}; lead_prior_votes={rec['lead_prior_votes']:,}; lead_prior_weighted_avg={rec['lead_prior_weighted_avg_rating']}")
    L.append("")
    L.append("6. RQ01 IMDb <-> RT OVERLAP AND LETTERBOXD DROP-IN")
    L.append(f"  Exact 1-to-1 title+year matches with release_year <= 2019: {r01['imdb_2platform_exact_1to1_le2019_all_imdb_movies']:,} (all IMDb movies) / {r01['imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies']:,} (non-adult IMDb movies).")
    L.append(f"  With RT floor counts >=5 on both audience_count and tomatometer_count: {r01['imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies']:,} (all IMDb) / {r01['imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies']:,} (non-adult).")
    L.append(f"  RT duplicate-collision rows (title+year key count>1): {r01['duplicate_collision_rows']:,}; unique title+year keys: {r01['unique_title_year_keys_all']:,}.")
    L.append("  RT semantics: snapshot ends Oct 2020; audience_rating is a 0-100 positive-share percentage, not a mean; audience_count/tomatometer_count floor is 5.")
    L.append("  Missing rated Letterboxd drop-in checklist (Kaggle gsimonx37/letterboxd -> 00_raw\\letterboxd\\rated\\):")
    for item in [
        "Obtain verified Kaggle gsimonx37/letterboxd files (movies.csv + genres.csv) from a trusted source.",
        "Create 00_raw\\letterboxd\\rated\\ and place movies.csv and genres.csv there; do not touch the read-only metadata-only CSV.",
        "Record SHA-256 hashes of the drop-in files and verify expected columns/rating scale (0.5-5.0).",
        "Update data_config.json: set datasets.letterboxd_rated to the rated file path(s) and has_ratings=true; keep letterboxd_metadata_only flagged has_ratings=false.",
        "Rerun the RQ01 three-platform merge using normalized title+release_year exact 1-to-1 matches and document scale normalization (IMDb 1-10, Letterboxd 0.5-5.0, RT 0-100 positive-share percentage).",
    ]:
        L.append(f"    [ ] {item}")
    L.append("")
    L.append("7. CLEAN OUTPUTS IN 02_clean (all .csv.gz; documentation JSON)")
    for k, v in clean_outputs.items():
        if v["rows"] is None:
            L.append(f"  {k}: size={v['size_bytes']:,} bytes")
        else:
            L.append(f"  {k}: rows={v['rows']:,}, columns={v['columns']}, size={v['size_bytes']:,} bytes")
    L.append("")
    L.append("8. TABLE I EXPORT")
    L.append(f"  CSV: {TABLE1_CSV}")
    L.append(f"  MD : {TABLE1_MD}")
    L.append("")
    L.append("9. RUNTIME / MEMORY")
    L.append(f"  Total runtime: {elapsed_total:.2f} s ({elapsed_total / 60.0:.2f} min)")
    for k, v in TIMINGS.items():
        L.append(f"    {k:34s}: {v:.2f} s")
    L.append(f"  Peak process working set (MB): {peak_mb if peak_mb is not None else 'unavailable'}")
    L.append("  Memory strategy: streamed gzip/CSV + numpy arrays; no full pandas frames; temp RQ03 binary credits file removed after use.")
    L.append("")
    L.append("10. WARNINGS / ANOMALIES")
    warning_list = list(WARNINGS) + [
        "Letterboxd metadata-only CSV has no rating/vote/review columns (has_ratings=false); rated Kaggle drop-in missing.",
        "Rotten Tomatoes snapshot ends Oct 2020 (original max 2020-09-30, streaming max 2020-10-29); audience_rating is a 0-100 positive-share percentage, not a mean; counts floor 5.",
        "TMDb sentinel dates 1800-01-01..2099-12-31 exist; clean table excludes sentinel/invalid dates and non-Released status; missing imdb_id 863,906 rows; join RQ06 uses links.tmdbId->TMDB.id, never TMDb.imdb_id.",
        "MovieLens links.csv tmdbId nulls=124; 87,585 catalog rows vs 84,432 rated movies (3,153 unrated).",
        "pandas, scipy, pyarrow, statsmodels are not installed; nothing was installed. Used stdlib+numpy and .csv.gz output; metrics.py skew test compared against independent raw-array formula because scipy is unavailable.",
    ]
    seen = set()
    for w in warning_list:
        if w not in seen:
            L.append(f"  - {w}")
            seen.add(w)
    L.append("")
    L.append("=" * 80)
    L.append("END OF REPORT")
    L.append("=" * 80)
    report_text = "\n".join(L) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    summary_lines = [
        f"Report: {REPORT_PATH}",
        f"Manifest: {MANIFEST_PATH}",
        f"Table I: {TABLE1_CSV} | {TABLE1_MD}",
        f"Storage: csv.gz (pyarrow installed={pkg.get('pyarrow')})",
        f"Raw rows verified: {all_rows_match}; audits recorded={len(STATS.get('audits', {}))}",
        f"IMDb movies: {imdb['audit']['movies']:,}; RQ03 target movies: {r03['target_movies_universe']:,}; actor-credit rows: {r03['actor_credit_rows_kept']:,}; unique actors: {r03['unique_actors']:,}",
        f"TMDb clean rows: {tmdb['written_rows']:,}; RQ06 eligible 12mo: {tmdb['eligible_rq06_12mo_count']:,}; 24mo: {tmdb['eligible_rq06_24mo_count']:,}",
        f"MovieLens rated movies: {met['rated_movies']:,} / {mlj['catalog_rows']:,}; RQ06 survivors(month1-12 >=10): {rq06['movies_surviving_ge10_ratings_months1_12']:,}; neg-lag ratings: {rq06['negative_lag_ratings']:,}",
        f"RQ01 IMDb<->RT exact 1-to-1 <=2019: {r01['imdb_2platform_exact_1to1_le2019_all_imdb_movies']:,} (all) / {r01['imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies']:,} (non-adult)",
        f"Metrics self-test exit code: {STATS['metrics_selftest_rc']}",
        f"Runtime: {elapsed_total:.2f}s; peak working set MB: {peak_mb}",
    ]
    return summary_lines, manifest

def _package_versions() -> Dict[str, Any]:
    out: Dict[str, Any] = {"python": platform.python_version()}
    for m in ("pandas", "numpy", "scipy", "pyarrow", "statsmodels", "matplotlib"):
        try:
            out[m] = importlib.metadata.version(m)
        except Exception:
            out[m] = False
    return out


def main() -> int:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_started_local = dt.datetime.now().isoformat(timespec="seconds")

    pkg = _package_versions()
    STATS["packages"] = pkg
    log("=" * 78)
    log("prepare_data.py - clean analysis-ready data pipeline (csv.gz fallback; no packages installed)")
    log("Package check: " + ", ".join(f"{k}={v if v else 'NOT INSTALLED'}" for k, v in pkg.items()))

    # Run the metrics self-test as a subprocess so its full output can be embedded verbatim.
    with stage_timer("metrics_self_test"):
        res = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "metrics.py")],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        metrics_output = (res.stdout or "") + (res.stderr or "")
        STATS["metrics_selftest_rc"] = int(res.returncode)
    log(f"metrics.py self-test exit code: {res.returncode}")
    if res.returncode != 0:
        print(metrics_output)
        raise SystemExit("metrics.py self-test failed; aborting pipeline.")

    with stage_timer("genre_mapping"):
        write_genre_mapping()
        log(f"Genre harmonization mapping written: {CLEAN_DIR / 'rq01_genre_mapping.json'}")

    with stage_timer("small_sources"):
        rt_rows, rt_header, rt_audit = load_rt_records(PATHS["rotten_tomatoes"])
        STATS["rt_audit"] = rt_audit
        rt_key_set = {r["_title_year_key"] for r in rt_rows if r["_title_year_key"]}
        rt_years_set = {r["_release_year"] for r in rt_rows if r["_release_year"] is not None}
        lb = audit_letterboxd_metadata(PATHS["letterboxd_meta"])
        STATS["letterboxd"] = lb
        movies, links, ml_static = load_ml_static(PATHS["ml_movies"], PATHS["ml_links"], PATHS["ml_tags"])
        STATS["ml_static"] = ml_static
        ml_tconst_set = {v[1] for v in links.values() if v[1] is not None}
    log(f"Small sources loaded; peak memory: {peak_memory_mb()} MB")

    with stage_timer("imdb_ratings_and_basics"):
        ratings_map, ratings_audit = load_imdb_ratings(PATHS["imdb_ratings"])
        STATS["imdb_ratings_audit"] = ratings_audit
        imdb_res = process_imdb_basics(
            PATHS["imdb_basics"], ratings_map, ml_tconst_set, rt_key_set, rt_years_set
        )
        del ratings_map
        gc.collect()
    STATS["imdb"] = imdb_res
    log(f"IMDb ratings/basics complete; peak memory: {peak_memory_mb()} MB")

    with stage_timer("rq01_rt_clean"):
        rq01_stats = write_rq01_rt_clean(
            rt_rows, rt_header, rt_audit, imdb_res["rt_counts"], imdb_res["rt_nonadult_counts"]
        )
        rq01_stats["output_columns"] = len(rt_header) + 15
        STATS["rq01"] = rq01_stats
        del rt_rows
        gc.collect()

    with stage_timer("tmdb_clean"):
        tmdb_path, tmdb_lookup, tmdb_stats = clean_tmdb(PATHS["tmdb"])
        STATS["tmdb"] = tmdb_stats
    log(f"TMDb clean complete; peak memory: {peak_memory_mb()} MB")

    with stage_timer("ml_movies_joined"):
        ml_join_stats, movie_ids, mid_to_idx, release_ord = build_ml_movies_joined(
            movies, links, imdb_res["ml_imdb_info"], tmdb_lookup
        )
        STATS["ml_join"] = ml_join_stats
        imdb_res.pop("ml_imdb_info", None)
        del movies, links, tmdb_lookup, ml_tconst_set
        gc.collect()
    log(f"MovieLens joined complete; peak memory: {peak_memory_mb()} MB")

    with stage_timer("ratings_stream_and_outputs"):
        stream_res = stream_ratings(PATHS["ml_ratings"], release_ord, mid_to_idx, len(movie_ids))
        STATS["ratings"] = stream_res["stats"]

        _year_path, year_rows = write_ml_year_hists(stream_res["year_hist"], movie_ids)
        STATS["year_hists_rows"] = int(year_rows)
        del stream_res["year_hist"]
        gc.collect()

        _rq06_path, rq06_stats = finalize_rq06_write(
            stream_res["month_hist"], movie_ids, release_ord, stream_res["stats"]
        )
        STATS["rq06"] = rq06_stats
        del stream_res["month_hist"]
        gc.collect()

        _metrics_path, metrics_stats = write_ml_film_metrics(
            stream_res["hist"], stream_res["min_ts"], stream_res["max_ts"],
            mid_to_idx, CLEAN_DIR / "ml_movies_joined.csv.gz", movie_ids, len(movie_ids),
        )
        STATS["metrics"] = metrics_stats
        del stream_res, release_ord, mid_to_idx, movie_ids
        gc.collect()
    log(f"Ratings stream and output tables complete; peak memory: {peak_memory_mb()} MB")

    with stage_timer("rq03_actor_features"):
        rq03_stats = build_rq03_actor_features(
            imdb_res["target_tconst"], imdb_res["target_titles"],
            imdb_res["target_years"], imdb_res["target_votes"],
            imdb_res["target_avgs"], imdb_res["target_index"],
        )
        STATS["rq03"] = rq03_stats
        for k in ("target_tconst", "target_titles", "target_years", "target_votes",
                  "target_avgs", "target_index", "rt_counts", "rt_nonadult_counts"):
            imdb_res.pop(k, None)
        gc.collect()
    log(f"RQ03 actor features complete; peak memory: {peak_memory_mb()} MB")

    elapsed_total = time.perf_counter() - _T0
    peak_mb = peak_memory_mb()
    log(f"All data stages done in {elapsed_total:.2f}s; peak working set={peak_mb} MB")

    with stage_timer("table1_manifest_report"):
        table_rows = build_table1_rows()
        write_table1(table_rows)
        summary_lines, _manifest = write_manifest_and_report(metrics_output, elapsed_total, peak_mb)
    log(f"Table I, manifest, and report written; run log: {RUN_LOG_PATH}")

    # Persist the console/progress log.
    run_header = [
        "prepare_data.py run log",
        f"run_started_local: {run_started_local}",
        f"root: {ROOT}",
        f"python: {pkg.get('python')}",
        "packages: " + ", ".join(f"{k}={v if v else 'NOT INSTALLED'}" for k, v in pkg.items() if k != "python"),
        "storage_format: csv.gz (pyarrow absent; no packages installed)",
        "-" * 78,
    ]
    RUN_LOG_PATH.write_text("\n".join(run_header + LOG_LINES) + "\n", encoding="utf-8")

    # Remove temporary work files (raw/extracted files are never touched).
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    # Verify all expected outputs exist and are non-empty.
    expected_outputs = [
        CLEAN_DIR / "imdb_movies.csv.gz",
        CLEAN_DIR / "tmdb_release_dates.csv.gz",
        CLEAN_DIR / "ml_movies_joined.csv.gz",
        CLEAN_DIR / "ml_film_metrics.csv.gz",
        CLEAN_DIR / "ml_movie_year_hists.csv.gz",
        CLEAN_DIR / "rq06_monthly_hists.csv.gz",
        CLEAN_DIR / "rq03_actor_features.csv.gz",
        CLEAN_DIR / "rq03_actor_credits.csv.gz",
        CLEAN_DIR / "rq01_rt_clean.csv.gz",
        CLEAN_DIR / "rq01_genre_mapping.json",
        TABLE1_CSV, TABLE1_MD, MANIFEST_PATH, REPORT_PATH, RUN_LOG_PATH,
    ]
    missing = [str(p) for p in expected_outputs if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise SystemExit("Missing/empty expected outputs: " + "; ".join(missing))

    print("\n" + "=" * 80)
    print("FIX_AND_PREP_REPORT SUMMARY")
    print("=" * 80)
    for line in summary_lines:
        print(line)
    print("=" * 80)
    print(f"Verified {len(expected_outputs)} expected outputs exist and are non-empty.")
    print("ALL DATA PREPARATION STAGES COMPLETED WITHOUT ERROR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())









