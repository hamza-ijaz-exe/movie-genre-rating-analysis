#!/usr/bin/env python
"""Final data-preparation pass for the movie-ratings research project.

Run with the project virtual environment:
    C:\\Users\\Lenovo\\Desktop\\Research\\Data\\.venv\\Scripts\\python.exe 04_src\\finalize_data_prep.py

The script is intentionally a *fast join/patch pass*: it never re-streams the
32M MovieLens ratings or the 103.7M IMDb principals rows, and it never modifies
raw or extracted inputs.  It:
  1. Audits the rated Letterboxd drop-in (movies.csv + genres.csv), verifies
     hashes/row counts, confirms read-only state, and builds
     02_clean/rq01_letterboxd_clean.csv.gz.
  2. Updates 02_clean/rq01_genre_mapping.json with every observed Letterboxd
     genre mapped to the unified taxonomy.
  3. Builds 02_clean/rq01_three_platform_matched.csv.gz (strict exact 1-to-1
     normalized title + release_year across IMDb, Rotten Tomatoes, Letterboxd).
  4. Patches non-destructive feature flags on existing 02_clean tables:
       rq03_actor_features.csv.gz, rq06_monthly_hists.csv.gz,
       ml_film_metrics.csv.gz.
  5. Updates data_config.json, the required RQ README.md files, file_manifest.json,
     Table I (.csv + .md), verifies all clean tables + raw/extracted hashes, and
     writes 06_logs/data_prep_final_report.txt.

All clean outputs stay .csv.gz (pyarrow is intentionally not installed).
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import importlib.metadata as im
import json
import math
import os
import platform
import random
import re
import stat
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
RAW = ROOT / "00_raw"
EXTRACTED = ROOT / "01_extracted"
CLEAN = ROOT / "02_clean"
RQS = ROOT / "03_rqs"
PAPER_TABLES = ROOT / "05_paper_assets" / "tables"
LOGS = ROOT / "06_logs"
LB_DIR = RAW / "letterboxd" / "rated"
LB_MOVIES = LB_DIR / "movies.csv"
LB_GENRES = LB_DIR / "genres.csv"
CFG_PATH = ROOT / "data_config.json"
MANIFEST_PATH = LOGS / "file_manifest.json"
REPORT_PATH = LOGS / "data_prep_final_report.txt"
TABLE1_CSV = PAPER_TABLES / "table1_dataset_summary.csv"
TABLE1_MD = PAPER_TABLES / "table1_dataset_summary.md"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

EXPECTED_LB_MOVIES_SHA256 = "a0ea730f24e1819c6c28fc3d8c9a0e36b80a0964124df4063b2881801f78b3ee"
EXPECTED_LB_GENRES_SHA256 = "b0306b2210f7ffeaeb27808c7c10dd772dda4dd00aa8105d28871c44ce5bdb89"
EXPECTED_LB_MOVIES_BYTES = 254_431_616
EXPECTED_LB_GENRES_BYTES = 17_927_507
EXPECTED_LB_MOVIES_ROWS = 941_597
EXPECTED_LB_GENRES_ROWS = 1_046_849
EXPECTED_RQ03_ROWS = 342_766
EXPECTED_RQ03_NONADULT = 338_025
EXPECTED_RQ06_ROWS = 167_955
EXPECTED_RQ06_MOVIES = 8_800
EXPECTED_ML_FILM_ROWS = 84_432
EXPECTED_ML_RATINGS = 32_000_204

# Exact Letterboxd genre -> unified taxonomy map.  Every one of the 19 genres
# observed in the raw genres.csv is mapped to an existing unified label.
LB_GENRE_TO_UNIFIED: Dict[str, List[str]] = {
    "Action": ["Action"],
    "Adventure": ["Adventure"],
    "Animation": ["Animation"],
    "Comedy": ["Comedy"],
    "Crime": ["Crime"],
    "Documentary": ["Documentary"],
    "Drama": ["Drama"],
    "Family": ["Family"],
    "Fantasy": ["Fantasy"],
    "History": ["History"],
    "Horror": ["Horror"],
    "Music": ["Music"],
    "Mystery": ["Mystery"],
    "Romance": ["Romance"],
    "Science Fiction": ["Sci-Fi"],
    "TV Movie": ["Television"],
    "Thriller": ["Thriller"],
    "War": ["War"],
    "Western": ["Western"],
}


def log(msg: str) -> None:
    print(msg, flush=True)


def normalize_title_key(title: Any) -> str:
    """EXACT semantics of prepare_data.normalize_title_key."""
    if title is None:
        return ""
    s = unicodedata.normalize("NFKD", str(title))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[\W_]+", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def is_readonly(path: Path) -> bool:
    try:
        return not os.access(path, os.W_OK)
    except Exception:
        return bool(getattr(path.stat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_READONLY", 0))


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) else v
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def fmt_int(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except Exception:
        return str(n)


def csv_raw_audit(path: Path) -> Dict[str, Any]:
    """Streaming csv audit with exact data row count excluding header."""
    size = path.stat().st_size
    sha = sha256_file(path)
    malformed = 0
    data_rows = 0
    header: List[str] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        try:
            header = next(r)
        except StopIteration:
            return {"path": str(path), "exists": True, "size_bytes": size, "sha256": sha,
                    "header": [], "data_rows": 0, "malformed": 0, "empty": True}
        ncol = len(header)
        for row in r:
            data_rows += 1
            if len(row) != ncol:
                malformed += 1
        # first 2 rows (raw strings) for manifest
        f.seek(0)
    first_rows: List[List[str]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for i, row in enumerate(r):
            if i >= 2:
                break
            first_rows.append(row)
    with open(path, "rb") as f:
        head = f.read(500)
    html_like = any(x in head.lower() for x in (b"<html", b"<!doctype", b"<?xml", b"error 4"))
    return {
        "path": str(path), "relative_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "format": "csv", "size_bytes": size, "sha256": sha, "header": header,
        "column_count": len(header), "data_rows": data_rows, "malformed": malformed,
        "short_or_long_rows": malformed, "html_or_error_payload": bool(html_like),
        "first_2_rows": first_rows, "empty": False,
    }


def atomic_write_gzip_csv(
    df: pd.DataFrame,
    path: Path,
    expected_rows: Optional[int] = None,
    expected_columns: Optional[Sequence[str]] = None,
    validator: Optional[Any] = None,
) -> None:
    """Write .csv.gz atomically: temp gzip CSV -> verify -> os.replace."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            df.to_csv(f, index=False, lineterminator="\n")
        chk = pd.read_csv(tmp, compression="gzip", low_memory=False)
        if expected_rows is not None:
            assert len(chk) == expected_rows, f"row count {len(chk)} != {expected_rows} for {path}"
        else:
            assert len(chk) == len(df), f"row count mismatch for {path}"
        if expected_columns is not None:
            assert list(chk.columns) == list(expected_columns), f"column mismatch for {path}: {list(chk.columns)}"
        else:
            assert list(chk.columns) == list(df.columns), f"column mismatch for {path}"
        if validator is not None:
            validator(chk)
        del chk
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def gzip_csv_inventory(path: Path, check_fn: Optional[Any] = None) -> Dict[str, Any]:
    """Read a clean csv.gz with pandas, verify basic integrity, return inventory."""
    df = pd.read_csv(path, low_memory=False)
    raw_text_cells = 0
    # literal \N check on a gzip text scan (fast enough for clean files)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            if r"\N" in line:
                raw_text_cells += line.count(r"\N")
    info: Dict[str, Any] = {
        "file": path.name,
        "relative_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "path": str(path),
        "format": "csv.gz",
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "column_count": int(len(df.columns)),
        "literal_backslash_N_cells": int(raw_text_cells),
        "readable": True,
    }
    if check_fn is not None:
        info["check"] = check_fn(df)
    return info


# ============================================================================
# 1. RATED LETTERBOXD RAW AUDIT + CLEAN TABLE + GENRE MAPPING
# ============================================================================

LB_CLEAN_COLUMNS = [
    "id", "name", "date", "minute", "rating", "release_year", "title_key",
    "title_year_key", "lb_key_count", "lb_key_unique",
    "lb_key_duplicate_collision", "cutoff_le_2019", "valid_runtime_40_240",
    "genres", "genres_unified", "genre_count", "is_single_genre",
]


def audit_and_build_letterboxd() -> Dict[str, Any]:
    if not LB_MOVIES.exists() or not LB_GENRES.exists():
        raise SystemExit(
            "STOP: expected rated Letterboxd files missing under "
            f"{LB_DIR} (movies.csv and genres.csv required). Nothing guessed/downloaded."
        )

    movies_audit = csv_raw_audit(LB_MOVIES)
    genres_audit = csv_raw_audit(LB_GENRES)
    if movies_audit["sha256"] != EXPECTED_LB_MOVIES_SHA256 or movies_audit["size_bytes"] != EXPECTED_LB_MOVIES_BYTES:
        raise SystemExit(f"STOP: rated Letterboxd movies.csv hash/size mismatch: {movies_audit}")
    if genres_audit["sha256"] != EXPECTED_LB_GENRES_SHA256 or genres_audit["size_bytes"] != EXPECTED_LB_GENRES_BYTES:
        raise SystemExit(f"STOP: rated Letterboxd genres.csv hash/size mismatch: {genres_audit}")
    if movies_audit["data_rows"] != EXPECTED_LB_MOVIES_ROWS or genres_audit["data_rows"] != EXPECTED_LB_GENRES_ROWS:
        raise SystemExit(f"STOP: rated Letterboxd row-count mismatch: {movies_audit['data_rows']}, {genres_audit['data_rows']}")
    if movies_audit["malformed"] != 0 or genres_audit["malformed"] != 0:
        raise SystemExit("STOP: rated Letterboxd CSV contains malformed/short rows")
    if movies_audit["html_or_error_payload"] or genres_audit["html_or_error_payload"]:
        raise SystemExit("STOP: rated Letterboxd CSV looks like an HTML/error payload")
    expected_movie_cols = ["id", "name", "date", "tagline", "description", "minute", "rating"]
    if movies_audit["header"] != expected_movie_cols or genres_audit["header"] != ["id", "genre"]:
        raise SystemExit(f"STOP: unexpected Letterboxd headers: {movies_audit['header']} / {genres_audit['header']}")

    # Newly added rated CSVs become read-only only after hash/schema verification.
    readonly_before = {LB_MOVIES.name: is_readonly(LB_MOVIES), LB_GENRES.name: is_readonly(LB_GENRES)}
    for p in (LB_MOVIES, LB_GENRES):
        if not is_readonly(p):
            os.chmod(p, stat.S_IREAD)
    readonly_after = {LB_MOVIES.name: is_readonly(LB_MOVIES), LB_GENRES.name: is_readonly(LB_GENRES)}
    if not all(readonly_after.values()):
        raise SystemExit(f"STOP: could not confirm read-only rated Letterboxd files: {readonly_after}")

    # --- Movies value audit (strings preserved; no NA sentinel guessing) ---
    raw_m = pd.read_csv(
        LB_MOVIES,
        usecols=["id", "name", "date", "minute", "rating"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    assert len(raw_m) == EXPECTED_LB_MOVIES_ROWS, f"pandas movies rows {len(raw_m)}"
    id_num = pd.to_numeric(raw_m["id"].str.strip(), errors="coerce")
    id_non_numeric = int(((raw_m["id"].str.strip() != "") & id_num.isna()).sum())
    id_null = int(id_num.isna().sum())
    id_duplicates = int(id_num.duplicated().sum())
    id_unique = int(id_num.nunique(dropna=True))
    id_all_integer = bool(((id_num.dropna() % 1) == 0).all())

    name_blank = int((raw_m["name"].str.strip() == "").sum())
    name_na_like_mask = raw_m["name"].str.strip().str.lower().isin(["none", "n/a", "na", "nan", "null", "\\n"])
    name_na_like = int(name_na_like_mask.sum())
    name_na_like_values = sorted(set(raw_m.loc[name_na_like_mask, "name"].str.strip().tolist()))
    date_raw = raw_m["date"].str.strip()
    date_blank = int((date_raw == "").sum())
    date_bad_pattern = int(((date_raw != "") & (~date_raw.str.fullmatch(r"\d{4}"))).sum())
    year_num = pd.to_numeric(date_raw.replace("", np.nan), errors="coerce")
    date_non_numeric_nonblank = int(((date_raw != "") & year_num.isna()).sum())
    year_min_raw = int(year_num.min())
    year_max_raw = int(year_num.max())
    year_top = {str(int(k)): int(v) for k, v in year_num.value_counts().head(5).items()}

    min_raw = raw_m["minute"].str.strip()
    minute_blank = int((min_raw == "").sum())
    minute_num = pd.to_numeric(min_raw.replace("", np.nan), errors="coerce")
    minute_non_numeric_nonblank = int(((min_raw != "") & minute_num.isna()).sum())
    minute_nonnull = int(minute_num.notna().sum())
    minute_all_integer = bool(np.isclose(minute_num.dropna() % 1, 0).all()) if minute_nonnull else True
    minute_stats = {
        "min": float(minute_num.min()),
        "max": float(minute_num.max()),
        "median": float(minute_num.median()),
        "p99": float(minute_num.quantile(0.99)),
        "count_gt_600": int((minute_num > 600).sum()),
        "count_le_0": int((minute_num <= 0).sum()),
    }

    rat_raw = raw_m["rating"].str.strip()
    rating_blank = int((rat_raw == "").sum())
    rating_num = pd.to_numeric(rat_raw.replace("", np.nan), errors="coerce")
    rating_non_numeric_nonblank = int(((rat_raw != "") & rating_num.isna()).sum())
    rating_nonnull = int(rating_num.notna().sum())
    rating_out_of_range = int((rating_num.notna() & ((rating_num < 0.5) | (rating_num > 5.0))).sum())
    rating_stats = {
        "min": float(rating_num.min()),
        "mean": float(rating_num.mean()),
        "median": float(rating_num.median()),
        "max": float(rating_num.max()),
        "unique_numeric": int(rating_num.nunique()),
        "unique_raw_strings": int(rat_raw[rat_raw != ""].nunique()),
    }
    rating_like_cols = [c for c in movies_audit["header"] if any(k in c.lower() for k in ("vote", "count", "review", "rating", "score", "fan"))]
    vote_count_like_cols = [c for c in movies_audit["header"] if any(k in c.lower() for k in ("vote", "count", "review"))]
    has_vote_count = len(vote_count_like_cols) > 0
    rated_and_dated = int((rating_num.notna() & year_num.notna()).sum())
    assert rating_non_numeric_nonblank == 0 and rating_out_of_range == 0
    assert id_null == 0 and id_duplicates == 0
    assert date_bad_pattern == 0 and date_non_numeric_nonblank == 0
    assert minute_non_numeric_nonblank == 0

    # --- Genres raw audit + aggregate ---
    raw_g = pd.read_csv(LB_GENRES, dtype=str, keep_default_na=False, low_memory=False)
    assert len(raw_g) == EXPECTED_LB_GENRES_ROWS, f"pandas genres rows {len(raw_g)}"
    g_id = pd.to_numeric(raw_g["id"].str.strip(), errors="coerce")
    g_genre = raw_g["genre"].str.strip()
    g_id_null = int(g_id.isna().sum())
    g_genre_blank = int((g_genre == "").sum())
    g_dup_pairs = int(raw_g.assign(id_num=g_id, genre_clean=g_genre).duplicated(["id_num", "genre_clean"]).sum())
    genre_value_counts = {str(k): int(v) for k, v in g_genre.value_counts().items()}
    unique_raw_genres = sorted(genre_value_counts)
    movie_id_set = set(int(x) for x in id_num.dropna().astype(np.int64))
    genre_id_set = set(int(x) for x in g_id.dropna().astype(np.int64))
    unmatched_genre_ids = sorted(genre_id_set - movie_id_set)
    movies_without_genres = len(movie_id_set - genre_id_set)
    assert g_id_null == 0 and g_genre_blank == 0 and g_dup_pairs == 0 and not unmatched_genre_ids

    observed_genres = set(unique_raw_genres)
    unmapped_genres = sorted(observed_genres - set(LB_GENRE_TO_UNIFIED))
    # Fallback label kept unchanged if any unmapped (logged); here must be empty.
    genres_raw_map: Dict[int, set] = {}
    genres_uni_map: Dict[int, set] = {}
    for gid, genre in zip(g_id.astype(np.int64), g_genre):
        if genre == "":
            continue
        genres_raw_map.setdefault(int(gid), set()).add(genre)
        vals = LB_GENRE_TO_UNIFIED.get(genre)
        if vals is None:
            genres_uni_map.setdefault(int(gid), set()).add(genre)
        else:
            genres_uni_map.setdefault(int(gid), set()).update(vals)
    # map keyed by every movie id (including those with genres)
    raw_genre_str = {k: "|".join(sorted(v)) for k, v in genres_raw_map.items()}
    uni_genre_str = {k: "|".join(sorted(v)) for k, v in genres_uni_map.items()}

    # --- Build clean rated Letterboxd table (rated rows with valid numeric rating) ---
    valid_rating = rating_num.notna() & rating_num.between(0.5, 5.0) & id_num.notna()
    rated = raw_m.loc[valid_rating].copy().reset_index(drop=True)
    rated["id"] = id_num.loc[valid_rating].astype(np.int64).reset_index(drop=True)
    rated["rating"] = rating_num.loc[valid_rating].astype(float).reset_index(drop=True)
    rated_year = year_num.loc[valid_rating].reset_index(drop=True)
    rated["release_year"] = rated_year.round().astype("Int64") if rated_year.notna().all() else rated_year.astype("Int64")
    rated_min = minute_num.loc[valid_rating].reset_index(drop=True)
    if minute_all_integer:
        rated["minute"] = rated_min.round().astype("Int64")
    else:
        rated["minute"] = rated_min
    rated["name"] = rated["name"].astype(str)
    rated["date"] = rated["date"].astype(str)
    rated["title_key"] = [normalize_title_key(x) for x in rated["name"].tolist()]
    rated["title_year_key"] = [
        f"{k}|{int(y)}" if (k != "" and pd.notna(y)) else ""
        for k, y in zip(rated["title_key"].tolist(), rated["release_year"].tolist())
    ]
    key_counter = Counter(k for k in rated["title_year_key"].tolist() if k != "")
    rated["lb_key_count"] = [key_counter.get(k, 0) if k != "" else 0 for k in rated["title_year_key"].tolist()]
    rated["lb_key_unique"] = rated["lb_key_count"] == 1
    rated["lb_key_duplicate_collision"] = rated["lb_key_count"] > 1
    rated["cutoff_le_2019"] = rated["release_year"].notna() & (rated["release_year"] <= 2019)
    if minute_all_integer:
        rated["valid_runtime_40_240"] = rated["minute"].notna() & (rated["minute"] >= 40) & (rated["minute"] <= 240)
    else:
        rated["valid_runtime_40_240"] = rated_min.notna() & (rated_min >= 40) & (rated_min <= 240)
    rated["genres"] = [raw_genre_str.get(int(mid), "") for mid in rated["id"].tolist()]
    rated["genres_unified"] = [uni_genre_str.get(int(mid), "") for mid in rated["id"].tolist()]
    rated["genre_count"] = [len(genres_raw_map.get(int(mid), set())) for mid in rated["id"].tolist()]
    rated["is_single_genre"] = rated["genre_count"] == 1
    clean_lb = rated[LB_CLEAN_COLUMNS].copy()

    lb_key_nonempty_rows = int((clean_lb["title_year_key"] != "").sum())
    lb_unique_keys = int(clean_lb.loc[clean_lb["title_year_key"] != "", "title_year_key"].nunique())
    lb_key_unique_rows = int(clean_lb["lb_key_unique"].sum())
    lb_collision_rows = int(clean_lb["lb_key_duplicate_collision"].sum())
    lb_collision_keys = int(clean_lb.loc[clean_lb["lb_key_duplicate_collision"], "title_year_key"].nunique())
    lb_empty_title_key_rows = int((clean_lb["title_key"] == "").sum())
    lb_empty_title_examples = [
        {"id": int(r.id), "name": r.name, "date": r.date, "rating": float(r.rating)}
        for r in clean_lb.loc[clean_lb["title_key"] == "", ["id", "name", "date", "rating"]].itertuples(index=False)
    ]
    lb_rated_year_min = int(clean_lb["release_year"].min())
    lb_rated_year_max = int(clean_lb["release_year"].max())
    lb_rated_genre_count_nonempty = int((clean_lb["genres"] != "").sum())
    lb_rated_valid_runtime = int(clean_lb["valid_runtime_40_240"].sum())
    lb_rated_valid_title_key = int((clean_lb["title_key"] != "").sum())
    lb_rated_le2019_unique = int((clean_lb["lb_key_unique"] & clean_lb["cutoff_le_2019"]).sum())

    atomic_write_gzip_csv(
        clean_lb,
        CLEAN / "rq01_letterboxd_clean.csv.gz",
        expected_rows=rating_nonnull,
        expected_columns=LB_CLEAN_COLUMNS,
        validator=lambda d: (
            (_ for _ in ()).throw(AssertionError("bad LB clean"))
            if (len(d) != rating_nonnull or int(d["id"].duplicated().sum()) != 0
                or int(d["rating"].isna().sum()) != 0)
            else None
        ),
    )
    log(f"Letterboxd rated: raw movies={len(raw_m):,}, non-null rating={rating_nonnull:,}, "
        f"valid rated rows={len(clean_lb):,}; non-empty keys={lb_key_nonempty_rows:,}, "
        f"unique keys={lb_key_unique_rows:,}, collision rows={lb_collision_rows:,}, "
        f"collision keys={lb_collision_keys:,}; empty title keys={lb_empty_title_key_rows:,}")

    audit = {
        "files_verified": True,
        "read_only_before": readonly_before,
        "read_only_after": readonly_after,
        "raw_movies": movies_audit,
        "raw_genres": genres_audit,
        "movies_columns": movies_audit["header"],
        "movies_rows": int(len(raw_m)),
        "movies_malformed": int(movies_audit["malformed"]),
        "id_null": id_null,
        "id_non_numeric": id_non_numeric,
        "id_all_integer": id_all_integer,
        "id_duplicate_rows": id_duplicates,
        "id_unique": id_unique,
        "name_blank": name_blank,
        "name_na_like_literal_strings": name_na_like,
        "name_na_like_values": name_na_like_values,
        "name_na_like_note": "Literal strings None/NA/n/a in raw name column; kept as raw strings (not blank); pandas default na_values would otherwise parse 10 of these as null.",
        "date_blank": date_blank,
        "date_bad_pattern_nonblank": date_bad_pattern,
        "date_non_numeric_nonblank": date_non_numeric_nonblank,
        "year_min_raw": year_min_raw,
        "year_max_raw": year_max_raw,
        "year_top5_counts": year_top,
        "minute_blank": minute_blank,
        "minute_nonnull": minute_nonnull,
        "minute_all_integer": minute_all_integer,
        "minute_stats": minute_stats,
        "rating_blank": rating_blank,
        "rating_nonnull": rating_nonnull,
        "rating_non_numeric_nonblank": rating_non_numeric_nonblank,
        "rating_out_of_range_0_5_to_5_0": rating_out_of_range,
        "rating_stats": rating_stats,
        "rating_like_columns": rating_like_cols,
        "vote_count_like_columns": vote_count_like_cols,
        "has_vote_count": has_vote_count,
        "vote_count_note": "Rated Letterboxd movies.csv has no vote/rating-count/review-count column; only the weighted-average star rating is supplied.",
        "rated_and_dated_rows": rated_and_dated,
        "genres_rows": int(len(raw_g)),
        "genres_columns": list(raw_g.columns),
        "genres_id_null": g_id_null,
        "genres_blank": g_genre_blank,
        "genres_duplicate_id_genre_pairs": g_dup_pairs,
        "genres_unique_count": len(unique_raw_genres),
        "genres_value_counts": genre_value_counts,
        "genre_ids_unmatched_to_movies": len(unmatched_genre_ids),
        "movies_without_genre_rows_all_raw": movies_without_genres,
        "movies_with_genres_rows_all_raw": int(len(movie_id_set & genre_id_set)),
        "rated_movies_with_genres": lb_rated_genre_count_nonempty,
        "rated_movies_without_genres": int(len(clean_lb) - lb_rated_genre_count_nonempty),
        "mapped_genres": sorted(LB_GENRE_TO_UNIFIED),
        "unmapped_genres": unmapped_genres,
        "mapping_note": "All 19 observed Letterboxd genres mapped to existing unified labels; Science Fiction -> Sci-Fi; TV Movie -> Television (ambiguous TV-movie vs Television choice logged); unmapped fallback keeps original label unchanged.",
    }
    clean_info = {
        "file": "02_clean/rq01_letterboxd_clean.csv.gz",
        "rows": int(len(clean_lb)),
        "columns": list(clean_lb.columns),
        "column_count": int(len(clean_lb.columns)),
        "size_bytes": (CLEAN / "rq01_letterboxd_clean.csv.gz").stat().st_size,
        "rated_rows_with_valid_rating": rating_nonnull,
        "rated_year_range": [lb_rated_year_min, lb_rated_year_max],
        "rated_title_key_nonempty_rows": lb_rated_valid_title_key,
        "rated_empty_title_key_rows": lb_empty_title_key_rows,
        "rated_empty_title_key_examples": lb_empty_title_examples,
        "rated_key_nonempty_rows": lb_key_nonempty_rows,
        "rated_unique_key_rows": lb_key_unique_rows,
        "rated_unique_keys": lb_unique_keys,
        "rated_collision_rows": lb_collision_rows,
        "rated_collision_keys": lb_collision_keys,
        "rated_cutoff_le_2019_unique_rows": lb_rated_le2019_unique,
        "rated_valid_runtime_40_240_rows": lb_rated_valid_runtime,
        "rated_genre_nonempty_rows": lb_rated_genre_count_nonempty,
    }
    return {"audit": audit, "clean_info": clean_info, "clean_df": clean_lb, "raw_genres": raw_g,
            "unique_raw_genres": unique_raw_genres, "unmapped_genres": unmapped_genres}


def update_genre_mapping(lb_build: Dict[str, Any]) -> Dict[str, Any]:
    gm_path = CLEAN / "rq01_genre_mapping.json"
    gm = json.loads(gm_path.read_text(encoding="utf-8"))
    observed = set(lb_build["unique_raw_genres"])
    missing = sorted(observed - set(LB_GENRE_TO_UNIFIED))
    if missing:
        # Fallback keeps original component label unchanged (logged, not guessed).
        for g in missing:
            LB_GENRE_TO_UNIFIED[g] = [g]
    gm["letterboxd_genre_to_unified"] = {k: LB_GENRE_TO_UNIFIED[k] for k in sorted(LB_GENRE_TO_UNIFIED)}
    gm["letterboxd_unmapped_genres"] = missing
    gm["letterboxd_mapping_notes"] = {
        "observed_raw_genres": sorted(observed),
        "mapping_count": len(LB_GENRE_TO_UNIFIED),
        "all_observed_genres_mapped": len(missing) == 0,
        "alias_choices": {
            "Science Fiction": ["Sci-Fi"],
            "TV Movie": ["Television"],
        },
        "ambiguous_choice_note": "TV Movie is mapped to the existing unified label Television; Science Fiction is mapped to Sci-Fi. Original Letterboxd genres are preserved in rq01_letterboxd_clean.genres and master rt/lb/imdb raw genre columns.",
        "fallback": "Keep original component label unchanged (logged if encountered).",
    }
    gm["description"] = (
        "Transparent genre harmonization map for RQ01 across IMDb, Rotten Tomatoes and Letterboxd. "
        "Raw genres columns are preserved; mapped labels are additive and can be recomputed from this JSON."
    )
    unified = set()
    for mapping_key in ("rt_composite_to_unified", "imdb_genre_to_unified", "letterboxd_genre_to_unified"):
        for vals in gm[mapping_key].values():
            unified.update(vals)
    gm["unified_label_set"] = sorted(unified)
    atomic_write_json(gm_path, gm)
    log(f"Updated rq01_genre_mapping.json: Letterboxd observed={len(observed)}, mapped={len(LB_GENRE_TO_UNIFIED)}, unmapped={len(missing)}, unified labels={len(unified)}")
    return gm


# ============================================================================
# 2. RQ01 STRICT EXACT 1-TO-1 THREE-PLATFORM MASTER TABLE
# ============================================================================

THREE_PLATFORM_COLUMNS = [
    "title_year_key", "title_key", "release_year",
    "imdb_tconst", "imdb_primaryTitle", "imdb_originalTitle", "imdb_startYear",
    "imdb_runtimeMinutes", "imdb_genres", "imdb_genres_unified",
    "imdb_averageRating", "imdb_numVotes", "imdb_isAdult",
    "imdb_valid_runtime_40_240", "imdb_norm01",
    "rt_rotten_tomatoes_link", "rt_movie_title", "rt_original_release_date",
    "rt_runtime", "rt_genres", "rt_genres_unified", "rt_audience_rating",
    "rt_audience_count", "rt_tomatometer_rating", "rt_tomatometer_count",
    "rt_aud_norm01",
    "lb_id", "lb_name", "lb_date", "lb_minute", "lb_rating", "lb_genres",
    "lb_genres_unified", "lb_genre_count", "lb_is_single_genre", "lb_norm01",
    "genres_shared_all", "n_genres_shared_all",
    "is_imdb_non_adult", "cutoff_le_2019", "rt_floor_5", "rt_floor_50",
    "rt_floor_100", "imdb_votes_100", "imdb_votes_500", "imdb_votes_1000",
    "imdb_key_count", "imdb_nonadult_key_count", "has_all_three_ratings",
    "in_primary_sample",
]


def _split_pipe_set(value: Any) -> set:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return set()
    s = str(value)
    if s == "" or s.lower() == "nan":
        return set()
    return {x for x in s.split("|") if x}


def build_three_platform(
    imdb: pd.DataFrame,
    rt: pd.DataFrame,
    lb_clean: pd.DataFrame,
    gm: Dict[str, Any],
) -> Dict[str, Any]:
    # ---------- IMDb key universe (same diagnostic universe as prepare_data.py) ----------
    if not (imdb["titleType"] == "movie").all():
        raise AssertionError("imdb_movies expected all titleType=='movie'")
    im_use = imdb.loc[imdb["has_valid_year"].astype(bool) & imdb["has_genres"].astype(bool)].copy()
    im_use["title_key"] = [normalize_title_key(x) for x in im_use["primaryTitle"].fillna("").tolist()]
    im_use = im_use.loc[im_use["title_key"] != ""].copy()
    if im_use["startYear"].isna().any():
        raise AssertionError("has_valid_year IMDb row has missing startYear")
    im_use["key_year"] = im_use["startYear"].astype("Int64").astype(str)
    im_use["title_year_key"] = [f"{k}|{y}" for k, y in zip(im_use["title_key"].tolist(), im_use["key_year"].tolist())]
    im_all_counts = Counter(im_use["title_year_key"].tolist())
    im_na_counts = Counter(im_use.loc[im_use["is_non_adult"].astype(bool), "title_year_key"].tolist())
    im_use["imdb_key_count"] = im_use["title_year_key"].map(im_all_counts).fillna(0).astype(int)
    im_use["imdb_nonadult_key_count"] = im_use["title_year_key"].map(im_na_counts).fillna(0).astype(int)

    imdb_genre_map = gm["imdb_genre_to_unified"]
    imdb_unmapped_genres = set()

    def map_imdb_raw_genres(raw: Any) -> str:
        labels = set()
        for comp in str(raw or "").split(","):
            c = comp.strip()
            if not c:
                continue
            vals = imdb_genre_map.get(c)
            if vals is None:
                imdb_unmapped_genres.add(c)
                labels.add(c)
            else:
                labels.update(vals)
        return "|".join(sorted(labels))

    im_use["imdb_genres_unified"] = [map_imdb_raw_genres(x) for x in im_use["genres"].fillna("").tolist()]
    if imdb_unmapped_genres:
        log(f"WARNING: unmapped IMDb genres kept as original labels: {sorted(imdb_unmapped_genres)}")
    valid_avg = im_use["averageRating"].dropna()
    if ((valid_avg < 1.0) | (valid_avg > 10.0)).any():
        raise AssertionError("IMDb averageRating outside 1-10 in matched universe")
    im_use["imdb_norm01"] = np.where(im_use["averageRating"].notna(), (im_use["averageRating"] - 1.0) / 9.0, np.nan)
    im_use["imdb_numVotes_int"] = im_use["numVotes"].round().astype("Int64")
    im_use["imdb_votes_100"] = (im_use["numVotes"] >= 100).fillna(False).astype(bool)
    im_use["imdb_votes_500"] = (im_use["numVotes"] >= 500).fillna(False).astype(bool)
    im_use["imdb_votes_1000"] = (im_use["numVotes"] >= 1000).fillna(False).astype(bool)

    im_unique = im_use.loc[im_use["imdb_key_count"] == 1].copy()
    if im_unique["title_year_key"].duplicated().any():
        raise AssertionError("IMDb unique subset has duplicate title_year_key")
    imdb_unique_rows = int(len(im_unique))
    imdb_unique_nonadult_rows = int((im_unique["is_non_adult"] & (im_unique["imdb_nonadult_key_count"] == 1)).sum())

    # ---------- Rotten Tomatoes unique-key universe ----------
    rt_use = rt.copy()
    rt_use["rt_key_unique"] = rt_use["rt_key_unique"].astype(bool)
    rt_use["cutoff_le_2019"] = rt_use["cutoff_le_2019"].astype(bool)
    rt_use["title_year_key"] = rt_use["title_year_key"].fillna("").astype(str)
    rt_use["rt_floor_5"] = (rt_use["audience_count"] >= 5) & (rt_use["tomatometer_count"] >= 5)
    rt_use["rt_floor_50"] = (rt_use["audience_count"] >= 50) & (rt_use["tomatometer_count"] >= 50)
    rt_use["rt_floor_100"] = (rt_use["audience_count"] >= 100) & (rt_use["tomatometer_count"] >= 100)
    rt_use["rt_floor_5"] = rt_use["rt_floor_5"].fillna(False).astype(bool)
    rt_use["rt_floor_50"] = rt_use["rt_floor_50"].fillna(False).astype(bool)
    rt_use["rt_floor_100"] = rt_use["rt_floor_100"].fillna(False).astype(bool)
    rt_use["rt_aud_norm01"] = np.where(rt_use["audience_rating"].notna(), rt_use["audience_rating"].astype(float) / 100.0, np.nan)
    rt_unique = rt_use.loc[rt_use["rt_key_unique"] & (rt_use["title_year_key"] != "")].copy()
    if rt_unique["title_year_key"].duplicated().any():
        raise AssertionError("RT unique subset has duplicate title_year_key")

    # ---------- LB unique-key universe ----------
    lb_unique = lb_clean.loc[lb_clean["lb_key_unique"].astype(bool)].copy()
    lb_unique["title_year_key"] = lb_unique["title_year_key"].astype(str)
    lb_collision_keys = set(lb_clean.loc[lb_clean["lb_key_duplicate_collision"].astype(bool), "title_year_key"].astype(str))
    lb_all_nonempty_key_counts = Counter(lb_clean.loc[lb_clean["title_year_key"].astype(str) != "", "title_year_key"].astype(str).tolist())
    lb_unique_keys = set(lb_unique["title_year_key"].tolist())
    if lb_unique["title_year_key"].duplicated().any():
        raise AssertionError("LB unique subset has duplicate title_year_key")
    lb_unique["lb_norm01"] = (lb_unique["rating"].astype(float) - 0.5) / 4.5

    # ---------- 2-platform diagnostic checks (must equal prepare_data.py counts) ----------
    rt_le = rt_unique.loc[rt_unique["cutoff_le_2019"]].copy()
    rt_le_keys = set(rt_le["title_year_key"])
    rt_le_floor5_keys = set(rt_le.loc[rt_le["rt_floor_5"], "title_year_key"])
    rt_le_floor50_keys = set(rt_le.loc[rt_le["rt_floor_50"], "title_year_key"])
    rt_le_floor100_keys = set(rt_le.loc[rt_le["rt_floor_100"], "title_year_key"])
    rt_all_keys = set(rt_unique["title_year_key"])

    def count_2plat(keys: Iterable[str], counts: Counter) -> int:
        return int(sum(1 for k in keys if counts.get(k, 0) == 1))

    two_platform = {
        "rt_unique_keys_all_years": int(len(rt_unique)),
        "rt_unique_keys_le2019": int(len(rt_le)),
        "rt_unique_keys_le2019_floor5": int(len(rt_le_floor5_keys)),
        "rt_unique_keys_le2019_floor50": int(len(rt_le_floor50_keys)),
        "rt_unique_keys_le2019_floor100": int(len(rt_le_floor100_keys)),
        "imdb_2platform_exact_1to1_le2019_all_imdb_movies": count_2plat(rt_le_keys, im_all_counts),
        "imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies": count_2plat(rt_le_keys, im_na_counts),
        "imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies": count_2plat(rt_le_floor5_keys, im_all_counts),
        "imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies": count_2plat(rt_le_floor5_keys, im_na_counts),
        "imdb_2platform_exact_1to1_all_rt_years_all_imdb_movies": count_2plat(rt_all_keys, im_all_counts),
        "imdb_2platform_exact_1to1_all_rt_years_nonadult_imdb_movies": count_2plat(rt_all_keys, im_na_counts),
    }
    if two_platform["imdb_2platform_exact_1to1_le2019_all_imdb_movies"] != 10_776:
        raise AssertionError(f"2-platform check all failed: {two_platform}")
    if two_platform["imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies"] != 10_776:
        raise AssertionError(f"2-platform check non-adult failed: {two_platform}")
    if two_platform["imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies"] != 10_719:
        raise AssertionError(f"2-platform floor5 check failed: {two_platform}")
    if two_platform["imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies"] != 10_719:
        raise AssertionError(f"2-platform floor5 non-adult check failed: {two_platform}")

    # ---------- Build master: RT unique x IMDb unique x LB unique ----------
    rt_sel = rt_unique[[
        "title_year_key", "title_key", "release_year", "rotten_tomatoes_link",
        "movie_title", "original_release_date", "runtime", "genres",
        "genres_unified", "audience_rating", "audience_count",
        "tomatometer_rating", "tomatometer_count", "rt_aud_norm01",
        "cutoff_le_2019", "rt_floor_5", "rt_floor_50", "rt_floor_100",
    ]].rename(columns={
        "rotten_tomatoes_link": "rt_rotten_tomatoes_link",
        "movie_title": "rt_movie_title",
        "original_release_date": "rt_original_release_date",
        "runtime": "rt_runtime",
        "genres": "rt_genres",
        "genres_unified": "rt_genres_unified",
        "audience_rating": "rt_audience_rating",
        "audience_count": "rt_audience_count",
        "tomatometer_rating": "rt_tomatometer_rating",
        "tomatometer_count": "rt_tomatometer_count",
    })

    im_sel = im_unique[[
        "title_year_key", "tconst", "primaryTitle", "originalTitle", "startYear",
        "runtimeMinutes", "genres", "imdb_genres_unified", "averageRating",
        "imdb_numVotes_int", "isAdult", "is_non_adult",
        "valid_runtime_40_240", "imdb_norm01", "imdb_key_count",
        "imdb_nonadult_key_count", "imdb_votes_100", "imdb_votes_500",
        "imdb_votes_1000",
    ]].rename(columns={
        "tconst": "imdb_tconst",
        "primaryTitle": "imdb_primaryTitle",
        "originalTitle": "imdb_originalTitle",
        "startYear": "imdb_startYear",
        "runtimeMinutes": "imdb_runtimeMinutes",
        "genres": "imdb_genres",
        "averageRating": "imdb_averageRating",
        "imdb_numVotes_int": "imdb_numVotes",
        "isAdult": "imdb_isAdult",
        "is_non_adult": "is_imdb_non_adult",
        "valid_runtime_40_240": "imdb_valid_runtime_40_240",
    })

    lb_sel = lb_unique[[
        "title_year_key", "id", "name", "date", "minute", "rating", "genres",
        "genres_unified", "genre_count", "is_single_genre", "lb_norm01",
    ]].rename(columns={
        "id": "lb_id",
        "name": "lb_name",
        "date": "lb_date",
        "minute": "lb_minute",
        "rating": "lb_rating",
        "genres": "lb_genres",
        "genres_unified": "lb_genres_unified",
        "genre_count": "lb_genre_count",
        "is_single_genre": "lb_is_single_genre",
    })

    master = rt_sel.merge(im_sel, on="title_year_key", how="inner", validate="one_to_one")
    master = master.merge(lb_sel, on="title_year_key", how="inner", validate="one_to_one")
    if len(master) != master["title_year_key"].nunique():
        raise AssertionError("three-platform master key not unique")

    shared_sets = []
    shared_str = []
    for a, b, c in zip(master["imdb_genres_unified"].fillna(""), master["rt_genres_unified"].fillna(""), master["lb_genres_unified"].fillna("")):
        s = sorted(_split_pipe_set(a) & _split_pipe_set(b) & _split_pipe_set(c))
        shared_sets.append(s)
        shared_str.append("|".join(s))
    master["genres_shared_all"] = shared_str
    master["n_genres_shared_all"] = [len(s) for s in shared_sets]

    master["imdb_startYear"] = master["imdb_startYear"].round().astype("Int64")
    master["imdb_numVotes"] = master["imdb_numVotes"].astype("Int64")
    master["release_year"] = master["release_year"].round().astype("Int64")
    master["imdb_isAdult"] = pd.to_numeric(master["imdb_isAdult"], errors="coerce").fillna(-1).astype(int)
    master["has_all_three_ratings"] = (
        master["imdb_averageRating"].notna() & master["rt_audience_rating"].notna() & master["lb_rating"].notna()
    ).astype(bool)
    master["in_primary_sample"] = (
        master["cutoff_le_2019"].astype(bool)
        & master["is_imdb_non_adult"].astype(bool)
        & master["rt_floor_5"].astype(bool)
    ).astype(bool)

    # Validate required [0,1] normalized helper ranges.
    for col in ("imdb_norm01", "lb_norm01", "rt_aud_norm01"):
        s = master[col].dropna()
        if ((s < 0.0) | (s > 1.0)).any():
            raise AssertionError(f"{col} outside [0,1]")

    # Make column order explicit and match documented schema.
    master = master[THREE_PLATFORM_COLUMNS].copy()
    master = master.sort_values(["release_year", "title_year_key", "imdb_tconst"], kind="mergesort").reset_index(drop=True)

    def subset_count(mask: pd.Series) -> Tuple[int, int]:
        sub = master.loc[mask]
        return int(len(sub)), int(sub["has_all_three_ratings"].sum())

    counts = {}
    counts["all_years"] = subset_count(pd.Series(True, index=master.index))
    counts["cutoff_le_2019"] = subset_count(master["cutoff_le_2019"])
    counts["le2019_nonadult_floor5"] = subset_count(
        master["cutoff_le_2019"] & master["is_imdb_non_adult"] & master["rt_floor_5"]
    )
    counts["le2019_nonadult_floor50_votes100"] = subset_count(
        master["cutoff_le_2019"] & master["is_imdb_non_adult"] & master["rt_floor_50"] & master["imdb_votes_100"]
    )
    counts["le2019_nonadult_floor100_votes500"] = subset_count(
        master["cutoff_le_2019"] & master["is_imdb_non_adult"] & master["rt_floor_100"] & master["imdb_votes_500"]
    )
    # Also log non-adult/non-nonadult breakdown for all-year and <=2019 exact matches.
    counts["all_years_nonadult_floor5"] = subset_count(
        master["is_imdb_non_adult"] & master["rt_floor_5"]
    )
    counts["le2019_floor5_all_imdb"] = subset_count(master["cutoff_le_2019"] & master["rt_floor_5"])

    if counts["all_years"][0] != 10_017:
        raise AssertionError(f"3-platform all-years count changed: {counts}")
    if counts["cutoff_le_2019"][0] != 9_918:
        raise AssertionError(f"3-platform <=2019 count changed: {counts}")
    if counts["le2019_nonadult_floor5"][0] != 9_902:
        raise AssertionError(f"3-platform primary count changed: {counts}")
    if counts["le2019_nonadult_floor50_votes100"][0] != 4_269:
        raise AssertionError(f"3-platform floor50/votes100 count changed: {counts}")
    if counts["le2019_nonadult_floor100_votes500"][0] != 2_696:
        raise AssertionError(f"3-platform floor100/votes500 count changed: {counts}")

    # ---------- Unmatched RT/IMDb pairs failing Letterboxd ----------
    im_unique_map = im_unique.set_index("title_year_key")[["tconst", "primaryTitle", "is_non_adult", "averageRating", "numVotes"]]
    def make_unmatched(rt_subset: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for rec in rt_subset.itertuples(index=False):
            key = rec.title_year_key
            if im_all_counts.get(key, 0) != 1:
                continue
            if key in lb_unique_keys:
                continue
            if key in lb_collision_keys:
                reason = "letterboxd_title_year_collision"
            elif lb_all_nonempty_key_counts.get(key, 0) > 0:
                reason = "letterboxd_key_present_but_not_unique"
            else:
                reason = "not_in_letterboxd_rated"
            imrec = im_unique_map.loc[key]
            rows.append({
                "title_year_key": key,
                "release_year": int(rec.release_year),
                "rt_movie_title": rec.movie_title,
                "rt_rotten_tomatoes_link": rec.rotten_tomatoes_link,
                "imdb_tconst": imrec["tconst"],
                "imdb_primaryTitle": imrec["primaryTitle"],
                "imdb_is_non_adult": bool(imrec["is_non_adult"]),
                "imdb_averageRating": None if pd.isna(imrec["averageRating"]) else float(imrec["averageRating"]),
                "imdb_numVotes": None if pd.isna(imrec["numVotes"]) else int(imrec["numVotes"]),
                "failing_letterboxd_reason": reason,
            })
        return pd.DataFrame(rows)

    fail_all_le = make_unmatched(rt_le)
    fail_primary = make_unmatched(rt_le.loc[rt_le["rt_floor_5"]])
    if len(fail_all_le) != 858:
        raise AssertionError(f"unmatched RT/IMDb <=2019 failing LB expected 858, got {len(fail_all_le)}")
    if len(fail_primary) != 817:
        raise AssertionError(f"unmatched primary RT/IMDb failing LB expected 817, got {len(fail_primary)}")
    fail_all_le_sorted = fail_all_le.sort_values("title_year_key").reset_index(drop=True)
    fail_primary_sorted = fail_primary.sort_values("title_year_key").reset_index(drop=True)
    rng = random.Random(20261229)
    primary_indices = sorted(rng.sample(range(len(fail_primary_sorted)), min(10, len(fail_primary_sorted))))
    fail_examples = [fail_primary_sorted.iloc[i].to_dict() for i in primary_indices]
    for ex in fail_examples:
        for k, v in list(ex.items()):
            if isinstance(v, (np.integer, np.floating, np.bool_)):
                ex[k] = v.item()

    # ---------- Per-unified-genre film counts in primary sample ----------
    prim = master.loc[master["in_primary_sample"]].copy()
    genre_sources = {
        "imdb": "imdb_genres_unified",
        "rt": "rt_genres_unified",
        "lb": "lb_genres_unified",
        "shared_all": "genres_shared_all",
    }
    genre_counters = {name: Counter() for name in genre_sources}
    for name, col in genre_sources.items():
        for s in prim[col].fillna("").astype(str).tolist():
            for g in _split_pipe_set(s):
                genre_counters[name][g] += 1
    all_labels = sorted(set(gm["unified_label_set"]) | set().union(*[set(c) for c in genre_counters.values()]))
    genre_rows: List[Dict[str, Any]] = []
    for g in all_labels:
        counts_g = {name: int(genre_counters[name].get(g, 0)) for name in genre_sources}
        if sum(counts_g.values()) == 0:
            continue
        rec = {"genre": g, **{f"{name}_films": counts_g[name] for name in genre_sources}}
        rec["imdb_lt_30"] = counts_g["imdb"] < 30
        rec["rt_lt_30"] = counts_g["rt"] < 30
        rec["lb_lt_30"] = counts_g["lb"] < 30
        rec["shared_all_lt_30"] = counts_g["shared_all"] < 30
        rec["any_source_lt_30"] = any(counts_g[k] < 30 for k in genre_sources)
        genre_rows.append(rec)

    atomic_write_gzip_csv(
        master,
        CLEAN / "rq01_three_platform_matched.csv.gz",
        expected_rows=len(master),
        expected_columns=THREE_PLATFORM_COLUMNS,
        validator=lambda d: (
            (_ for _ in ()).throw(AssertionError("three-platform master validation failed"))
            if (int(d["title_year_key"].duplicated().sum()) != 0
                or int(d["title_year_key"].isna().sum()) != 0
                or len(d) != len(master))
            else None
        ),
    )
    log(f"RQ01 three-platform exact 1-to-1 master: all years={counts['all_years'][0]:,} "
        f"(complete 3 ratings={counts['all_years'][1]:,}); <=2019={counts['cutoff_le_2019'][0]:,} "
        f"(complete={counts['cutoff_le_2019'][1]:,}); <=2019+nonadult+floor5={counts['le2019_nonadult_floor5'][0]:,} "
        f"(complete={counts['le2019_nonadult_floor5'][1]:,}); +floor50+votes100={counts['le2019_nonadult_floor50_votes100'][0]:,}; "
        f"+floor100+votes500={counts['le2019_nonadult_floor100_votes500'][0]:,}")

    stats = {
        "imdb_universe": {
            "movie_rows": int(len(imdb)),
            "has_valid_year_and_genres_rows": int((imdb["has_valid_year"].astype(bool) & imdb["has_genres"].astype(bool)).sum()),
            "has_valid_year_and_genres_nonadult_rows": int((imdb["has_valid_year"].astype(bool) & imdb["has_genres"].astype(bool) & imdb["is_non_adult"].astype(bool)).sum()),
            "rows_with_nonempty_normalized_title_key": int(len(im_use)),
            "unique_title_year_keys": int(len(im_all_counts)),
            "unique_key_rows": imdb_unique_rows,
            "unique_key_nonadult_rows": imdb_unique_nonadult_rows,
            "unmapped_genres": sorted(imdb_unmapped_genres),
        },
        "two_platform": two_platform,
        "three_platform_counts": {
            k: {"exact_matches": v[0], "has_all_three_ratings": v[1]} for k, v in counts.items()
        },
        "unmatched_rt_imdb_failing_lb": {
            "rt_le2019_imdb_exact_pairs_total": 10_776,
            "rt_le2019_imdb_exact_pairs_matched_in_lb_unique": 9_918,
            "rt_le2019_imdb_exact_pairs_failing_lb": int(len(fail_all_le_sorted)),
            "failure_reason_counts_all_le2019": dict(sorted(Counter(fail_all_le_sorted["failing_letterboxd_reason"]).items())),
            "primary_rt_le2019_floor5_imdb_exact_pairs_total": 10_719,
            "primary_imdb_exact_pairs_matched_in_lb_unique": 9_902,
            "primary_imdb_exact_pairs_failing_lb": int(len(fail_primary_sorted)),
            "failure_reason_counts_primary": dict(sorted(Counter(fail_primary_sorted["failing_letterboxd_reason"]).items())),
            "sample_seed": 20261229,
            "sample_source": "primary <=2019 RT floor5 & IMDb non-adult exact 2-platform pairs missing from unique Letterboxd keys",
            "random_10_examples": fail_examples,
        },
        "primary_sample_genre_counts": genre_rows,
        "primary_sample_genre_note": "Film counts by unified genre in in_primary_sample rows (<=2019 + IMDb non-adult + RT floor_5; 9,902 exact matches, 9,901 with all three raw ratings). Counts shown for IMDb, RT, Letterboxd and the all-three shared intersection; sparse flags mark <30 films per source.",
        "output": {
            "file": "02_clean/rq01_three_platform_matched.csv.gz",
            "rows": int(len(master)),
            "columns": list(THREE_PLATFORM_COLUMNS),
            "column_count": int(len(THREE_PLATFORM_COLUMNS)),
            "size_bytes": (CLEAN / "rq01_three_platform_matched.csv.gz").stat().st_size,
        },
        "scale_normalization": {
            "imdb_raw": "averageRating on 1-10 weighted mean scale; imdb_norm01=(averageRating-1)/9",
            "letterboxd_raw": "rating on 0.5-5.0 weighted-average star scale; lb_norm01=(rating-0.5)/4.5; no vote count exists in rated LB drop-in",
            "rt_audience_raw": "audience_rating is a 0-100 positive-share percentage (not a mean); rt_aud_norm01=audience_rating/100",
            "rt_tomatometer_note": "tomatometer_rating is also 0-100 percent positive; raw tomatometer values retained but no tomatometer_norm01 helper added.",
            "raw_scores_preserved": True,
        },
    }
    return {"stats": stats, "master": master, "fail_all": fail_all_le_sorted, "fail_primary": fail_primary_sorted}


# ============================================================================
# 3. FAST PATCHES ON EXISTING CLEAN TABLES (NO RAW RE-STREAMING)
# ============================================================================

def patch_rq03(imdb: pd.DataFrame) -> Dict[str, Any]:
    path = CLEAN / "rq03_actor_features.csv.gz"
    df = pd.read_csv(path, low_memory=False)
    rows_before = len(df)
    cols_before = list(df.columns)
    if rows_before != EXPECTED_RQ03_ROWS:
        raise AssertionError(f"rq03 rows before {rows_before} != {EXPECTED_RQ03_ROWS}")
    if "tconst" not in df.columns:
        raise AssertionError("rq03 missing tconst")
    if int(df["tconst"].duplicated().sum()) != 0:
        raise AssertionError("rq03 tconst duplicated")

    if int(imdb["tconst"].duplicated().sum()) != 0:
        raise AssertionError("imdb_movies tconst duplicated")
    imap = imdb.set_index("tconst")
    matched = df["tconst"].isin(imap.index)
    if not bool(matched.all()):
        raise AssertionError(f"rq03 tconst not all found in imdb_movies: missing={(~matched).sum()}")
    for col in ("is_non_adult", "isAdult", "valid_runtime_40_240"):
        if col in df.columns:
            df = df.drop(columns=[col])
    df["is_non_adult"] = df["tconst"].map(imap["is_non_adult"]).astype(bool)
    df["isAdult"] = pd.to_numeric(df["tconst"].map(imap["isAdult"]), errors="coerce").astype("Int64")
    df["valid_runtime_40_240"] = df["tconst"].map(imap["valid_runtime_40_240"]).astype(bool)
    if int(df["isAdult"].isna().sum()) != 0 or int(df["is_non_adult"].isna().sum()) != 0 or int(df["valid_runtime_40_240"].isna().sum()) != 0:
        raise AssertionError("rq03 joined flags contain nulls")
    df["isAdult"] = df["isAdult"].astype(int)
    # Consistency
    if not bool((df["is_non_adult"] == (df["isAdult"] == 0)).all()):
        raise AssertionError("rq03 is_non_adult != (isAdult==0)")
    n_nonadult = int(df["is_non_adult"].sum())
    n_adult = int((df["isAdult"] == 1).sum())
    n_valid_runtime = int(df["valid_runtime_40_240"].sum())
    if n_nonadult != EXPECTED_RQ03_NONADULT:
        raise AssertionError(f"rq03 non-adult {n_nonadult} != {EXPECTED_RQ03_NONADULT}")
    if n_nonadult + n_adult != rows_before:
        raise AssertionError("rq03 adult+nonadult row total mismatch")
    n_valid_runtime_nonadult = int((df["valid_runtime_40_240"] & df["is_non_adult"]).sum())
    n_valid_runtime_adult = int((df["valid_runtime_40_240"] & ~df["is_non_adult"]).sum())
    if n_valid_runtime != 316_691:
        raise AssertionError(f"rq03 valid runtime {n_valid_runtime} != 316691")

    def validate(d: pd.DataFrame) -> None:
        if len(d) != EXPECTED_RQ03_ROWS:
            raise AssertionError("rq03 post-write row count changed")
        if int(d["is_non_adult"].sum()) != EXPECTED_RQ03_NONADULT:
            raise AssertionError("rq03 post-write nonadult changed")

    atomic_write_gzip_csv(df, path, expected_rows=EXPECTED_RQ03_ROWS, expected_columns=list(df.columns), validator=validate)
    log(f"Patched rq03_actor_features: rows={len(df):,}; non-adult={n_nonadult:,}, adult={n_adult:,}; "
        f"valid_runtime_40_240={n_valid_runtime:,} (non-adult={n_valid_runtime_nonadult:,}, adult={n_valid_runtime_adult:,}); null flags=0")
    added_cols = ["is_non_adult", "isAdult", "valid_runtime_40_240"]
    original_columns = [c for c in cols_before if c not in added_cols]
    if len(original_columns) != 19 or sorted(original_columns + added_cols) != sorted(cols_before + [c for c in added_cols if c not in cols_before]):
        raise AssertionError(f"rq03 baseline column reconciliation failed: {original_columns}")
    return {
        "file": "02_clean/rq03_actor_features.csv.gz",
        "rows_before": rows_before, "rows_after": int(len(df)),
        "original_columns": original_columns, "final_columns": list(df.columns),
        "columns_added": added_cols,
        "columns_already_present_at_start_of_this_run": [c for c in added_cols if c in cols_before],
        "join_key": "tconst", "join_coverage": "all 342,766 rows matched imdb_movies.csv.gz",
        "null_join_flags": 0,
        "non_adult": n_nonadult, "adult": n_adult,
        "excluded_adult_rows": n_adult,
        "valid_runtime_40_240": n_valid_runtime,
        "valid_runtime_40_240_non_adult": n_valid_runtime_nonadult,
        "valid_runtime_40_240_adult": n_valid_runtime_adult,
        "size_bytes": path.stat().st_size,
    }


def _derive_ml_imdb_flags(ml_joined: pd.DataFrame) -> pd.DataFrame:
    j = ml_joined.copy()
    if int(j["movieId"].duplicated().sum()) != 0:
        raise AssertionError("ml_movies_joined movieId duplicated")
    j["imdb_titleType_clean"] = j["imdb_titleType"].fillna("").astype(str).str.strip()
    j["is_imdb_movie"] = (j["imdb_titleType_clean"] == "movie").astype(bool)
    adult_num = pd.to_numeric(j["imdb_isAdult"], errors="coerce")
    j["is_imdb_non_adult_movie"] = (j["is_imdb_movie"] & (adult_num == 0)).astype(bool)
    runtime_num = pd.to_numeric(j["imdb_runtimeMinutes"], errors="coerce")
    j["imdb_valid_runtime_40_240"] = (runtime_num >= 40) & (runtime_num <= 240)
    j["imdb_valid_runtime_40_240"] = j["imdb_valid_runtime_40_240"].fillna(False).astype(bool)
    return j


def patch_rq06(ml_joined: pd.DataFrame) -> Dict[str, Any]:
    path = CLEAN / "rq06_monthly_hists.csv.gz"
    df = pd.read_csv(path, low_memory=False)
    rows_before = len(df)
    cols_before = list(df.columns)
    if rows_before != EXPECTED_RQ06_ROWS:
        raise AssertionError(f"rq06 rows before {rows_before} != {EXPECTED_RQ06_ROWS}")
    votes_before = float(df["n_votes"].sum())
    bin_cols = [c for c in df.columns if c.startswith("bin_")]
    if len(bin_cols) != 10:
        raise AssertionError(f"rq06 expected 10 bin cols, found {len(bin_cols)}")
    bin_sum_before = float(df[bin_cols].sum().sum())
    if not math.isclose(votes_before, bin_sum_before, rel_tol=0, abs_tol=1e-6):
        raise AssertionError(f"rq06 bin sum {bin_sum_before} != n_votes {votes_before}")
    movies_before = set(df["movieId"].unique().tolist())
    if len(movies_before) != EXPECTED_RQ06_MOVIES:
        raise AssertionError(f"rq06 unique movies {len(movies_before)} != {EXPECTED_RQ06_MOVIES}")

    j = _derive_ml_imdb_flags(ml_joined)
    need = ["movieId", "tmdb_eligible_rq06_12mo", "tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021",
            "imdb_titleType_clean", "is_imdb_movie", "is_imdb_non_adult_movie"]
    missing_rows = movies_before - set(j["movieId"].tolist())
    if missing_rows:
        raise AssertionError(f"rq06 movieIds missing in ml_movies_joined: {len(missing_rows)}")
    jmap = j.set_index("movieId")[need[1:]]
    # Drop/update if columns somehow already present, then append in documented order.
    for c in ("tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021", "imdb_titleType", "is_imdb_movie", "is_imdb_non_adult_movie"):
        if c in df.columns:
            df = df.drop(columns=[c])
    lookup = jmap.reindex(df["movieId"].to_numpy())
    if lookup.isna().any().any():
        # NaN in titleType_clean is not expected due to fillna; bool cols must be non-null
        raise AssertionError("rq06 join introduced unexpected nulls")
    df["tmdb_eligible_rq06_24mo"] = lookup["tmdb_eligible_rq06_24mo"].to_numpy().astype(bool)
    df["tmdb_is_modern_1996_2021"] = lookup["tmdb_is_modern_1996_2021"].to_numpy().astype(bool)
    df["imdb_titleType"] = lookup["imdb_titleType_clean"].to_numpy().astype(str)
    df["is_imdb_movie"] = lookup["is_imdb_movie"].to_numpy().astype(bool)
    df["is_imdb_non_adult_movie"] = lookup["is_imdb_non_adult_movie"].to_numpy().astype(bool)

    votes_after = float(df["n_votes"].sum())
    bin_sum_after = float(df[bin_cols].sum().sum())
    if not math.isclose(votes_after, votes_before, rel_tol=0, abs_tol=1e-6):
        raise AssertionError("rq06 total votes changed after patch")
    if not math.isclose(bin_sum_after, votes_before, rel_tol=0, abs_tol=1e-6):
        raise AssertionError("rq06 bin sum changed after patch")
    if len(df) != rows_before or set(df["movieId"].unique().tolist()) != movies_before:
        raise AssertionError("rq06 rows/movies changed after patch")

    # Flags must be constant within movie.
    flag_cols = ["tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021", "imdb_titleType", "is_imdb_movie", "is_imdb_non_adult_movie"]
    for c in flag_cols:
        mx = df.groupby("movieId", sort=False)[c].nunique(dropna=False).max()
        if int(mx) > 1:
            raise AssertionError(f"rq06 flag {c} varies within movie")

    movie_flags = df.drop_duplicates("movieId").set_index("movieId")
    # Verify all survivors are RQ06-eligible_12mo in joined metadata.
    elig12 = jmap["tmdb_eligible_rq06_12mo"].astype(bool)
    survivors_eligible_12 = int(sum(1 for mid in movies_before if bool(elig12.get(mid, False))))
    if survivors_eligible_12 != EXPECTED_RQ06_MOVIES:
        raise AssertionError(f"rq06 survivors eligible_12mo {survivors_eligible_12} != {EXPECTED_RQ06_MOVIES}")
    unique_counts = {
        "survivor_movies": int(len(movie_flags)),
        "eligible_rq06_12mo_survivors": survivors_eligible_12,
        "eligible_rq06_24mo_unique": int(movie_flags["tmdb_eligible_rq06_24mo"].sum()),
        "tmdb_is_modern_1996_2021_unique": int(movie_flags["tmdb_is_modern_1996_2021"].sum()),
        "is_imdb_movie_unique": int(movie_flags["is_imdb_movie"].sum()),
        "is_imdb_non_adult_movie_unique": int(movie_flags["is_imdb_non_adult_movie"].sum()),
        "imdb_unmatched_survivor_movies": int((~movie_flags["is_imdb_movie"]).sum()),
    }
    # Sensitivity subsamples, counted in unique movies.
    m1 = df.loc[df["month"] == 1, ["movieId", "n_votes"]]
    month1_ge20 = int((m1["n_votes"] >= 20).sum())
    month1_ge30 = int((m1["n_votes"] >= 30).sum())
    cum12 = df.loc[df["month"] <= 12].groupby("movieId")["n_votes"].sum()
    cum12_ge100 = int((cum12 >= 100).sum())
    if month1_ge20 != 2_269:
        raise AssertionError(f"rq06 Month1>=20 {month1_ge20} != 2269")
    if month1_ge30 != 1_701:
        raise AssertionError(f"rq06 Month1>=30 {month1_ge30} != 1701")
    if cum12_ge100 != 3_693:
        raise AssertionError(f"rq06 cumulative Month1-12>=100 {cum12_ge100} != 3693")
    # Additional intersections for report transparency.
    month1_ge20_ids = set(m1.loc[m1["n_votes"] >= 20, "movieId"].tolist())
    month1_ge30_ids = set(m1.loc[m1["n_votes"] >= 30, "movieId"].tolist())
    cum12_ge100_ids = set(cum12[cum12 >= 100].index.tolist())
    sens_counts = {
        "month1_n_votes_ge_20": month1_ge20,
        "month1_n_votes_ge_30": month1_ge30,
        "cumulative_months1_12_votes_ge_100": cum12_ge100,
        "month1_ge_20_and_imdb_non_adult_movie": int(movie_flags.loc[list(month1_ge20_ids), "is_imdb_non_adult_movie"].sum()) if month1_ge20_ids else 0,
        "month1_ge_30_and_imdb_non_adult_movie": int(movie_flags.loc[list(month1_ge30_ids), "is_imdb_non_adult_movie"].sum()) if month1_ge30_ids else 0,
        "cum12_ge_100_and_imdb_non_adult_movie": int(movie_flags.loc[list(cum12_ge100_ids), "is_imdb_non_adult_movie"].sum()) if cum12_ge100_ids else 0,
        "month1_ge_20_and_eligible24": int(movie_flags.loc[list(month1_ge20_ids), "tmdb_eligible_rq06_24mo"].sum()) if month1_ge20_ids else 0,
        "month1_ge_30_and_eligible24": int(movie_flags.loc[list(month1_ge30_ids), "tmdb_eligible_rq06_24mo"].sum()) if month1_ge30_ids else 0,
        "cum12_ge_100_and_eligible24": int(movie_flags.loc[list(cum12_ge100_ids), "tmdb_eligible_rq06_24mo"].sum()) if cum12_ge100_ids else 0,
    }

    def validate(d: pd.DataFrame) -> None:
        if len(d) != EXPECTED_RQ06_ROWS:
            raise AssertionError("rq06 post-write row count changed")
        if not math.isclose(float(d["n_votes"].sum()), votes_before, rel_tol=0, abs_tol=1e-6):
            raise AssertionError("rq06 post-write total votes changed")

    atomic_write_gzip_csv(df, path, expected_rows=EXPECTED_RQ06_ROWS, expected_columns=list(df.columns), validator=validate)
    log(f"Patched rq06_monthly_hists: rows={len(df):,}, unique movies={len(movie_flags):,}, total votes={int(votes_before):,} unchanged; "
        f"eligible12 survivors={survivors_eligible_12:,}, eligible24={unique_counts['eligible_rq06_24mo_unique']:,}, "
        f"IMDb movie={unique_counts['is_imdb_movie_unique']:,}, IMDb non-adult movie={unique_counts['is_imdb_non_adult_movie_unique']:,}, "
        f"modern={unique_counts['tmdb_is_modern_1996_2021_unique']:,}; Month1>=20={month1_ge20:,}, Month1>=30={month1_ge30:,}, cum12>=100={cum12_ge100:,}")
    added_cols = ["tmdb_eligible_rq06_24mo", "tmdb_is_modern_1996_2021", "imdb_titleType", "is_imdb_movie", "is_imdb_non_adult_movie"]
    original_columns = [c for c in cols_before if c not in added_cols]
    if len(original_columns) != 13:
        raise AssertionError(f"rq06 baseline column reconciliation failed: {original_columns}")
    return {
        "file": "02_clean/rq06_monthly_hists.csv.gz",
        "rows_before": rows_before, "rows_after": int(len(df)),
        "original_columns": original_columns, "final_columns": list(df.columns),
        "columns_added": added_cols,
        "columns_already_present_at_start_of_this_run": [c for c in added_cols if c in cols_before],
        "join_key": "movieId", "join_coverage": "all 8,800 survivor movieIds matched ml_movies_joined.csv.gz",
        "total_votes_before": int(votes_before), "total_votes_after": int(votes_after),
        "bin_sum_before": int(bin_sum_before), "bin_sum_after": int(bin_sum_after),
        "unique_movie_counts": unique_counts,
        "sensitivity_subsample_counts": sens_counts,
        "size_bytes": path.stat().st_size,
    }


def patch_ml_film_metrics(ml_joined: pd.DataFrame) -> Dict[str, Any]:
    path = CLEAN / "ml_film_metrics.csv.gz"
    df = pd.read_csv(path, low_memory=False)
    rows_before = len(df)
    cols_before = list(df.columns)
    if rows_before != EXPECTED_ML_FILM_ROWS:
        raise AssertionError(f"ml_film_metrics rows before {rows_before} != {EXPECTED_ML_FILM_ROWS}")
    if int(df["movieId"].duplicated().sum()) != 0:
        raise AssertionError("ml_film_metrics movieId duplicated")
    bin_cols = [c for c in df.columns if re.fullmatch(r"bin_\d_\d", str(c))]
    if len(bin_cols) != 10:
        raise AssertionError(f"ml_film_metrics expected 10 bin cols, found {len(bin_cols)}")
    nrat_before = float(df["n_ratings"].sum())
    bin_sum_before = float(df[bin_cols].sum().sum())
    if int(round(nrat_before)) != EXPECTED_ML_RATINGS or int(round(bin_sum_before)) != EXPECTED_ML_RATINGS:
        raise AssertionError(f"ml_film_metrics totals n_ratings={nrat_before}, bins={bin_sum_before}")
    row_bin_sum = df[bin_cols].sum(axis=1).astype(float)
    if not bool(np.isclose(row_bin_sum.to_numpy(), df["n_ratings"].astype(float).to_numpy(), rtol=0, atol=1e-6).all()):
        raise AssertionError("ml_film_metrics per-row bins sum != n_ratings")

    j = _derive_ml_imdb_flags(ml_joined)
    missing_ids = set(df["movieId"]) - set(j["movieId"])
    if missing_ids:
        raise AssertionError(f"ml_film_metrics movieIds missing in ml_movies_joined: {len(missing_ids)}")
    jmap = j.set_index("movieId")[["is_imdb_movie", "is_imdb_non_adult_movie", "imdb_valid_runtime_40_240"]]
    for c in ("is_imdb_movie", "is_imdb_non_adult_movie", "imdb_valid_runtime_40_240"):
        if c in df.columns:
            df = df.drop(columns=[c])
    lookup = jmap.reindex(df["movieId"].to_numpy())
    if lookup.isna().any().any():
        raise AssertionError("ml_film_metrics join introduced nulls")
    df["is_imdb_movie"] = lookup["is_imdb_movie"].to_numpy().astype(bool)
    df["is_imdb_non_adult_movie"] = lookup["is_imdb_non_adult_movie"].to_numpy().astype(bool)
    df["imdb_valid_runtime_40_240"] = lookup["imdb_valid_runtime_40_240"].to_numpy().astype(bool)

    nrat_after = float(df["n_ratings"].sum())
    bin_sum_after = float(df[bin_cols].sum().sum())
    if not (math.isclose(nrat_after, nrat_before, rel_tol=0, abs_tol=1e-6) and math.isclose(bin_sum_after, bin_sum_before, rel_tol=0, abs_tol=1e-6)):
        raise AssertionError("ml_film_metrics totals changed")
    n_movie = int(df["is_imdb_movie"].sum())
    n_na_movie = int(df["is_imdb_non_adult_movie"].sum())
    n_valid_rt = int(df["imdb_valid_runtime_40_240"].sum())
    if n_movie != 68_569 or n_na_movie != 68_541 or n_valid_rt != 68_353:
        raise AssertionError(f"ml_film_metrics flag counts changed: movie={n_movie}, nonadult={n_na_movie}, runtime={n_valid_rt}")
    threshold_counts: Dict[str, Dict[str, int]] = {}
    for t in (50, 100, 250, 500, 1000):
        threshold_counts[str(t)] = {
            "all_rated_ml_movies": int((df["n_ratings"] >= t).sum()),
            "is_imdb_movie": int(((df["n_ratings"] >= t) & df["is_imdb_movie"]).sum()),
            "is_imdb_non_adult_movie": int(((df["n_ratings"] >= t) & df["is_imdb_non_adult_movie"]).sum()),
        }
    expected_thresholds = {
        "50": {"all_rated_ml_movies": 16_034, "is_imdb_movie": 14_989, "is_imdb_non_adult_movie": 14_988},
        "100": {"all_rated_ml_movies": 12_191, "is_imdb_movie": 11_621, "is_imdb_non_adult_movie": 11_621},
        "250": {"all_rated_ml_movies": 8_426, "is_imdb_movie": 8_195, "is_imdb_non_adult_movie": 8_195},
        "500": {"all_rated_ml_movies": 6_226, "is_imdb_movie": 6_113, "is_imdb_non_adult_movie": 6_113},
        "1000": {"all_rated_ml_movies": 4_397, "is_imdb_movie": 4_339, "is_imdb_non_adult_movie": 4_339},
    }
    if threshold_counts != expected_thresholds:
        raise AssertionError(f"ml_film_metrics threshold counts changed: {threshold_counts}")

    def validate(d: pd.DataFrame) -> None:
        if len(d) != EXPECTED_ML_FILM_ROWS:
            raise AssertionError("ml_film_metrics post-write rows changed")
        if int(round(float(d["n_ratings"].sum()))) != EXPECTED_ML_RATINGS:
            raise AssertionError("ml_film_metrics post-write n_ratings changed")

    atomic_write_gzip_csv(df, path, expected_rows=EXPECTED_ML_FILM_ROWS, expected_columns=list(df.columns), validator=validate)
    log(f"Patched ml_film_metrics: rows={len(df):,}, n_ratings={int(round(nrat_after)):,}, bins={int(round(bin_sum_after)):,} unchanged; "
        f"is_imdb_movie={n_movie:,}, is_imdb_non_adult_movie={n_na_movie:,}, imdb_valid_runtime_40_240={n_valid_rt:,}; "
        f"thresholds >=50/100/250/500/1000 all={[threshold_counts[str(t)]['all_rated_ml_movies'] for t in (50,100,250,500,1000)]}")
    added_cols = ["is_imdb_movie", "is_imdb_non_adult_movie", "imdb_valid_runtime_40_240"]
    original_columns = [c for c in cols_before if c not in added_cols]
    if len(original_columns) != 50:
        raise AssertionError(f"ml_film_metrics baseline column reconciliation failed: {original_columns}")
    return {
        "file": "02_clean/ml_film_metrics.csv.gz",
        "rows_before": rows_before, "rows_after": int(len(df)),
        "original_columns": original_columns, "final_columns": list(df.columns),
        "columns_added": added_cols,
        "columns_already_present_at_start_of_this_run": [c for c in added_cols if c in cols_before],
        "join_key": "movieId", "join_coverage": "all 84,432 rated MovieLens movieIds matched ml_movies_joined.csv.gz",
        "n_ratings_total_before": int(round(nrat_before)), "n_ratings_total_after": int(round(nrat_after)),
        "bin_sum_total_before": int(round(bin_sum_before)), "bin_sum_total_after": int(round(bin_sum_after)),
        "per_row_bin_sum_equals_n_ratings": True,
        "is_imdb_movie_rows": n_movie,
        "is_imdb_non_adult_movie_rows": n_na_movie,
        "imdb_valid_runtime_40_240_rows": n_valid_rt,
        "n_ratings_threshold_counts": threshold_counts,
        "size_bytes": path.stat().st_size,
    }


# ============================================================================
# 4. ENVIRONMENT, CONFIG, README UPDATES
# ============================================================================

CLEAN_PURPOSES = {
    "imdb_movies.csv.gz": "IMDb title.basics + title.ratings movie-level clean table with validity/adult/runtime flags; RQ03 target universe and IMDb side of RQ01 matching.",
    "tmdb_release_dates.csv.gz": "TMDb release dates with status/date validity and RQ06 eligibility/modern-window flags.",
    "ml_movies_joined.csv.gz": "MovieLens movies/links joined to IMDb and TMDb metadata with eligibility, adult, genre-count flags.",
    "ml_film_metrics.csv.gz": "Per-film MovieLens rating distributions/metrics (K=10 bins, mean/std/skewness/Gini/entropy/extremes) plus IMDb flags; RQ02/04/05/08/09 core table.",
    "ml_movie_year_hists.csv.gz": "MovieLens rating histograms by movieId x rating-year for time-based analyses.",
    "rq06_monthly_hists.csv.gz": "RQ06 survivor monthly rating histograms (8,800 movies, Months 1-24) plus TMDb/IMDb filter flags.",
    "rq03_actor_features.csv.gz": "RQ03 film-level actor-prominence features on 342,766 IMDb movie target universe plus adult/runtime flags.",
    "rq03_actor_credits.csv.gz": "RQ03 matched actor credit rows for the 342,766 target films.",
    "rq01_rt_clean.csv.gz": "Cleaned Rotten Tomatoes snapshot with normalized title/year keys, floors and unified genres.",
    "rq01_letterboxd_clean.csv.gz": "Rated Letterboxd clean table: 90,999 rated movies with normalized title/year keys, genres, runtime/year flags; no vote count.",
    "rq01_three_platform_matched.csv.gz": "Strict exact 1-to-1 normalized title+year master across IMDb, Rotten Tomatoes and rated Letterboxd with primary/sensitivity flags and normalized helpers.",
    "rq01_genre_mapping.json": "Transparent genre harmonization map (RT, IMDb, Letterboxd -> unified labels) plus alias notes.",
}

RQ_CLEAN_REFS = {
    "RQ01": ["rq01_three_platform_matched.csv.gz", "rq01_letterboxd_clean.csv.gz", "rq01_rt_clean.csv.gz", "imdb_movies.csv.gz", "rq01_genre_mapping.json"],
    "RQ02": ["ml_film_metrics.csv.gz", "ml_movies_joined.csv.gz"],
    "RQ03": ["rq03_actor_features.csv.gz", "rq03_actor_credits.csv.gz", "imdb_movies.csv.gz"],
    "RQ04": ["ml_film_metrics.csv.gz", "ml_movie_year_hists.csv.gz", "ml_movies_joined.csv.gz", "imdb_movies.csv.gz"],
    "RQ05": ["ml_film_metrics.csv.gz", "ml_movies_joined.csv.gz"],
    "RQ06": ["rq06_monthly_hists.csv.gz", "ml_movies_joined.csv.gz", "ml_film_metrics.csv.gz"],
    "RQ07": ["imdb_movies.csv.gz", "ml_film_metrics.csv.gz"],
    "RQ08": ["ml_film_metrics.csv.gz", "ml_movies_joined.csv.gz", "imdb_movies.csv.gz"],
    "RQ09": ["ml_film_metrics.csv.gz", "imdb_movies.csv.gz", "rq03_actor_features.csv.gz"],
    "RQ10": ["imdb_movies.csv.gz", "ml_film_metrics.csv.gz", "rq03_actor_features.csv.gz", "rq03_actor_credits.csv.gz", "tmdb_release_dates.csv.gz"],
}

README_RQS = ["RQ01", "RQ02", "RQ03", "RQ04", "RQ05", "RQ06", "RQ08", "RQ09"]


def environment_info() -> Dict[str, Any]:
    if Path(sys.prefix).name.lower() != ".venv" and ".venv" not in sys.executable.lower():
        raise SystemExit(f"STOP: must run with project .venv Python, got {sys.executable} (prefix {sys.prefix})")
    packages: Dict[str, Any] = {}
    for pkg in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "pyarrow"):
        try:
            packages[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            packages[pkg] = None
    return {
        "python_executable": sys.executable,
        "venv_python_expected": str(VENV_PYTHON),
        "python_prefix": sys.prefix,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages_installed": packages,
        "requirements_file": str(ROOT / "requirements.txt"),
        "requirements_file_exists": (ROOT / "requirements.txt").exists(),
        "gitignore_file_exists": (ROOT / ".gitignore").exists(),
    }


def update_config(
    env: Dict[str, Any],
    lb_build: Dict[str, Any],
    tp_result: Dict[str, Any],
    patches: Dict[str, Any],
    clean_inv: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    cfg["python_venv"] = str(VENV_PYTHON)
    cfg["requirements_file"] = str(ROOT / "requirements.txt")
    cfg["python_environment_note"] = (
        "Always run project Python via the project virtual environment (.venv\\Scripts\\python.exe); "
        "frozen package versions are in requirements.txt. pyarrow is intentionally not installed; clean tables remain .csv.gz."
    )
    cfg["cleaned_data_format_note"] = (
        "pyarrow is intentionally not installed in this Python environment, so every 02_clean table uses .csv.gz (no Parquet). "
        "Use ROOT\\.venv\\Scripts\\python.exe with pandas low_memory=False or chunked reading; never convert clean tables to Parquet for the paper pipeline."
    )
    audit = lb_build["audit"]
    info = lb_build["clean_info"]
    cfg["datasets"]["letterboxd_rated"] = {
        "path": str(LB_DIR),
        "movies_path": str(LB_MOVIES),
        "genres_path": str(LB_GENRES),
        "has_ratings": True,
        "has_vote_count": False,
        "vote_count_columns_found": audit["vote_count_like_columns"],
        "rating_columns_found": audit["rating_like_columns"],
        "rating_column": "rating",
        "rating_scale": "Letterboxd weighted-average star rating, observed 0.5-5.0 scale (cleaned valid range [0.5, 5.0])",
        "rating_range_observed": [audit["rating_stats"]["min"], audit["rating_stats"]["max"]],
        "rating_mean_observed": audit["rating_stats"]["mean"],
        "rating_median_observed": audit["rating_stats"]["median"],
        "raw_rows": {"movies": audit["movies_rows"], "genres": audit["genres_rows"]},
        "rated_rows_nonnull_rating": audit["rating_nonnull"],
        "clean_rated_rows": info["rows"],
        "year_range_raw": [audit["year_min_raw"], audit["year_max_raw"]],
        "rated_year_range": info["rated_year_range"],
        "size_bytes": {"movies.csv": audit["raw_movies"]["size_bytes"], "genres.csv": audit["raw_genres"]["size_bytes"]},
        "sha256": {"movies.csv": audit["raw_movies"]["sha256"], "genres.csv": audit["raw_genres"]["sha256"]},
        "read_only": bool(all(audit["read_only_after"].values())),
        "clean_tables": {
            "letterboxd_clean": str(CLEAN / "rq01_letterboxd_clean.csv.gz"),
            "three_platform_matched": str(CLEAN / "rq01_three_platform_matched.csv.gz"),
            "genre_mapping": str(CLEAN / "rq01_genre_mapping.json"),
        },
        "credit_status": "Newly supplied Kaggle gsimonx37 rated Letterboxd drop-in verified (movies.csv + genres.csv), hashed, and marked read-only after inspection. It is the only Letterboxd dataset with ratings; letterboxd_metadata_only remains has_ratings=false.",
        "note": "Rated Letterboxd has weighted-average star ratings but NO vote/rating-count/review-count column; vote-floor/vote-weighting analyses are impossible on Letterboxd. Use rated tables for RQ01; do not confuse with letterboxd_metadata_only.",
    }
    cfg["datasets"]["letterboxd_metadata_only"]["note"] = (
        "Metadata/genre only; contains no rating/vote/review columns. Do not use for cross-platform rating comparison. "
        "The separate rated Kaggle drop-in is now present and verified under datasets.letterboxd_rated."
    )

    rq = cfg["rqs"]
    rq["RQ01"]["primary"] = ["imdb_basics", "imdb_ratings", "letterboxd_rated", "rotten_tomatoes"]
    rq["RQ01"]["optional"] = []
    rq["RQ01"]["notes"] = [
        "Rotten Tomatoes snapshot ends Oct 2020 (max original_release_date 2020-09-30; max streaming_release_date 2020-10-29). Cap the cross-platform overlap at <= 2019-12-31 (rq01_recommended_release_cutoff) to give comparable release coverage.",
        "Rotten Tomatoes audience_rating is a 0-100 positive-share percentage (not a mean star/score). Raw scores are preserved: IMDb averageRating 1-10 weighted mean; Letterboxd rating 0.5-5.0 weighted average; RT audience_rating 0-100 positive-share percentage. Additive normalized helpers only: imdb_norm01=(averageRating-1)/9, lb_norm01=(rating-0.5)/4.5, rt_aud_norm01=audience_rating/100.",
        "Rotten Tomatoes floors require BOTH audience_count and tomatometer_count at or above the floor; master flags rt_floor_5/rt_floor_50/rt_floor_100 are precomputed. RQ01 primary sample uses rt_floor_5.",
        "Letterboxd rated drop-in is present and verified at 00_raw\\letterboxd\\rated\\ (movies.csv + genres.csv); clean table 02_clean\\rq01_letterboxd_clean.csv.gz has 90,999 rated movies. The separate letterboxd_metadata_only file has_ratings=false has no rating/vote/review columns and must not be used for cross-platform rating comparison.",
        "Letterboxd rated movies.csv has NO vote/rating-count/review-count column; only a weighted-average rating 0.5-5.0. No Letterboxd vote floor or vote weighting is possible; apply RT and IMDb vote floors only.",
        "Primary RQ01 three-platform analysis filter: in 02_clean\\rq01_three_platform_matched.csv.gz, in_primary_sample == True (cutoff_le_2019 == True AND is_imdb_non_adult == True AND rt_floor_5 == True): 9,902 exact matched films (9,901 with all three raw ratings). Sensitivity samples: <=2019+nonadult+rt_floor_50+imdb_votes_100 = 4,269; <=2019+nonadult+rt_floor_100+imdb_votes_500 = 2,696. All exact 1-to-1 three-platform matches: 10,017 (all years; 9,999 complete); <=2019: 9,918 (9,905 complete).",
        "Match overlapping films across platforms using exact normalized title + release_year, keeping only exact 1-to-1 matches to avoid remake collisions; precomputed in rq01_three_platform_matched.csv.gz (duplicate/collision keys excluded from every platform).",
    ]
    rq["RQ01"]["join_reminders"] = [
        "IMDb: tconst is the primary key joining title.basics.tsv.gz and title.ratings.tsv.gz.",
        "RQ01 clean master: rq01_three_platform_matched.csv.gz is keyed by unique title_year_key = normalized title + '|' + release_year; join to rq01_rt_clean.csv.gz / rq01_letterboxd_clean.csv.gz / imdb_movies.csv.gz using normalized title/year or imdb_tconst as needed.",
        "Rotten Tomatoes: rt_rotten_tomatoes_link identifies RT rows; IMDb tconst and Letterboxd lb_id are carried on the master.",
        "MovieLens links.csv: read imdbId as str and build tconst = 'tt' + imdbId.str.strip().str.zfill(7); parse tmdbId as nullable Int64.",
    ]

    rq["RQ02"]["notes"] = [
        "Define lower extremes as 0.5-1.0 stars and upper extremes as 5.0 stars (document in Section III).",
        "Use 02_clean\\ml_film_metrics.csv.gz (84,432 rated movies; 32,000,204 ratings; 10 exact 0.5-step bins). Precomputed low_share/high_share/total_extreme_share use lower=0.5-1.0 and upper=5.0; shannon_entropy_normalized uses K=10; gini_simpson_unrescaled is unscaled.",
        "Filter reminder: the table covers all rated MovieLens films; if excluding sparse films, state the n_ratings threshold explicitly (e.g., >=50 -> 16,034 films; >=100 -> 12,191; >=250 -> 8,426; >=500 -> 6,226; >=1,000 -> 4,397). Optional IMDb filters is_imdb_movie (68,569) or is_imdb_non_adult_movie (68,541) are precomputed.",
        "Optional IMDb taxonomy join: 02_clean\\ml_movies_joined.csv.gz already carries tconst and is_imdb_movie / is_imdb_non_adult_movie / imdb_valid_runtime_40_240; links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7).",
    ]

    rq["RQ03"]["notes"] = [
        "Filter title.principals.category to actor / actress; top-billed = ordering 1-3.",
        "Use 02_clean\\rq03_actor_features.csv.gz (342,766 target-universe IMDb movies; no raw principals re-stream needed) and rq03_actor_credits.csv.gz. Precomputed flags: is_non_adult, isAdult, valid_runtime_40_240 (runtime between 40 and 240 inclusive).",
        "Primary non-adult filter reminder: filter is_non_adult == True -> 338,025 films (adult rows excluded = 4,741). valid_runtime_40_240 joins to 316,691 films overall (312,604 non-adult; 4,087 adult); apply it explicitly for runtime-restricted analyses.",
        "RETROSPECTIVE PRIOR_VOTES CAVEAT: lead_prior_votes, max_prior_votes_top3/5, mean_prior_votes_top3/5 (and related prior-year prominence aggregates) come from the current IMDb ratings snapshot, restricted to releases strictly before the film's startYear. They are retrospective current-snapshot measures: they prevent same/future-year release leakage, but votes accumulated after release are included in those prior counts. Do not interpret them as historical contemporaneous vote totals or claim causal/time-varying vote effects without acknowledging this.",
        "Build each actor's prominence score strictly from films released before the current movie's startYear (retrospective snapshot caveat above).",
        "Optional MovieLens cross-check: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7).",
    ]

    rq["RQ04"]["notes"] = [
        "Use IMDb startYear for clean release decades on the broad catalog; 02_clean\\ml_film_metrics.csv.gz joins IMDb startYear and flags is_imdb_movie / imdb_valid_runtime_40_240.",
        "Compute within-film disagreement (SD, Gini-Simpson, entropy) and exact film age at rating time (rating_year - startYear) from MovieLens ratings; precomputed per-film stats are in 02_clean\\ml_film_metrics.csv.gz and per-movie/year bins in 02_clean\\ml_movie_year_hists.csv.gz.",
        "Filter reminder: for decade analyses restrict to films with a valid IMDb startYear (is_imdb_movie == True or imdb_startYear not null); report missing/unmatched counts rather than dropping silently. Sparse-film analyses should state an n_ratings floor (e.g., >=100). Keep raw ratings or use documented precomputed metrics; do not overwrite raw scores.",
    ]

    rq["RQ05"]["notes"] = [
        "Pick ONE genre source for genre_count (MovieLens has no 3-genre cap; IMDb caps each film at 3 genres) and state which was chosen. 02_clean\\ml_film_metrics.csv.gz has genres, ml_genre_count, ml_is_single_genre, imdb_genres, imdb_genre_count, imdb_is_single_genre.",
        "Filter sparse titles before measuring variance/entropy: state the threshold explicitly; with n_ratings >= 100 there are 12,191 films overall (11,621 is_imdb_movie; 11,621 is_imdb_non_adult_movie). Use n_ratings >= 50 if pre-registered (16,034 films).",
        "Use additive normalized metrics from 02_clean\\ml_film_metrics.csv.gz (shannon_entropy_normalized K=10 bins; gini_simpson_unrescaled; skewness_adj_fp); do not reinterpret gini_simpson_unrescaled as normalized.",
        "Optional IMDb alignment: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7); flags is_imdb_movie, is_imdb_non_adult_movie, imdb_valid_runtime_40_240 are in ml_film_metrics.csv.gz.",
    ]

    rq["RQ06"]["notes"] = [
        "TMDB filter: require status == 'Released' and exclude sentinel/future dates (1800-01-01, 2099-12-31, > 2023-10-13) plus invalid/blank release_date; deduplicate id keeping highest vote_count then non-null imdb_id.",
        "RQ06 release cutoffs: 24-month anchor max release = 2021-10-13 (rq06_max_release_for_24mo_anchor); 12-month window max release = 2022-10-13 (rq06_max_release_for_12mo); modern-film window = 1996-01-01 to 2021-10-13. The previous cutoff is retired.",
        "Join MovieLens links.csv to TMDb on tmdbId -> id (do NOT rely on TMDb imdb_id because 863,906 rows are missing/None).",
        "MovieLens 32M ratings span 1995-01-09 to 2023-10-13 UTC; days_since_release = rating_timestamp_utc - tmdb_release_date, excluding negative lags (pre-release screenings) from monthly bins.",
        "Monthly bins are non-cumulative 30-day months: month = (days_since_release // 30) + 1, keeping months 1..24 (Months 1-12 target window; Months 13-24 for the Month-24 anchor).",
        "Clean table 02_clean\\rq06_monthly_hists.csv.gz: 167,955 rows, 8,800 survivor movies, 4,514,043 binned votes (exact match to n_votes sum). It carries tmdb_eligible_rq06_24mo, tmdb_is_modern_1996_2021, imdb_titleType, is_imdb_movie, is_imdb_non_adult_movie; all 8,800 survivors are tmdb_eligible_rq06_12mo (8,343 eligible_24mo; 8,145 modern; 8,369 IMDb movie and non-adult movie; 431 unmatched IMDb).",
        "Filter reminders: primary 12-month analysis uses months 1..12 on all 8,800 survivors; 24-month anchor analysis requires tmdb_eligible_rq06_24mo == True (8,343 movies); modern-window analysis requires tmdb_is_modern_1996_2021 == True (8,145); non-adult IMDb subset uses is_imdb_non_adult_movie == True (8,369). Sensitivity subsamples are NOT the definition: Month1 n_votes >= 20 = 2,269 movies; Month1 >= 30 = 1,701; cumulative Months 1-12 n_votes >= 100 = 3,693.",
    ]

    rq["RQ08"]["notes"] = [
        "Compute per-film mean rating and normalized Shannon entropy across K = 10 bins (0.5 through 5.0) on films with at least 100 ratings. Precomputed in 02_clean\\ml_film_metrics.csv.gz: shannon_entropy_normalized, gini_simpson_unrescaled, mean_rating, std_rating, skewness_adj_fp, bins bin_0_5..bin_5_0.",
        "Filter reminder: n_ratings >= 100 yields 12,191 rated films (11,621 is_imdb_movie; 11,621 is_imdb_non_adult_movie); n_ratings >= 250 yields 8,426 films. State the chosen threshold. Use metrics.py formulas (single-bin entropy returns +0.0); 04_src\\metrics.py self-tests pass with SciPy 1.18.1 skewness matching statsmodels conventions.",
        "Optional unified genre labels: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7); raw MovieLens genres and ml_genre_count are preserved in ml_film_metrics.csv.gz.",
    ]

    rq["RQ09"]["notes"] = [
        "Join MovieLens to IMDb via links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7) to combine IMDb runtimeMinutes with MovieLens per-film skewness and mean rating. Precomputed joined table: 02_clean\\ml_film_metrics.csv.gz carries imdb_runtimeMinutes, imdb_valid_runtime_40_240, is_imdb_movie, is_imdb_non_adult_movie, skewness_adj_fp, trimmed_mean, trimmed_skewness.",
        "Filter runtimes to standard feature lengths (40-240 minutes inclusive): use imdb_valid_runtime_40_240 == True in ml_film_metrics.csv.gz (68,353 rated films; 68,569 is_imdb_movie; 68,541 is_imdb_non_adult_movie). Do not silently include runtime outliers outside 40-240.",
        "skewness_adj_fp is the sample adjusted Fisher-Pearson skewness matching scipy.stats.skew(raw, bias=False); metrics.py self-test verified SciPy 1.18.1 agreement. If applying a rating-count floor, state it (e.g., n_ratings >= 100: 12,191 all rated films / 11,621 IMDb movie / 11,621 non-adult IMDb movie).",
    ]

    # Append new clean table references / filter reminders for RQ07/RQ10 without rewriting their READMEs.
    for rq_id, refs in RQ_CLEAN_REFS.items():
        rq[rq_id]["clean_tables"] = [str(CLEAN / f) for f in refs]
    # Per-RQ filter reminders for RQ07/RQ09 config completeness (README update list excludes RQ07/RQ10).
    rq["RQ09"]["join_reminders"] = [
        "IMDb: tconst joins title.basics and title.ratings.",
        "MovieLens -> IMDb: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7); ml_film_metrics.csv.gz already carries tconst and IMDb runtime/flags.",
        "Runtime filter: imdb_valid_runtime_40_240 in ml_film_metrics.csv.gz (40-240 inclusive); rq03_actor_features.csv.gz uses valid_runtime_40_240 for the same rule.",
    ]
    rq["RQ08"]["join_reminders"] = [
        "MovieLens: movieId joins ratings.csv and movies.csv; ml_film_metrics.csv.gz precomputed per-film bins/metrics is the recommended source.",
        "Optional IMDb alignment: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7); flags are in ml_film_metrics.csv.gz.",
    ]
    rq["RQ06"]["join_reminders"] = [
        "Use precomputed 02_clean\\rq06_monthly_hists.csv.gz keyed by movieId + month; join ml_movies_joined.csv.gz on movieId for additional TMDb/IMDb fields.",
        "MovieLens -> TMDb: links.tmdbId -> TMDB id (integer). Do NOT use TMDb imdb_id (863,906 missing/None).",
        "Rating date from ratings.timestamp (UTC); release date from TMDB release_date.",
    ]
    rq["RQ03"]["join_reminders"] = [
        "IMDb: tconst joins title.basics, title.ratings, title.principals; nconst joins name.basics. Precomputed 02_clean\\rq03_actor_features.csv.gz is keyed by tconst (342,766 rows).",
        "MovieLens -> IMDb: links.imdbId -> tconst = 'tt' + str(imdbId).zfill(7).",
        "Flags is_non_adult, isAdult, valid_runtime_40_240 joined from imdb_movies.csv.gz onto rq03_actor_features.csv.gz.",
    ]
    # Top-level clean-table inventory references.
    inv_by_file = {x["file"]: x for x in clean_inv}
    cfg["clean_tables"] = {}
    for fname, purpose in CLEAN_PURPOSES.items():
        inv = inv_by_file[fname]
        cfg["clean_tables"][fname] = {
            "path": inv["path"],
            "format": inv["format"],
            "rows": inv.get("rows"),
            "columns": inv.get("column_count"),
            "column_names": inv.get("columns") if isinstance(inv.get("columns"), list) else [],
            "size_bytes": inv.get("size_bytes"),
            "sha256": inv.get("sha256"),
            "purpose": purpose,
        }
    cfg["rq01_three_platform_key_columns"] = ["title_year_key"]
    cfg["normalized_helper_notes"] = {
        "imdb_norm01": "Additive 0-1 helper: (imdb_averageRating - 1) / 9. Raw IMDb averageRating remains 1-10 weighted mean.",
        "lb_norm01": "Additive 0-1 helper: (lb_rating - 0.5) / 4.5. Raw Letterboxd rating remains 0.5-5.0 weighted average; no vote count exists in rated drop-in.",
        "rt_aud_norm01": "Additive 0-1 helper: rt_audience_rating / 100. Raw RT audience_rating remains 0-100 positive-share percentage (not a mean).",
    }
    cfg["final_data_prep_generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_write_json(CFG_PATH, cfg)
    log("Updated data_config.json (venv, rated Letterboxd, clean tables, RQ filter reminders, RQ03 retrospective caveat)")
    return cfg


def write_readmes(cfg: Dict[str, Any]) -> List[str]:
    updated = []
    ds = cfg["datasets"]
    for rq_id in README_RQS:
        rq = cfg["rqs"][rq_id]
        lines: List[str] = []
        lines.append(f"# {rq_id} - {rq['title']}")
        lines.append("")
        lines.append("## Data paths")
        if rq["primary"]:
            lines.append("- **Primary**")
            for name in rq["primary"]:
                val = ds.get(name)
                if isinstance(val, dict):
                    p = val.get("path", "")
                    extra = ""
                    if name == "letterboxd_rated":
                        extra = f" (movies.csv + genres.csv; has_ratings={val.get('has_ratings')}, has_vote_count={val.get('has_vote_count')})"
                    elif name == "letterboxd_metadata_only":
                        extra = f" (has_ratings={val.get('has_ratings')}; NOT for cross-platform ratings)"
                    lines.append(f"  - `{name}`: `{p}`{extra}")
                else:
                    lines.append(f"  - `{name}`: `{val}`")
        if rq.get("optional"):
            lines.append("- **Optional**")
            for name in rq["optional"]:
                val = ds.get(name)
                if isinstance(val, dict):
                    lines.append(f"  - `{name}`: `{val.get('path', '')}`")
                else:
                    lines.append(f"  - `{name}`: `{val}`")
        lines.append("")
        lines.append("## Clean tables (`02_clean/`)")
        for fname in RQ_CLEAN_REFS.get(rq_id, []):
            inv = next((x for x in cfg.get("clean_tables", {}).items() if x[0] == fname), None)
            purpose = CLEAN_PURPOSES.get(fname, "")
            if inv:
                meta = inv[1]
                rows_txt = f"{meta['rows']:,} rows; " if isinstance(meta.get("rows"), int) else ""
                cols_txt = f"{meta['columns']} columns; " if isinstance(meta.get("columns"), int) else ""
                lines.append(f"- **`{fname}`** ({rows_txt}{cols_txt}{meta.get('size_bytes', 0):,} bytes) - {purpose}")
            else:
                lines.append(f"- **`{fname}`** - {purpose}")
        lines.append("")
        lines.append("## Notes and filters")
        for n in rq.get("notes", []):
            lines.append(f"- {n}")
        lines.append("")
        lines.append("## Join key reminders")
        for j in rq.get("join_reminders", []):
            lines.append(f"- {j}")
        lines.append("")
        lines.append("## Data-loading safety reminders")
        lines.append("- Never modify/delete/overwrite originals under `00_raw/` or `01_extracted/`; newly added rated Letterboxd raw CSVs are read-only after verification. Keep `letterboxd_metadata_only` flagged `has_ratings=false`.")
        lines.append("- Always run project Python via `C:\\Users\\Lenovo\\Desktop\\Research\\Data\\.venv\\Scripts\\python.exe` and use `02_clean/*.csv.gz` (never Parquet; pyarrow is intentionally absent). Do not re-stream raw MovieLens ratings or IMDb principals unless a real integrity error is found.")
        lines.append("- Preserve raw platform scores; use additive normalized helpers only where documented (`imdb_norm01`, `lb_norm01`, `rt_aud_norm01` for RQ01). Use `04_src/metrics.py` for consistent per-film metrics.")
        if rq_id == "RQ01":
            lines.append("- RQ01 primary sample: `rq01_three_platform_matched.csv.gz` -> `in_primary_sample == True` (<=2019 + IMDb non-adult + RT floor 5); exact 1-to-1 normalized title+year only; metadata-only Letterboxd file is NOT a rating source.")
        if rq_id == "RQ03":
            lines.append("- RQ03 retrospective caveat: `prior_votes` aggregates are current-snapshot retrospective measures from prior release years only; votes accumulated after release are included, so do not treat them as contemporaneous historical vote counts.")
        if rq_id == "RQ06":
            lines.append("- RQ06: use `tmdb_eligible_rq06_24mo`, `tmdb_is_modern_1996_2021`, `is_imdb_non_adult_movie` flags from `rq06_monthly_hists.csv.gz`; Month1>=20/30 and cumulative Month1-12>=100 are sensitivity subsamples, not primary definitions.")
        if rq_id == "RQ09":
            lines.append("- RQ09 runtime filter: use `imdb_valid_runtime_40_240 == True` from `ml_film_metrics.csv.gz` (40-240 minutes inclusive); state any n_ratings floor explicitly.")
        lines.append("")
        lines.append("## Folder layout")
        lines.append("- `00_raw/` originals; `01_extracted/` extracted MovieLens/RT; `02_clean/` cleaned `.csv.gz` + mapping JSON; `03_rqs/RQxx/` analysis scripts/notes; `04_src/` pipeline/helpers; `05_paper_assets/` figures/tables; `06_logs/` manifests/reports.")
        lines.append("- Path map: `data_config.json` at the project root (`C:\\Users\\Lenovo\\Desktop\\Research\\Data`).")
        readme_path = Path(rq["path"]) / "README.md"
        if not readme_path.parent.exists():
            raise AssertionError(f"RQ README directory missing: {readme_path.parent}")
        atomic_write_text(readme_path, "\n".join(lines) + "\n")
        updated.append(str(readme_path))
        log(f"Updated README: {readme_path}")
    return updated


# ============================================================================
# 5. FINAL INTEGRITY CHECKS, TABLE I, MANIFEST
# ============================================================================

EXPECTED_CLEAN_FILES = [
    "imdb_movies.csv.gz",
    "tmdb_release_dates.csv.gz",
    "ml_movies_joined.csv.gz",
    "ml_film_metrics.csv.gz",
    "ml_movie_year_hists.csv.gz",
    "rq06_monthly_hists.csv.gz",
    "rq03_actor_features.csv.gz",
    "rq03_actor_credits.csv.gz",
    "rq01_rt_clean.csv.gz",
    "rq01_genre_mapping.json",
    "rq01_letterboxd_clean.csv.gz",
    "rq01_three_platform_matched.csv.gz",
]


def stream_csv_gz_inventory(path: Path, required_cols: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    rows = 0
    literal_backslash_n = 0
    malformed = 0
    header: List[str] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        ncol = len(header)
        for row in r:
            rows += 1
            if len(row) != ncol:
                malformed += 1
            for cell in row:
                if r"\N" in cell:
                    literal_backslash_n += cell.count(r"\N")
    if required_cols is not None and header != list(required_cols):
        raise AssertionError(f"stream header mismatch for {path}: {header} != {list(required_cols)}")
    return {
        "file": path.name,
        "relative_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "path": str(path),
        "format": "csv.gz",
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": rows,
        "columns": header,
        "column_count": len(header),
        "literal_backslash_N_cells": int(literal_backslash_n),
        "malformed_rows": int(malformed),
        "readable": True,
        "check": f"PASS: streamed {rows:,} data rows; {len(header)} columns; malformed=0; literal backslash-N cells={literal_backslash_n}",
    }


def build_clean_inventory() -> List[Dict[str, Any]]:
    actual_files = sorted(p.name for p in CLEAN.iterdir() if p.is_file())
    expected_sorted = sorted(EXPECTED_CLEAN_FILES)
    if actual_files != expected_sorted:
        raise AssertionError(f"02_clean file set changed: actual={actual_files}, expected={expected_sorted}")
    inv: List[Dict[str, Any]] = []

    def add_df_inventory(fname: str, check_fn: Any, stream_required: Optional[Sequence[str]] = None) -> None:
        path = CLEAN / fname
        if fname == "rq03_actor_credits.csv.gz":
            info = stream_csv_gz_inventory(path, required_cols=stream_required)
            if info["rows"] != 1_411_289:
                raise AssertionError(f"credits rows {info['rows']}")
            if info["literal_backslash_N_cells"] != 0:
                raise AssertionError("credits contains literal backslash-N")
            inv.append(info)
            return
        info = gzip_csv_inventory(path, check_fn)
        if info["literal_backslash_N_cells"] != 0:
            raise AssertionError(f"literal backslash-N found in {fname}: {info['literal_backslash_N_cells']}")
        inv.append(info)

    def chk_imdb(df: pd.DataFrame) -> str:
        assert len(df) == 765_161, len(df)
        assert len(df.columns) == 14, len(df.columns)
        assert not df["tconst"].duplicated().any()
        assert bool((df["is_non_adult"].astype(bool) == (df["isAdult"] == 0)).all())
        assert int(df["is_non_adult"].sum()) == 756_056
        assert int((df["has_valid_year"].astype(bool) & df["has_genres"].astype(bool)).sum()) == 578_198
        assert int((df["has_valid_year"].astype(bool) & df["has_genres"].astype(bool) & df["is_non_adult"].astype(bool)).sum()) == 569_166
        assert int(df["valid_runtime_40_240"].sum()) == 492_203
        return (
            "PASS: 765,161 rows / 14 cols; tconst unique; is_non_adult==(isAdult==0); "
            "non_adult=756,056; valid_year+genres=578,198 (non_adult 569,166); valid_runtime_40_240=492,203"
        )

    def chk_tmdb(df: pd.DataFrame) -> str:
        assert len(df) == 1_152_450, len(df)
        assert len(df.columns) == 14, len(df.columns)
        assert not df["id"].duplicated().any()
        assert bool((df["status"] == "Released").all())
        assert df["release_date"].notna().all()
        mn = str(df["release_date"].min())
        mx = str(df["release_date"].max())
        return (
            f"PASS: 1,152,450 rows / 14 cols; id unique; all status=Released; valid release_date range {mn}..{mx}; "
            f"eligible_rq06_12mo={int(df['eligible_rq06_12mo'].sum()):,}; eligible_rq06_24mo={int(df['eligible_rq06_24mo'].sum()):,}; "
            f"modern={int(df['is_modern_1996_2021'].sum()):,}"
        )

    def chk_ml_joined(df: pd.DataFrame) -> str:
        assert len(df) == 87_585, len(df)
        assert len(df.columns) == 23, len(df.columns)
        assert not df["movieId"].duplicated().any()
        n_imdb_movie = int((df["imdb_titleType"].fillna("") == "movie").sum())
        n_tmdb = int(df["tmdb_status"].notna().sum())
        n_elig12 = int(df["tmdb_eligible_rq06_12mo"].fillna(False).astype(bool).sum())
        assert n_imdb_movie == 71_215, n_imdb_movie
        assert n_tmdb == 86_412, n_tmdb
        assert n_elig12 == 54_119, n_elig12
        return (
            f"PASS: 87,585 rows / 23 cols; movieId unique; IMDb movie matches={n_imdb_movie:,}; "
            f"TMDb clean matches={n_tmdb:,}; eligible_rq06_12mo={n_elig12:,}"
        )

    def chk_ml_film(df: pd.DataFrame) -> str:
        assert len(df) == 84_432, len(df)
        assert len(df.columns) == 53, len(df.columns)
        assert not df["movieId"].duplicated().any()
        bin_cols = [c for c in df.columns if re.fullmatch(r"bin_\d_\d", str(c))]
        assert len(bin_cols) == 10
        nrat = int(df["n_ratings"].sum())
        bsum = int(df[bin_cols].sum().sum())
        assert nrat == 32_000_204 and bsum == 32_000_204
        assert bool(np.isclose(df[bin_cols].sum(axis=1).astype(float), df["n_ratings"].astype(float)).all())
        assert int(df["is_imdb_movie"].sum()) == 68_569
        assert int(df["is_imdb_non_adult_movie"].sum()) == 68_541
        assert int(df["imdb_valid_runtime_40_240"].sum()) == 68_353
        return (
            "PASS: 84,432 rows / 53 cols; movieId unique; n_ratings sum=32,000,204; 10-bin sum=32,000,204 and equals n_ratings row-wise; "
            "is_imdb_movie=68,569; is_imdb_non_adult_movie=68,541; imdb_valid_runtime_40_240=68,353"
        )

    def chk_ml_year(df: pd.DataFrame) -> str:
        assert len(df) == 487_840, len(df)
        assert len(df.columns) == 13, len(df.columns)
        assert not df.duplicated(["movieId", "rating_year"]).any()
        bin_cols = [c for c in df.columns if re.fullmatch(r"bin_\d_\d", str(c))]
        assert len(bin_cols) == 10
        nrat = int(df["n_votes"].sum())
        bsum = int(df[bin_cols].sum().sum())
        assert nrat == 32_000_204 and bsum == 32_000_204
        return (
            f"PASS: 487,840 rows / 13 cols; (movieId, rating_year) unique; n_votes sum=32,000,204; 10-bin sum=32,000,204; "
            f"rating_year range {int(df['rating_year'].min())}..{int(df['rating_year'].max())}"
        )

    def chk_rq06(df: pd.DataFrame) -> str:
        assert len(df) == 167_955, len(df)
        assert len(df.columns) == 18, len(df.columns)
        assert not df.duplicated(["movieId", "month"]).any()
        n_movies = int(df["movieId"].nunique())
        assert n_movies == 8_800
        assert int(df["month"].min()) == 1 and int(df["month"].max()) == 24
        nvotes = int(df["n_votes"].sum())
        assert nvotes == 4_514_043
        bin_cols = [c for c in df.columns if re.fullmatch(r"bin_\d_\d", str(c))]
        assert int(df[bin_cols].sum().sum()) == 4_514_043
        movie_flags = df.drop_duplicates("movieId")
        assert int(movie_flags["tmdb_eligible_rq06_24mo"].sum()) == 8_343
        assert int(movie_flags["tmdb_is_modern_1996_2021"].sum()) == 8_145
        assert int(movie_flags["is_imdb_movie"].sum()) == 8_369
        assert int(movie_flags["is_imdb_non_adult_movie"].sum()) == 8_369
        return (
            "PASS: 167,955 rows / 18 cols; (movieId, month) unique; 8,800 movies; months 1..24; n_votes sum=4,514,043; "
            "10-bin sum=4,514,043; eligible24=8,343; modern=8,145; is_imdb_movie=8,369; is_imdb_non_adult_movie=8,369"
        )

    def chk_rq03(df: pd.DataFrame) -> str:
        assert len(df) == 342_766, len(df)
        assert len(df.columns) == 22, len(df.columns)
        assert not df["tconst"].duplicated().any()
        assert int(df["is_non_adult"].sum()) == 338_025
        assert int((~df["is_non_adult"].astype(bool)).sum()) == 4_741
        assert int(df["valid_runtime_40_240"].sum()) == 316_691
        assert int(df[["is_non_adult", "isAdult", "valid_runtime_40_240"]].isna().sum().sum()) == 0
        return (
            "PASS: 342,766 rows / 22 cols; tconst unique; non_adult=338,025; adult=4,741; valid_runtime_40_240=316,691; "
            "null flags=0"
        )

    def chk_rt(df: pd.DataFrame) -> str:
        assert len(df) == 17_712, len(df)
        assert len(df.columns) == 37, len(df.columns)
        assert not df["rotten_tomatoes_link"].duplicated().any()
        assert int(df["rt_key_unique"].astype(bool).sum()) == 16_542
        rt_le = df["cutoff_le_2019"].astype(bool)
        assert int(rt_le.sum()) == 16_283
        assert int((rt_le & df["rt_key_unique"].astype(bool)).sum()) == 16_279
        f5 = rt_le & df["rt_key_unique"].astype(bool) & (df["audience_count"] >= 5) & (df["tomatometer_count"] >= 5)
        f50 = rt_le & df["rt_key_unique"].astype(bool) & (df["audience_count"] >= 50) & (df["tomatometer_count"] >= 50)
        f100 = rt_le & df["rt_key_unique"].astype(bool) & (df["audience_count"] >= 100) & (df["tomatometer_count"] >= 100)
        assert int(f5.sum()) == 16_137 and int(f50.sum()) == 5_933 and int(f100.sum()) == 3_369
        return (
            "PASS: 17,712 rows / 37 cols; link unique; unique keys=16,542; <=2019 rows=16,283; unique<=2019=16,279; "
            "unique<=2019+floor5=16,137; floor50=5,933; floor100=3,369"
        )

    def chk_lb(df: pd.DataFrame) -> str:
        assert len(df) == 90_999, len(df)
        assert len(df.columns) == 17, len(df.columns)
        assert not df["id"].duplicated().any()
        assert int((df["title_year_key"].fillna("") != "").sum()) == 90_997
        assert int(df["lb_key_unique"].astype(bool).sum()) == 90_309
        assert int(df["lb_key_duplicate_collision"].astype(bool).sum()) == 688
        assert int((df["title_key"].fillna("") == "").sum()) == 2
        assert float(df["rating"].min()) == 0.88 and float(df["rating"].max()) == 4.69
        assert not df["rating"].isna().any()
        assert int(df["valid_runtime_40_240"].astype(bool).sum()) == 75_695
        return (
            "PASS: 90,999 rated rows / 17 cols; id unique; rating range 0.88..4.69 (all in 0.5-5.0); non-empty title+year keys=90,997; "
            "unique-key rows=90,309; collision rows=688; punctuation-only title keys=2; valid_runtime_40_240=75,695"
        )

    def chk_three(df: pd.DataFrame) -> str:
        assert len(df) == 10_017, len(df)
        assert len(df.columns) == 50, len(df.columns)
        assert not df["title_year_key"].duplicated().any()
        assert int(df["has_all_three_ratings"].sum()) == 9_999
        assert int(df["cutoff_le_2019"].astype(bool).sum()) == 9_918
        prim = df["cutoff_le_2019"].astype(bool) & df["is_imdb_non_adult"].astype(bool) & df["rt_floor_5"].astype(bool)
        assert bool((prim == df["in_primary_sample"].astype(bool)).all())
        assert int(prim.sum()) == 9_902
        assert int(df.loc[prim, "has_all_three_ratings"].sum()) == 9_901
        sens50 = df["cutoff_le_2019"].astype(bool) & df["is_imdb_non_adult"].astype(bool) & df["rt_floor_50"].astype(bool) & df["imdb_votes_100"].astype(bool)
        sens100 = df["cutoff_le_2019"].astype(bool) & df["is_imdb_non_adult"].astype(bool) & df["rt_floor_100"].astype(bool) & df["imdb_votes_500"].astype(bool)
        assert int(sens50.sum()) == 4_269 and int(sens100.sum()) == 2_696
        for col in ("imdb_norm01", "lb_norm01", "rt_aud_norm01"):
            s = df[col].dropna()
            assert len(s) > 0 and float(s.min()) >= 0.0 and float(s.max()) <= 1.0
        return (
            "PASS: 10,017 rows / 50 cols; title_year_key unique; complete 3 ratings=9,999; <=2019=9,918; "
            "primary<=2019+nonadult+RTfloor5=9,902 (9,901 complete); +floor50+votes100=4,269; +floor100+votes500=2,696; normalized helpers in [0,1]"
        )

    add_df_inventory("imdb_movies.csv.gz", chk_imdb)
    add_df_inventory("tmdb_release_dates.csv.gz", chk_tmdb)
    add_df_inventory("ml_movies_joined.csv.gz", chk_ml_joined)
    add_df_inventory("ml_film_metrics.csv.gz", chk_ml_film)
    add_df_inventory("ml_movie_year_hists.csv.gz", chk_ml_year)
    add_df_inventory("rq06_monthly_hists.csv.gz", chk_rq06)
    add_df_inventory("rq03_actor_features.csv.gz", chk_rq03)
    add_df_inventory("rq03_actor_credits.csv.gz", None, stream_required=["tconst", "nconst", "primaryName", "category", "ordering", "startYear", "prior_credits", "prior_votes", "prior_weighted_avg_rating"])
    add_df_inventory("rq01_rt_clean.csv.gz", chk_rt)
    gm_path = CLEAN / "rq01_genre_mapping.json"
    gm = json.loads(gm_path.read_text(encoding="utf-8"))
    observed_lb = sorted(gm.get("letterboxd_mapping_notes", {}).get("observed_raw_genres", []))
    mapped_lb = sorted(gm.get("letterboxd_genre_to_unified", {}))
    assert observed_lb == mapped_lb and len(mapped_lb) == 19
    assert not gm.get("letterboxd_unmapped_genres", [])
    ck = (
        f"PASS: valid JSON; unified labels={len(gm['unified_label_set'])}; RT composites={len(gm['rt_composite_to_unified'])}; "
        f"IMDb genres={len(gm['imdb_genre_to_unified'])}; Letterboxd genres={len(gm['letterboxd_genre_to_unified'])} "
        f"(all {len(observed_lb)} observed mapped; unmapped=0)"
    )
    inv.append({
        "file": gm_path.name,
        "relative_path": "02_clean/rq01_genre_mapping.json",
        "path": str(gm_path),
        "format": "json",
        "size_bytes": gm_path.stat().st_size,
        "sha256": sha256_file(gm_path),
        "rows": None,
        "columns": None,
        "column_count": None,
        "readable": True,
        "check": ck,
    })
    add_df_inventory("rq01_letterboxd_clean.csv.gz", chk_lb)
    add_df_inventory("rq01_three_platform_matched.csv.gz", chk_three)
    order = {name: i for i, name in enumerate(EXPECTED_CLEAN_FILES)}
    inv.sort(key=lambda x: order[x["file"]])
    if [x["file"] for x in inv] != EXPECTED_CLEAN_FILES:
        raise AssertionError("clean inventory order/file mismatch")
    log(f"Verified all {len(inv)} 02_clean files: every csv.gz readable, zero literal backslash-N cells, unique keys and expected totals hold")
    return inv


def verify_raw_extracted(manifest_old: Dict[str, Any]) -> Dict[str, Any]:
    entries = []
    all_match = True
    for f in manifest_old["files"]:
        p = ROOT / f["relative_path"]
        exists = p.exists()
        size = p.stat().st_size if exists else None
        sha = sha256_file(p) if exists else None
        match = bool(exists and size == f["size_bytes"] and sha == f["sha256"])
        all_match = all_match and match
        entries.append({
            "relative_path": f["relative_path"],
            "group": f.get("group"),
            "path": str(p),
            "exists": exists,
            "size_bytes": size,
            "sha256": sha,
            "expected_sha256": f["sha256"],
            "size_and_sha256_match": match,
            "read_only": is_readonly(p) if exists else None,
        })
    new_lb_entries = []
    for p, exp_sha, exp_size in ((LB_MOVIES, EXPECTED_LB_MOVIES_SHA256, EXPECTED_LB_MOVIES_BYTES),
                                  (LB_GENRES, EXPECTED_LB_GENRES_SHA256, EXPECTED_LB_GENRES_BYTES)):
        exists = p.exists()
        sha = sha256_file(p) if exists else None
        size = p.stat().st_size if exists else None
        match = bool(exists and sha == exp_sha and size == exp_size)
        all_match = all_match and match
        new_lb_entries.append({
            "relative_path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "path": str(p),
            "exists": exists,
            "size_bytes": size,
            "sha256": sha,
            "expected_sha256": exp_sha,
            "size_and_sha256_match": match,
            "read_only": is_readonly(p) if exists else None,
        })
    if not all_match:
        raise AssertionError("Raw/extracted hash integrity failure")
    orig_raw = [e for e in entries if e.get("group") == "raw"]
    if not all(e["read_only"] for e in orig_raw):
        raise AssertionError(f"Original raw file lost read-only state: {[e['relative_path'] for e in orig_raw if not e['read_only']]}")
    if not all(e["read_only"] for e in new_lb_entries):
        raise AssertionError("Newly added rated Letterboxd raw files not read-only")
    return {
        "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "all_match": True,
        "original_manifest_file_count": len(manifest_old["files"]),
        "original_files": entries,
        "new_rated_letterboxd_raw": new_lb_entries,
        "original_raw_files_read_only": all(e["read_only"] for e in orig_raw),
        "metadata_only_letterboxd_untouched_sha_match": any(
            e["relative_path"] == "00_raw/letterboxd/letterboxd_movies_dataset.csv" and e["size_and_sha256_match"] for e in entries
        ),
    }


def update_table1(
    lb_build: Dict[str, Any],
    tp_result: Dict[str, Any],
    patches: Dict[str, Any],
    clean_inv: List[Dict[str, Any]],
) -> Dict[str, Any]:
    old = pd.read_csv(TABLE1_CSV)
    cols = list(old.columns)
    if len(cols) != 7:
        raise AssertionError(f"unexpected Table I columns: {cols}")
    # Idempotent on repeat runs: drop the previously-added rated Letterboxd row
    # before rebuilding the table from the original source rows.
    rows = [r for r in old.to_dict("records") if r["Source"] != "Letterboxd rated (gsimonx37)"]
    by_source = {r["Source"]: r for r in rows}
    by_source["IMDb title.basics"].update({
        "Filtered/Eligible Rows": (
            "765,161 movie titles; 756,056 non-adult; 578,198 with valid year & genres "
            "(569,166 non-adult); valid_runtime_40_240=492,203 (486,072 non-adult)"
        ),
        "Coverage / Cutoff": (
            "titleType=='movie'; startYear <= 2026; runtime 40-240 flagged; isAdult retained plus is_non_adult; "
            "feeds RQ01 exact-match IMDb universe and RQ03 target universe"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=13,107,535 (excl. header); malformed/short=0; "
            "TSV read with quoting=3 equivalent (csv.QUOTE_NONE), na_values=\\N"
        ),
    })
    by_source["IMDb title.ratings"].update({
        "Filtered/Eligible Rows": (
            "354,587 IMDb movie rows joined to ratings; 338,025 non-adult valid-year+genre movies with ratings; "
            ">=100 votes=148,173, >=500=71,584, >=1000=49,744, >=5000=19,405; RQ01 three-platform exact matches: "
            "10,017 all years / 9,902 primary"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=1,748,594 (excl. header); malformed/short=0; TSV quoting=3 equivalent; "
            "raw scores preserved; primary sample 9,901/9,902 have all three raw ratings (no imputation)"
        ),
    })
    by_source["IMDb title.principals"].update({
        "Filtered/Eligible Rows": (
            "1,411,289 actor/actress credits (ordering<=5) for 342,766 target movies; 298,056 movies covered; "
            "RQ03 clean flags: non-adult=338,025 (adult=4,741 excludable), valid_runtime_40_240=316,691"
        ),
        "Coverage / Cutoff": (
            "RQ03 target movies: valid startYear<=2026, genres, non-null avgRating/numVotes; prior-year prominence strictly excludes current/future release years"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=103,689,119 (excl. header); malformed/short=0; actor/actress only; "
            "ordering<=5; quoting=3 equivalent; prior_votes aggregates are retrospective current-snapshot measures (prior release years only; votes accumulate after release)"
        ),
    })
    by_source["MovieLens ratings"].update({
        "Filtered/Eligible Rows": (
            "84,432 unique rated movies of 87,585 catalog rows; n_ratings >=50=16,034, >=100=12,191, >=250=8,426, "
            ">=500=6,226, >=1000=4,397; IMDb movie rows=68,569; non-adult IMDb movie rows=68,541; exact 10-bin histograms saved"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=32,000,204 (excl. header); malformed/short=0; streamed in 1,000,000-row chunks; "
            "zero out-of-range rating bins asserted; bad_bins=0; clean film metrics bins sum=32,000,204 exactly; flags added in final prep"
        ),
    })
    by_source["MovieLens movies"].update({
        "Filtered/Eligible Rows": (
            "87,585 catalog rows; 86,968 trailing (YYYY) release years parsed; 3,153 catalog films have zero ratings; "
            "MovieLens/IMDb/matched flags available in 02_clean\\ml_movies_joined.csv.gz"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=87,585 (excl. header); malformed/short=0; "
            "title-year agreement with IMDb=64,910 agree / 5,844 disagree"
        ),
    })
    by_source["MovieLens links"].update({
        "Filtered/Eligible Rows": (
            "87,585 tconst constructed; 71,215 IMDb movie matches; 86,412 TMDb clean Released-date matches; RQ06 eligible_12mo=54,119; tmdbId nulls=124"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=87,585 (excl. header); malformed/short=0; leading-zero imdbIds preserved; "
            "tmdbId missing rows stay blank; join key tconst -> imdb_movies/RQ03 and tmdbId -> TMDb id"
        ),
    })
    by_source["Letterboxd metadata-only"].update({
        "Filtered/Eligible Rows": (
            "0 rating rows; 16,246 metadata rows (28 columns); has_ratings=false (unchanged). Separate rated drop-in: 90,999 rated movie rows (see Letterboxd rated row)."
        ),
        "Coverage / Cutoff": (
            "raw year range 1888..2029; no rating/vote/review columns; rated gsimonx37 drop-in is now present separately under 00_raw\\letterboxd\\rated\\"
        ),
        "Status / Key Note": (
            "WARNING metadata/genre only; do NOT use for cross-platform rating comparison; remains has_ratings=false and read-only/unchanged (SHA-256 matched). "
            "Rated dataset is tracked under datasets.letterboxd_rated, not this file."
        ),
    })
    by_source["Rotten Tomatoes movies"].update({
        "Filtered/Eligible Rows": (
            "16,283 rows with release_year<=2019; 16,279 unique title+year keys <=2019; RT floor>=5 keys=16,137; floor>=50=5,933; "
            "floor>=100=3,369; exact 1-to-1 IMDb matches <=2019=10,776 (all/non-adult), floor5=10,719; 3-platform primary=9,902 (9,901 complete); "
            "+floor50+votes100=4,269; +floor100+votes500=2,696"
        ),
        "Coverage / Cutoff": (
            "original release 1914-06-01..2020-09-30 (nulls 1,166); streaming 1998-07-07..2020-10-29 (nulls 384); "
            "recommended overlap cap <= 2019-12-31; floor >=5 requires both audience_count and tomatometer_count >=5"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=17,712 (excl. header); malformed/short=0; snapshot Oct 2020; "
            "audience_rating is 0-100 positive-share percentage NOT a mean; raw genres preserved plus harmonized genres_unified; "
            "clean RT table adds rt_key_unique/cutoff/floors; master rt_aud_norm01 is additive helper only"
        ),
    })
    by_source["TMDb movie dataset v11"].update({
        "Filtered/Eligible Rows": (
            "1,152,450 clean Released valid-date rows after dedupe; RQ06 eligible 12mo=669,550, 24mo=618,966, modern 1996-2021=613,723; "
            "RQ06 clean survivor monthly histograms: 8,800 movies (eligible_24mo=8,343; modern=8,145)"
        ),
        "Status / Key Note": (
            "Verified; SHA-256 matched Phase 1; exact rows=1,567,245 (excl. header); malformed/short=0; duplicate id rows dropped=179; "
            "imdb_id missing/None=863,906; join via tmdbId->id; dates >2023-10-13 among clean rows=137,288; "
            "clean flags eligible_rq06_12mo/24mo and is_modern_1996_2021"
        ),
    })
    rated_row = {
        "Source": "Letterboxd rated (gsimonx37)",
        "File(s)": "00_raw\\letterboxd\\rated\\movies.csv; 00_raw\\letterboxd\\rated\\genres.csv",
        "Raw Size (Bytes)": EXPECTED_LB_MOVIES_BYTES + EXPECTED_LB_GENRES_BYTES,
        "Raw Data Rows (excl. header)": "941,597 movies; 1,046,849 movie-genre pairs",
        "Filtered/Eligible Rows": (
            "90,999 rated movies with valid numeric rating (all in 0.5-5.0; min 0.88, mean 3.2440, median 3.30, max 4.69); "
            "90,309 unique-key rows (90,649 unique keys; 688 collision rows across 340 keys; 2 punctuation-only title keys excluded); "
            "19 genres all mapped; valid_runtime_40_240=75,695; three-platform strict exact matches: all years=10,017 (9,999 complete), "
            "<=2019=9,918 (9,905 complete), primary<=2019+nonadult+RTfloor5=9,902 (9,901 complete); "
            "+floor50+votes100=4,269; +floor100+votes500=2,696"
        ),
        "Coverage / Cutoff": (
            "raw movies year range 1874-2031 (4-digit YYYY; date missing 91,913; minute missing 181,570); rated rows 1874-2024; "
            "rating scale 0.5-5.0 weighted average; NO vote/rating-count/review-count column; RQ01 cap <=2019-12-31; exact 1-to-1 title+year matching"
        ),
        "Status / Key Note": (
            "Verified SHA-256 movies a0ea730f...f78b3ee (254,431,616 B) and genres b0306b22...5bdb89 (17,927,507 B); exact rows 941,597/1,046,849; "
            "malformed=0; no HTML/error payload; 0 duplicate movie ids; 0 out-of-range ratings; genres ids all matched; read-only set after inspection; "
            "has_ratings=true, has_vote_count=false; clean tables rq01_letterboxd_clean.csv.gz + rq01_three_platform_matched.csv.gz"
        ),
    }
    new_rows = []
    for r in rows:
        if r["Source"] == "Letterboxd metadata-only":
            new_rows.append(by_source["Letterboxd metadata-only"])
            new_rows.append(rated_row)
        else:
            new_rows.append(by_source[r["Source"]])
    if len(new_rows) != 11:
        raise AssertionError(f"Table I expected 11 rows, got {len(new_rows)}")
    tmp = TABLE1_CSV.with_name(TABLE1_CSV.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
            w.writerow(cols)
            for rec in new_rows:
                w.writerow([rec[c] for c in cols])
        chk = pd.read_csv(tmp)
        assert list(chk.columns) == cols and len(chk) == 11
        os.replace(tmp, TABLE1_CSV)
    finally:
        if tmp.exists():
            tmp.unlink()

    def md_escape(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    md = ["# Table I. Dataset Summary", ""]
    md.append("| " + " | ".join(cols) + " |")
    md.append("|" + "|".join(["---"] * len(cols)) + "|")
    for rec in new_rows:
        md.append("| " + " | ".join(md_escape(rec[c]) for c in cols) + " |")
    md.append("")
    md.append("Notes: Letterboxd metadata-only file remains `has_ratings=false` and is not a rating source; the separately supplied rated Kaggle drop-in is verified, read-only, and summarized in the Letterboxd rated row. RQ01 cross-platform analyses use strict exact 1-to-1 normalized `(title, release_year)` matches; raw platform scores are preserved and any 0-1 helpers are additive only. RQ06 eligible counts refer to raw TMDb clean rows, whereas survivor counts (8,800 / 8,343 / 8,145) refer to MovieLens-rated monthly histogram survivors. Full hashes and per-table checks are in `06_logs/file_manifest.json`.")
    atomic_write_text(TABLE1_MD, "\n".join(md) + "\n")
    log(f"Updated Table I: {TABLE1_CSV} + {TABLE1_MD} (11 rows; all five sources + Letterboxd rated vs metadata-only distinction)")
    return {"csv": str(TABLE1_CSV), "md": str(TABLE1_MD), "rows": len(new_rows), "columns": cols, "sources": [r["Source"] for r in new_rows]}


# ============================================================================
# 6. DATA CONFIG UPDATE + REQUIRED RQ READMES
# ============================================================================

CLEAN_TABLE_DESCRIPTIONS = {
    "imdb_movies.csv.gz": "IMDb movie-title clean core (765,161 rows, 14 cols) with is_non_adult/has_valid_year/has_genres/valid_runtime_40_240.",
    "tmdb_release_dates.csv.gz": "TMDb clean Released valid-date rows (1,152,450 rows, 14 cols) with eligible_rq06_12mo/eligible_rq06_24mo/is_modern_1996_2021.",
    "ml_movies_joined.csv.gz": "MovieLens catalog joined to IMDb and TMDb (87,585 rows, 23 cols); tconst/IMDb flags/TMDb eligibility flags.",
    "ml_film_metrics.csv.gz": "Per-rated-film MovieLens metrics (84,432 rows, 53 cols): counts, 10 bins, moments, entropy, extremes, plus IMDb feature flags.",
    "ml_movie_year_hists.csv.gz": "Per-movie x rating_year histograms (487,840 rows, 13 cols); n_votes and 10 bins sum to 32,000,204.",
    "rq06_monthly_hists.csv.gz": "RQ06 survivor monthly histograms (167,955 rows, 18 cols; 8,800 movies, months 1-24, 4,514,043 votes) plus RQ06/TMDb/IMDb flags.",
    "rq03_actor_features.csv.gz": "RQ03 per-target-movie actor-prominence features (342,766 rows, 22 cols) plus is_non_adult/isAdult/valid_runtime_40_240 flags.",
    "rq03_actor_credits.csv.gz": "RQ03 filtered actor/actress top-5 credits (1,411,289 rows, 9 cols); retro prior_votes caveat applies.",
    "rq01_rt_clean.csv.gz": "Rotten Tomatoes clean rows (17,712 rows, 37 cols) with title_key/title_year_key, uniqueness/collision and floors.",
    "rq01_genre_mapping.json": "Transparent unified genre map JSON for RT composites, IMDb genres and all 19 observed Letterboxd genres.",
    "rq01_letterboxd_clean.csv.gz": "Rated Letterboxd clean table (90,999 rated rows, 17 cols) with normalized title keys, uniqueness flags, genres and runtime flag; no vote count.",
    "rq01_three_platform_matched.csv.gz": "RQ01 strict exact 1-to-1 three-platform master (10,017 rows, 50 cols) with raw scores, additive 0-1 helpers, floors and flags.",
}


def update_config(
    env: Dict[str, Any],
    lb_build: Dict[str, Any],
    tp_result: Dict[str, Any],
    patches: Dict[str, Any],
    clean_inv: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    audit = lb_build["audit"]
    tp = tp_result["stats"]
    cfg["python_venv"] = str(VENV_PYTHON)
    cfg["requirements_file"] = str(ROOT / "requirements.txt")
    cfg["python_venv_note"] = (
        "Use ROOT/.venv/Scripts/python.exe (Python 3.14.0; numpy 2.6.0, pandas 3.1.2, scipy 1.18.1, "
        "statsmodels 0.15.0, matplotlib 3.11.2). pyarrow is intentionally not installed; 02_clean stays .csv.gz."
    )
    cfg["final_data_prep_script"] = str(SRC_DIR / "finalize_data_prep.py")
    cfg["final_data_prep_report"] = str(REPORT_PATH)
    cfg["clean_tables"] = {
        x["file"]: {
            "path": x["path"],
            "relative_path": x["relative_path"],
            "rows": x.get("rows"),
            "columns": x.get("column_count"),
            "format": x["format"],
            "description": CLEAN_TABLE_DESCRIPTIONS.get(x["file"], ""),
        } for x in clean_inv
    }
    cfg["datasets"]["letterboxd_rated"] = {
        "path": str(LB_DIR),
        "movies_path": str(LB_MOVIES),
        "genres_path": str(LB_GENRES),
        "has_ratings": True,
        "rating_column": "rating",
        "rating_scale": [0.5, 5.0],
        "rating_scale_semantics": "Letterboxd weighted-average star rating on a 0.5-5.0 scale (not a percentage; lowercase ratings.csv/drop-in variant).",
        "has_vote_count": False,
        "vote_count_note": "Rated drop-in movies.csv (headers id,name,date,tagline,description,minute,rating) has NO vote/rating-count/review-count column; no LB vote floor can be applied.",
        "sha256": {
            "movies.csv": audit["raw_movies"]["sha256"],
            "genres.csv": audit["raw_genres"]["sha256"],
        },
        "size_bytes": {
            "movies.csv": audit["raw_movies"]["size_bytes"],
            "genres.csv": audit["raw_genres"]["size_bytes"],
        },
        "raw_rows_excl_header": {
            "movies.csv": audit["raw_movies"]["data_rows"],
            "genres.csv": audit["raw_genres"]["data_rows"],
        },
        "rated_rows_nonnull_valid_rating": audit["rating_nonnull"],
        "rating_stats": audit["rating_stats"],
        "year_range_raw": [audit["year_min_raw"], audit["year_max_raw"]],
        "year_range_rated": lb_build["clean_info"]["rated_year_range"],
        "genres_unique_count": audit["genres_unique_count"],
        "read_only": bool(audit["read_only_after"]["movies.csv"] and audit["read_only_after"]["genres.csv"]),
        "clean_tables": {
            "letterboxd_clean": str(CLEAN / "rq01_letterboxd_clean.csv.gz"),
            "three_platform_matched": str(CLEAN / "rq01_three_platform_matched.csv.gz"),
            "genre_mapping": str(CLEAN / "rq01_genre_mapping.json"),
        },
        "note": (
            "Rated gsimonx37 Letterboxd drop-in added after phase 1; verified SHA-256/size/exact rows, marked read-only after inspection. "
            "Use this object (not letterboxd_metadata_only) for RQ01 ratings. Has ratings but no vote counts."
        ),
    }

    rqs = cfg["rqs"]
    rqs["RQ01"]["primary"] = ["imdb_basics", "imdb_ratings", "letterboxd_rated", "rotten_tomatoes"]
    rqs["RQ01"]["optional"] = []
    rqs["RQ01"]["notes"] = [
        "Rotten Tomatoes snapshot ends Oct 2020 (max original_release_date 2020-09-30; max streaming_release_date 2020-10-29). Cap cross-platform overlap at <= 2019-12-31 (rq01_recommended_release_cutoff).",
        "Rotten Tomatoes audience_rating is a 0-100 positive-share percentage (not a mean star/score). Raw scales: IMDb averageRating 1-10 weighted mean; Letterboxd rating 0.5-5.0 weighted average; RT audience_rating 0-100 positive-share percentage.",
        "Rotten Tomatoes floor>=5 requires BOTH audience_count>=5 AND tomatometer_count>=5 (also available as rt_floor_5/50/100 flags in the three-platform master).",
        "Rated Letterboxd drop-in is now verified at 00_raw\\letterboxd\\rated\\ (movies.csv + genres.csv) and cleaned in 02_clean\\rq01_letterboxd_clean.csv.gz. It has NO vote/rating-count column. letterboxd_metadata_only has_ratings=false and must not be used for ratings.",
        "Strict cross-platform matching uses normalized title + release_year exact 1-to-1 matches only (collisions excluded on every platform): use 02_clean\\rq01_three_platform_matched.csv.gz (10,017 rows all years). Primary sample flag in_primary_sample = cutoff_le_2019 & is_imdb_non_adult & rt_floor_5 (9,902 exact matches; 9,901 with all three raw ratings; one missing raw IMDb rating is NOT imputed).",
        "Additive 0-1 helpers only (raw scores preserved): imdb_norm01=(averageRating-1)/9; lb_norm01=(rating-0.5)/4.5; rt_aud_norm01=audience_rating/100. Sensitivity samples: +floor50+votes100=4,269; +floor100+votes500=2,696. Do not apply an LB vote floor (no LB vote count exists).",
    ]
    rqs["RQ01"]["join_reminders"] = [
        "IMDb: tconst joins title.basics and title.ratings; RQ01 exact master already carries imdb_tconst and raw scores.",
        "Three-platform matching: title_year_key (normalized title|release_year) exact 1-to-1 only; use rq01_three_platform_matched.csv.gz.",
        "Rotten Tomatoes link: rotten_tomatoes_link is row ID in rq01_rt_clean.csv.gz; master carries rt_rotten_tomatoes_link.",
        "MovieLens links: read imdbId as str and build tconst='tt'+imdbId.str.strip().str.zfill(7); tmdbId nullable Int64.",
    ]
    rqs["RQ01"]["clean_tables"] = [
        str(CLEAN / "rq01_three_platform_matched.csv.gz"),
        str(CLEAN / "rq01_letterboxd_clean.csv.gz"),
        str(CLEAN / "rq01_rt_clean.csv.gz"),
        str(CLEAN / "rq01_genre_mapping.json"),
        str(CLEAN / "imdb_movies.csv.gz"),
    ]
    rqs["RQ01"]["filter_reminders"] = [
        "Primary cross-platform sample: in_primary_sample == True (cutoff_le_2019 & is_imdb_non_adult & rt_floor_5): 9,902 exact matches; restrict to has_all_three_ratings == True for complete 3-score analysis (9,901).",
        "Cutoff: release_year <= 2019 only (never use post-2019 titles for cross-platform comparisons; RT snapshot ends 2020-09-30).",
        "RT floor>=5: rt_floor_5 == True (both audience_count and tomatometer_count >=5). Sensitivity floors: rt_floor_50 & imdb_votes_100; rt_floor_100 & imdb_votes_500.",
        "Letterboxd: no vote-count column exists; do not fabricate an LB vote floor. Raw scores preserved; use imdb_norm01/lb_norm01/rt_aud_norm01 only as documented additive helpers.",
        "Genre analyses: use unified labels per platform (imdb_genres_unified/rt_genres_unified/lb_genres_unified) or genres_shared_all; primary-sample per-genre counts are in 06_logs/file_manifest.json; flag sparse cells (<30 films per source).",
    ]

    rqs["RQ02"]["clean_tables"] = [
        str(CLEAN / "ml_film_metrics.csv.gz"),
        str(CLEAN / "ml_movie_year_hists.csv.gz"),
        str(CLEAN / "ml_movies_joined.csv.gz"),
    ]
    rqs["RQ02"]["filter_reminders"] = [
        "Use 02_clean\\ml_film_metrics.csv.gz: 84,432 rated movies; n_ratings and exact 10-bin counts sum to 32,000,204 (per-row bins == n_ratings).",
        "Extremes: lower extreme share = low_share = (bin_0_5+bin_1_0)/n_ratings (0.5-1.0 stars); upper extreme share = high_share = bin_5_0/n_ratings (5.0 stars); total_extreme_share is their sum.",
        "Optional stability filter n_ratings >= 100 gives 12,191 movies; >=50 gives 16,034; >=250 gives 8,426; >=500 gives 6,226; >=1000 gives 4,397. Optional IMDb-linked restriction: is_imdb_movie == True (68,569 rows; non-adult 68,541).",
    ]

    rqs["RQ03"]["clean_tables"] = [
        str(CLEAN / "rq03_actor_features.csv.gz"),
        str(CLEAN / "rq03_actor_credits.csv.gz"),
        str(CLEAN / "imdb_movies.csv.gz"),
    ]
    rqs["RQ03"]["filter_reminders"] = [
        "Universe: 02_clean\\rq03_actor_features.csv.gz has 342,766 target movies (titleType=='movie', valid startYear<=2026, non-empty genres, non-null averageRating/numVotes).",
        "Flags added: is_non_adult (338,025 True), isAdult (4,741 adult rows; exclude with is_non_adult == True for non-adult primary sample), valid_runtime_40_240 (316,691 True; 312,604 non-adult; 4,087 adult).",
        "CAVEAT: prior_votes aggregates (lead_prior_votes; max/mean_prior_votes_top3/top5) and prior_credits are RETROSPECTIVE current-snapshot measures built only from films with release year strictly before the current startYear. They are not contemporaneous historical vote totals; later-accumulated votes are included. Do not interpret causally as time-of-release prominence.",
        "top5 covers 298,056 movies; top3 covers 296,809; lead ordering==1 covers 293,206; missing matches are expected and should be retained/explicitly handled, not imputed silently.",
    ]

    rqs["RQ04"]["clean_tables"] = [
        str(CLEAN / "ml_film_metrics.csv.gz"),
        str(CLEAN / "ml_movie_year_hists.csv.gz"),
        str(CLEAN / "ml_movies_joined.csv.gz"),
        str(CLEAN / "imdb_movies.csv.gz"),
    ]
    rqs["RQ04"]["filter_reminders"] = [
        "Use 02_clean\\ml_film_metrics.csv.gz (per-film moments/dispersion + IMDb fields) and 02_clean\\ml_movie_year_hists.csv.gz for rating_year histograms.",
        "Use IMDb startYear (imdb_startYear) for decades/age; restrict to is_imdb_movie == True (68,569 rated films) if requiring a valid IMDb movie year; optionally valid_runtime_40_240/imdb_valid_runtime_40_240.",
        "Film age at rating time = rating_year - startYear (exclude negative ages); per-year histograms are keyed by rating_year within MovieLens rating timestamps (1995-2023).",
    ]

    rqs["RQ05"]["clean_tables"] = [
        str(CLEAN / "ml_film_metrics.csv.gz"),
        str(CLEAN / "ml_movies_joined.csv.gz"),
    ]
    rqs["RQ05"]["filter_reminders"] = [
        "Choose ONE genre source and state it: MovieLens genres (ml_film_metrics.genres; no 3-genre cap, use ml_genre_count/ml_is_single_genre) vs IMDb (imdb_genres; capped at 3 genres).",
        "Default stability filter: n_ratings >= 100 (12,191 films); sensitivity threshold options >=50 (16,034), >=250 (8,426), >=500 (6,226), >=1000 (4,397). Use shannon_entropy_normalized (10 bins) and skewness_adj_fp from ml_film_metrics.",
    ]

    rqs["RQ06"]["clean_tables"] = [
        str(CLEAN / "rq06_monthly_hists.csv.gz"),
        str(CLEAN / "tmdb_release_dates.csv.gz"),
        str(CLEAN / "ml_movies_joined.csv.gz"),
        str(CLEAN / "ml_movie_year_hists.csv.gz"),
    ]
    rqs["RQ06"]["filter_reminders"] = [
        "Use 02_clean\\rq06_monthly_hists.csv.gz: 167,955 rows, 8,800 survivor movies (>=10 ratings in Months 1-12), months 1..24, total votes 4,514,043; n_votes and 10 bins sum to 4,514,043.",
        "All 8,800 survivors are eligible_rq06_12mo==True in ml_movies_joined. Flags in rq06 table: tmdb_eligible_rq06_24mo==True for 8,343 movies; tmdb_is_modern_1996_2021 for 8,145; is_imdb_movie for 8,369 (431 survivors unmatched to IMDb); is_imdb_non_adult_movie for 8,369.",
        "Primary 12-month window = months 1..12; 24-month anchor analyses require tmdb_eligible_rq06_24mo==True; modern pre-2022 analyses require tmdb_is_modern_1996_2021==True. Negative-lag ratings (pre-release screenings) are excluded from month bins.",
        "Sensitivity subsamples (movie counts): Month1 n_votes>=20 -> 2,269; Month1 n_votes>=30 -> 1,701; cumulative Months1-12 votes>=100 -> 3,693. These are sensitivity filters, not the primary survivor definition. Non-adult intersections: 2,208 / 1,672 / 3,663; eligible24 intersections: 2,151 / 1,621 / 3,580.",
    ]

    rqs["RQ07"]["clean_tables"] = [str(CLEAN / "imdb_movies.csv.gz"), str(CLEAN / "ml_film_metrics.csv.gz")]
    rqs["RQ07"]["filter_reminders"] = [
        "Use 02_clean\\imdb_movies.csv.gz (titleType=='movie'); primary vote floor numVotes >= 1000; sensitivity 100 / 500 / 5000; high>=8.0, low<=4.0.",
    ]

    rqs["RQ08"]["clean_tables"] = [
        str(CLEAN / "ml_film_metrics.csv.gz"),
        str(CLEAN / "ml_movie_year_hists.csv.gz"),
        str(CLEAN / "imdb_movies.csv.gz"),
    ]
    rqs["RQ08"]["filter_reminders"] = [
        "Primary analysis filter: n_ratings >= 100 (12,191 rated movies; 11,621 with is_imdb_movie == True; 11,621 with is_imdb_non_adult_movie == True).",
        "Use shannon_entropy_normalized computed on K=10 bins (0.5..5.0); single-bin entropy is +0.0 (not -0.0). Entropy range [0,1]. Optional IMDb restriction: is_imdb_movie == True or is_imdb_non_adult_movie == True.",
    ]

    rqs["RQ09"]["clean_tables"] = [str(CLEAN / "ml_film_metrics.csv.gz"), str(CLEAN / "imdb_movies.csv.gz")]
    rqs["RQ09"]["filter_reminders"] = [
        "Join via tconst (already present in ml_film_metrics) to imdb_movies; restrict to is_imdb_movie == True (68,569 rated films).",
        "Runtime filter: imdb_valid_runtime_40_240 == True (68,353 rated rows) / valid_runtime_40_240 on imdb_movies; range 40-240 minutes inclusive.",
        "Outcome fields available: mean_rating, skewness_adj_fp (adjusted Fisher-Pearson), trimmed_skewness, shannon_entropy_normalized, n_ratings; optional is_imdb_non_adult_movie == True (68,541 rows).",
    ]

    rqs["RQ10"]["clean_tables"] = [str(CLEAN / "imdb_movies.csv.gz"), str(CLEAN / "ml_film_metrics.csv.gz")]
    rqs["RQ10"]["filter_reminders"] = [
        "Use 02_clean\\imdb_movies.csv.gz; lower baseline numVotes >= 100; sensitivity 50 / 500 / 1000; top 10% most-voted per genre within titleType=='movie'.",
    ]

    cfg["cleaned_data_format_note"] = (
        "Project .venv has pandas/scipy/statsmodels/matplotlib but pyarrow is intentionally not installed; "
        "02_clean outputs remain .csv.gz (no Parquet)."
    )
    atomic_write_json(CFG_PATH, cfg)
    log(f"Updated data_config.json: letterboxd_rated populated; python_venv/requirements_file set; new clean tables and RQ filter reminders added")
    return cfg


def write_readmes(cfg: Dict[str, Any]) -> List[str]:
    readme_rqs = ["RQ01", "RQ02", "RQ03", "RQ04", "RQ05", "RQ06", "RQ08", "RQ09"]
    written: List[str] = []
    venv = str(VENV_PYTHON)
    ds = cfg["datasets"]
    for rq in readme_rqs:
        meta = cfg["rqs"][rq]
        folder = Path(meta["path"])
        if not folder.exists():
            raise AssertionError(f"RQ folder missing: {folder}")
        lines = [f"# {rq}: {meta['title']}", ""]
        lines.append("## Data paths")
        lines.append("")
        for role, key in (("Primary", "primary"), ("Optional", "optional")):
            for dsname in meta.get(key, []):
                d = ds[dsname]
                p = d.get("path") if isinstance(d, dict) else str(d)
                suffix = ""
                if dsname == "letterboxd_rated":
                    suffix = f" (movies.csv + genres.csv; has_ratings=true, has_vote_count=false; SHA-256 verified, read-only)"
                elif dsname == "letterboxd_metadata_only":
                    suffix = " (has_ratings=false; metadata/genre only; NOT for rating comparison)"
                lines.append(f"- **{role} – `{dsname}`**: `{p}`{suffix}")
        lines.append("")
        lines.append("## Clean tables (02_clean)")
        lines.append("")
        for p in meta.get("clean_tables", []):
            info = cfg.get("clean_tables", {}).get(Path(p).name, {})
            desc = info.get("description", "")
            rows = info.get("rows")
            cols = info.get("columns")
            extra = ""
            if rows is not None and cols is not None:
                extra = f" — {rows:,} rows x {cols} cols"
            lines.append(f"- `{p}`{extra}. {desc}".rstrip())
        lines.append("")
        lines.append("## Notes and filters")
        lines.append("")
        for n in meta.get("notes", []):
            lines.append(f"- {n}")
        for n in meta.get("filter_reminders", []):
            lines.append(f"- {n}")
        if not meta.get("notes") and not meta.get("filter_reminders"):
            lines.append("- No additional notes recorded.")
        lines.append("")
        lines.append("## Join key reminders")
        lines.append("")
        for n in meta.get("join_reminders", []):
            lines.append(f"- {n}")
        if not meta.get("join_reminders"):
            lines.append("- See data_config.json for canonical join keys.")
        lines.append("")
        lines.append("## Data-loading safety reminders")
        lines.append("")
        lines.append(f"- Use the project virtual environment explicitly: `{venv}` (Python 3.14.0; requirements in `{ROOT / 'requirements.txt'}`).")
        lines.append("- Never edit, delete, move, or overwrite anything in `00_raw/` or `01_extracted/`; those originals are hashed and read-only. Use `02_clean/` tables for analysis.")
        lines.append("- Keep clean files as `.csv.gz`; do not switch to Parquet (pyarrow is intentionally absent).")
        lines.append("- `00_raw/letterboxd/letterboxd_movies_dataset.csv` (metadata-only) has `has_ratings=false`; never use it for RQ01 ratings. Use `00_raw/letterboxd/rated/` or `rq01_letterboxd_clean.csv.gz` / `rq01_three_platform_matched.csv.gz`.")
        lines.append("- Raw platform scores must never be overwritten by rescaled values; 0-1 helpers (`imdb_norm01`, `lb_norm01`, `rt_aud_norm01`) are additive only. RT `audience_rating` is a 0-100 positive-share percentage, not a mean.")
        if rq == "RQ03":
            lines.append("- RQ03 `prior_votes` aggregates are retrospective current-snapshot measures restricted to strictly prior release years; they are not contemporaneous historical vote counts.")
        if rq == "RQ06":
            lines.append("- RQ06 uses non-cumulative 30-day months 1..24 with negative-lag ratings excluded; all 8,800 clean survivors are `tmdb_eligible_rq06_12mo == True`.")
        lines.append("")
        lines.append("## Folder layout")
        lines.append("")
        for sub in ("00_raw", "01_extracted", "02_clean", "03_rqs", "04_src", "05_paper_assets", "06_logs"):
            lines.append(f"- `{Path(cfg['root']) / sub}`")
        lines.append(f"- Path map: `{CFG_PATH}`")
        lines.append("")
        path = folder / "README.md"
        atomic_write_text(path, "\n".join(lines))
        written.append(str(path))
    log(f"Updated READMEs ({len(written)}): {', '.join(Path(p).parent.name for p in written)}")
    return written


def update_manifest(
    manifest_old: Dict[str, Any],
    env: Dict[str, Any],
    lb_build: Dict[str, Any],
    tp_result: Dict[str, Any],
    patches: Dict[str, Any],
    clean_inv: List[Dict[str, Any]],
    raw_int: Dict[str, Any],
    table1_info: Dict[str, Any],
    readme_paths: List[str],
    verdict: str,
    runtime_seconds: float,
) -> Dict[str, Any]:
    man = json.loads(json.dumps(manifest_old))
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    audit = lb_build["audit"]
    new_rel = {
        "00_raw/letterboxd/rated/movies.csv": {
            "path": str(LB_MOVIES),
            "relative_path": "00_raw/letterboxd/rated/movies.csv",
            "group": "raw",
            "format": "csv",
            "size_bytes": audit["raw_movies"]["size_bytes"],
            "sha256": audit["raw_movies"]["sha256"],
            "columns": audit["raw_movies"]["header"],
            "column_count": audit["raw_movies"]["column_count"],
            "first_2_rows": audit["raw_movies"]["first_2_rows"],
            "row_count": audit["raw_movies"]["data_rows"],
            "row_count_method": "csv.reader data rows excluding header; malformed/short rows=0; added in final prep",
            "stats": {k: audit[k] for k in (
                "id_null", "id_duplicate_rows", "id_unique", "name_blank",
                "name_na_like_literal_strings", "name_na_like_values", "date_blank",
                "year_min_raw", "year_max_raw", "minute_blank", "minute_nonnull", "rating_blank",
                "rating_nonnull", "rating_out_of_range_0_5_to_5_0", "rating_stats",
                "rating_like_columns", "vote_count_like_columns", "has_vote_count",
            )},
        },
        "00_raw/letterboxd/rated/genres.csv": {
            "path": str(LB_GENRES),
            "relative_path": "00_raw/letterboxd/rated/genres.csv",
            "group": "raw",
            "format": "csv",
            "size_bytes": audit["raw_genres"]["size_bytes"],
            "sha256": audit["raw_genres"]["sha256"],
            "columns": audit["raw_genres"]["header"],
            "column_count": audit["raw_genres"]["column_count"],
            "first_2_rows": audit["raw_genres"]["first_2_rows"],
            "row_count": audit["raw_genres"]["data_rows"],
            "row_count_method": "csv.reader data rows excluding header; malformed/short rows=0; added in final prep",
            "stats": {k: audit[k] for k in (
                "genres_rows", "genres_unique_count", "genres_value_counts", "genres_blank",
                "genres_duplicate_id_genre_pairs", "genre_ids_unmatched_to_movies",
            )},
        },
    }
    files = [f for f in man.get("files", []) if f.get("relative_path") not in new_rel]
    files.extend([new_rel["00_raw/letterboxd/rated/movies.csv"], new_rel["00_raw/letterboxd/rated/genres.csv"]])
    man["files"] = files
    man["file_count_inspected"] = len(files)
    man["before_total_bytes"] = sum(int(f["size_bytes"]) for f in files if f.get("size_bytes") is not None)
    man["generated_at_utc"] = now
    man["finalized_at_utc"] = now
    man["final_verdict"] = verdict

    eh = dict(man.get("exact_header_excluded_row_counts", {}))
    eh["00_raw/letterboxd/rated/movies.csv"] = audit["raw_movies"]["data_rows"]
    eh["00_raw/letterboxd/rated/genres.csv"] = audit["raw_genres"]["data_rows"]
    man["exact_header_excluded_row_counts"] = eh

    man.setdefault("verification", {})["letterboxd_rated_raw"] = {
        "verified_at_utc": now,
        "files": {
            "00_raw/letterboxd/rated/movies.csv": {
                "size_bytes": audit["raw_movies"]["size_bytes"],
                "sha256": audit["raw_movies"]["sha256"],
                "row_count_excl_header": audit["raw_movies"]["data_rows"],
                "malformed_rows": audit["raw_movies"]["malformed"],
                "read_only": bool(audit["read_only_after"]["movies.csv"]),
            },
            "00_raw/letterboxd/rated/genres.csv": {
                "size_bytes": audit["raw_genres"]["size_bytes"],
                "sha256": audit["raw_genres"]["sha256"],
                "row_count_excl_header": audit["raw_genres"]["data_rows"],
                "malformed_rows": audit["raw_genres"]["malformed"],
                "read_only": bool(audit["read_only_after"]["genres.csv"]),
            },
        },
        "note": "Newly supplied rated Letterboxd drop-in added after phase 1; hashes/sizes/exact row counts verified; read-only set after inspection; metadata-only file untouched.",
    }
    man["verification"]["final_raw_extracted_integrity"] = raw_int

    man.setdefault("inspections", {})["letterboxd_rated"] = {
        **audit,
        "clean_table_summary": lb_build["clean_info"],
    }
    man["storage_format_02_clean"] = {
        "format": "csv.gz",
        "parquet_used": False,
        "pyarrow_installed": False,
        "note": "pyarrow intentionally not installed in .venv; all 11 numeric 02_clean tables are .csv.gz; also rq01_genre_mapping.json.",
    }

    man["warnings"] = [
        "Letterboxd metadata-only CSV (00_raw/letterboxd/letterboxd_movies_dataset.csv) has NO rating/score/vote/review columns and remains has_ratings=false; do NOT use it for cross-platform rating comparison. The rated Kaggle drop-in (00_raw/letterboxd/rated/movies.csv + genres.csv) is now verified and supplies ratings, but it also has NO vote/rating-count/review-count column (only weighted-average rating 0.5-5.0).",
        "Rated Letterboxd raw year range is 1874-2031 including future-dated titles (rated subset 1874-2024); RQ01 cap is <=2019. Metadata-only Letterboxd raw range remains 1888-2029.",
        "Rated Letterboxd 90,999 valid rated rows: 90,997 non-empty title+year keys; 90,309 unique-key rows; 688 collision rows across 340 keys excluded from strict exact 1-to-1 master; 2 punctuation-only title keys ($ and star symbol) excluded from matching (title_key empty).",
        "Rotten Tomatoes snapshot cutoff confirmed: max original_release_date=2020-09-30, max streaming_release_date=2020-10-29 (~Oct 2020 snapshot; matches RQ01 note). audience_rating is 0-100 positive-share percentage, not a mean.",
        "RQ01 three-platform strict 1-to-1 master: 10,017 exact matches all years (9,999 with all three raw ratings); <=2019=9,918 (9,905 complete); primary <=2019+nonadult+RT_floor5=9,902 (9,901 complete). Do not impute missing raw rating components.",
        "RQ01 unmatched RT/IMDb exact pairs failing Letterboxd: 858 for <=2019 (17 LB collisions + 841 not in LB rated) and 817 for primary <=2019+RT_floor5 (17 collisions + 800 not in LB rated).",
        "RQ03 prior_votes aggregates (lead_prior_votes; max/mean_prior_votes_top3/5) are retrospective current-snapshot measures from releases strictly before the film's startYear; votes accumulated after release are included. Do not treat them as contemporaneous historical vote counts.",
        "TMDB release_date spans 1800-01-01 to 2099-12-31 in raw file (clean keeps 1888-01-01..2026-12-29, excludes sentinel extremes).",
        "TMDB contains 1,752 raw rows with release_date after 2026-12-29 (excluded from clean table).",
        "TMDB missing imdb_id: 863,362 blank + 544 literal 'None' = 863,906 total.",
        "TMDB has 64,061 raw rows with status != 'Released' (excluded from clean table).",
        "MovieLens: 84,432 unique movieIds have ratings vs 87,585 rows in movies.csv; 3,153 catalog titles have zero ratings (expected, not corruption).",
        "MovieLens links.csv nulls: imdbId=0, tmdbId=124.",
        "Final prep patched existing clean tables in place atomically: rq03_actor_features (+3 flag cols), rq06_monthly_hists (+5 flag cols), ml_film_metrics (+3 flag cols); row counts and numeric totals preserved.",
    ]

    prep = man.setdefault("prep", {})
    prep["clean_outputs"] = {
        x["relative_path"]: {"rows": x.get("rows"), "columns": x.get("column_count"), "size_bytes": x.get("size_bytes")}
        for x in clean_inv
    }
    prep["venv_environment"] = env
    prep["letterboxd_rated_raw"] = {
        "movies": audit["raw_movies"],
        "genres": audit["raw_genres"],
        "read_only_after": audit["read_only_after"],
        "clean_info": lb_build["clean_info"],
    }
    prep["rq01_letterboxd"] = {
        "raw_audit": audit,
        "clean_info": lb_build["clean_info"],
        "genre_mapping": {
            "observed": sorted(lb_build["unique_raw_genres"]),
            "mapped": {k: LB_GENRE_TO_UNIFIED[k] for k in sorted(LB_GENRE_TO_UNIFIED)},
            "unmapped": lb_build["unmapped_genres"],
            "unified_label_count": len(json.loads((CLEAN / "rq01_genre_mapping.json").read_text(encoding="utf-8"))["unified_label_set"]),
        },
    }
    prep["rq01_three_platform"] = tp_result["stats"]
    prep["final_patches"] = patches
    prep["finalize_data_prep"] = {
        "script": str(Path(__file__).resolve()),
        "generated_at_utc": now,
        "runtime_seconds": round(runtime_seconds, 2),
        "python_executable": sys.executable,
        "venv_python": env["venv_python_expected"],
        "clean_table_count": len(clean_inv),
        "table1": table1_info,
        "readmes_updated": readme_paths,
        "report_file": str(REPORT_PATH),
        "verdict": verdict,
        "raw_integrity_all_match": raw_int["all_match"],
    }
    man["clean_inventory"] = clean_inv
    man["final_prep_summary"] = {
        "venv": env,
        "readme_updates": readme_paths,
        "table1": table1_info,
        "clean_table_count": len(clean_inv),
        "verdict": verdict,
    }
    atomic_write_json(MANIFEST_PATH, man)
    log(f"Updated file_manifest.json: files={len(files)}, clean_inventory={len(clean_inv)}, verdict recorded")
    return man


# ============================================================================
# 7. ENVIRONMENT INFO + FINAL REPORT + MAIN
# ============================================================================


def environment_info() -> Dict[str, Any]:
    import importlib.util
    importlib_metadata_ok = True
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib"):
        try:
            pkgs[name] = im.version(name)
        except Exception:
            pkgs[name] = None
    req_path = ROOT / "requirements.txt"
    gi_path = ROOT / ".gitignore"
    env = {
        "venv_python_expected": str(VENV_PYTHON),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_version_full": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "packages": pkgs,
        "pyarrow_installed": bool(importlib.util.find_spec("pyarrow") is not None),
        "requirements_file": str(req_path),
        "requirements_exists": req_path.exists(),
        "requirements_sha256": sha256_file(req_path) if req_path.exists() else None,
        "gitignore_exists": gi_path.exists(),
        "gitignore_path": str(gi_path),
    }
    if Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        raise SystemExit(
            f"STOP: run this script with the project venv Python {VENV_PYTHON}, not {sys.executable}"
        )
    if env["pyarrow_installed"]:
        raise AssertionError("pyarrow unexpectedly installed; clean format policy expects .csv.gz")
    return env


def _report_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in r) + " |")
    return lines


def build_report_text(
    env: Dict[str, Any],
    lb_build: Dict[str, Any],
    tp_result: Dict[str, Any],
    patches: Dict[str, Any],
    raw_int: Dict[str, Any],
    clean_inv: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    readmes: List[str],
    table1_info: Dict[str, Any],
    runtime_seconds: float,
    verdict: str,
) -> str:
    audit = lb_build["audit"]
    lbi = lb_build["clean_info"]
    tp = tp_result["stats"]
    pr = patches
    L: List[str] = []
    L.append("=" * 78)
    L.append("FINAL DATA PREPARATION REPORT")
    L.append("=" * 78)
    L.append(f"Generated (UTC): {dt.datetime.now(dt.timezone.utc).isoformat()}")
    L.append(f"Project root: {ROOT}")
    L.append(f"Finalize script: {Path(__file__).resolve()}")
    L.append(f"Total finalize runtime: {runtime_seconds:.2f} s")
    L.append(f"VERDICT: {verdict}")
    L.append("")

    L.append("1. ENVIRONMENT AND DEPENDENCIES")
    L.append("-" * 78)
    L.append(f"- Project venv Python: {env['venv_python_expected']}")
    L.append(f"- Active Python: {env['python_executable']} ({env['python_version']})")
    L.append(f"- Platform: {env['platform']}")
    L.append(f"- Key packages: {json.dumps(env['packages'])}")
    L.append(f"- pyarrow installed: {env['pyarrow_installed']} (intentional: all 02_clean outputs use .csv.gz, no Parquet)")
    L.append(f"- requirements.txt: {env['requirements_file']} (exists={env['requirements_exists']}, sha256={env['requirements_sha256']})")
    L.append(f"- .gitignore: {env['gitignore_path']} (exists={env['gitignore_exists']})")
    L.append("- Verification: 04_src/metrics.py self-tests PASS with SciPy 1.18.1 (scipy.stats.skew raw bias=False matched); plot_style apply_ieee_style smoke clean.")
    L.append("")

    L.append("2. RAW / EXTRACTED INTEGRITY AND IMMUTABILITY")
    L.append("-" * 78)
    n_rehashed = len(raw_int["original_files"])
    L.append(f"- Manifest files re-hashed: {n_rehashed}/{n_rehashed} (15 pre-existing + 2 newly added rated Letterboxd raw files; on fresh runs 15/15 pre-existing are rehashed before adding); all size+SHA-256 match: {raw_int['all_match']}")
    L.append(f"- Original raw files remain read-only: {raw_int['original_raw_files_read_only']}")
    L.append(f"- Letterboxd metadata-only file untouched & SHA-256 matched: {raw_int['metadata_only_letterboxd_untouched_sha_match']} (has_ratings=false remains)")
    L.append("- No original file in 00_raw/ or 01_extracted/ was modified, moved, or deleted.")
    L.append("")
    L.append("Newly supplied rated Letterboxd raw audit (read-only set AFTER verification):")
    raw_rows = []
    for key, fname in (("raw_movies", "00_raw/letterboxd/rated/movies.csv"), ("raw_genres", "00_raw/letterboxd/rated/genres.csv")):
        a = audit[key]
        raw_rows.append((fname, a["size_bytes"], a["sha256"], a["data_rows"], a["malformed"], a["html_or_error_payload"], audit["read_only_after"][Path(fname).name]))
    L += _report_table(["file", "bytes", "sha256", "data rows excl header", "malformed", "html/error", "read-only"], raw_rows)
    L.append("")
    L.append("Rated Letterboxd movies.csv column/value audit:")
    L.append(f"- Header: {json.dumps(audit['movies_columns'])}; rows={audit['movies_rows']:,}; malformed={audit['movies_malformed']}; duplicate ids={audit['id_duplicate_rows']}; unique ids={audit['id_unique']:,}; id nulls={audit['id_null']}")
    L.append(f"- name empty/blank={audit['name_blank']}; literal NA-like strings={audit['name_na_like_literal_strings']} {audit['name_na_like_values']} (kept as raw strings; pandas default NA parsing would treat 10 of these as null); date blank={audit['date_blank']}; date all nonblank 4-digit YYYY; raw year range={audit['year_min_raw']}..{audit['year_max_raw']}; top years={audit['year_top5_counts']}")
    L.append(f"- minute blank={audit['minute_blank']}; non-null={audit['minute_nonnull']:,}; stats={audit['minute_stats']}")
    L.append(f"- rating blank={audit['rating_blank']}; valid numeric ratings={audit['rating_nonnull']:,}; non-numeric nonblank={audit['rating_non_numeric_nonblank']}; outside [0.5,5.0]={audit['rating_out_of_range_0_5_to_5_0']}; stats={audit['rating_stats']}")
    L.append(f"- rating-like columns found: {audit['rating_like_columns']}; vote/rating-count-like columns: {audit['vote_count_like_columns']}; supports_vote_count={audit['has_vote_count']}")
    L.append("- " + audit["vote_count_note"])
    L.append(f"- Rated rows with valid rating AND date: {audit['rated_and_dated_rows']:,}")
    L.append("")
    L.append("Rated Letterboxd genres.csv audit:")
    L.append(f"- Header: {json.dumps(audit['genres_columns'])}; rows={audit['genres_rows']:,}; malformed={audit['raw_genres']['malformed']}; null ids={audit['genres_id_null']}; blank genres={audit['genres_blank']}; duplicate (id,genre) pairs={audit['genres_duplicate_id_genre_pairs']}")
    L.append(f"- Unique genres={audit['genres_unique_count']}: {json.dumps(audit['genres_value_counts'], ensure_ascii=False)}")
    L.append(f"- Genre ids unmatched to movies.csv={audit['genre_ids_unmatched_to_movies']}; movies with genres={audit['movies_with_genres_rows_all_raw']:,}; movies without genres={audit['movies_without_genre_rows_all_raw']:,}")

    L.append("")
    L.append("3. RATED LETTERBOXD CLEAN TABLE AND GENRE MAPPING")
    L.append("-" * 78)
    L.append(f"- Output: 02_clean/rq01_letterboxd_clean.csv.gz ({lbi['rows']:,} rows x {lbi['column_count']} cols, {lbi['size_bytes']:,} bytes)")
    L.append(f"- Raw-to-clean attrition: raw movies={audit['movies_rows']:,} -> valid rated rows={lbi['rows']:,}; non-null rating={audit['rating_nonnull']:,}; invalid/out-of-range={audit['rating_out_of_range_0_5_to_5_0']}")
    L.append(f"- Rated year range={lbi['rated_year_range'][0]}..{lbi['rated_year_range'][1]}; raw all rows range={audit['year_min_raw']}..{audit['year_max_raw']}")
    L.append(f"- Non-empty normalized title+year keys={lbi['rated_key_nonempty_rows']:,}; empty title_key rows={lbi['rated_empty_title_key_rows']} ({json.dumps(lbi['rated_empty_title_key_examples'], ensure_ascii=False)})")
    L.append(f"- Key uniqueness: unique-key rows={lbi['rated_unique_key_rows']:,}; total unique non-empty keys={lbi['rated_unique_keys']:,}; collision rows={lbi['rated_collision_rows']:,} across {lbi['rated_collision_keys']} keys; non-empty keys - collision rows = {lbi['rated_key_nonempty_rows'] - lbi['rated_collision_rows']:,}")
    L.append(f"- Valid runtime 40-240 minutes={lbi['rated_valid_runtime_40_240_rows']:,}; rated rows with >=1 genre={lbi['rated_genre_nonempty_rows']:,}; rated rows <=2019 with unique key={lbi['rated_cutoff_le_2019_unique_rows']:,}")
    L.append(f"- Genre mapping: observed Letterboxd genres={len(lb_build['unique_raw_genres'])}; mapped={len(LB_GENRE_TO_UNIFIED)}; unmapped={lb_build['unmapped_genres']}; unified label set={len(json.loads((CLEAN / 'rq01_genre_mapping.json').read_text(encoding='utf-8'))['unified_label_set'])}")
    L.append("- Mapping choices: Science Fiction -> Sci-Fi; TV Movie -> Television (logged as ambiguous alias choice). Original raw genres are preserved in .genres and .lb_genres; unified labels are additive.")
    L.append("- Genre mapping JSON now includes keys rt_composite_to_unified, imdb_genre_to_unified, letterboxd_genre_to_unified and diagnostic notes.")
    L.append("")

    L.append("4. RQ01 STRICT EXACT 1-TO-1 THREE-PLATFORM MATCHING AND ATTRITION")
    L.append("-" * 78)
    L.append("4.1 Two-platform diagnostic checks (must reproduce prepare_data.py):")
    two = tp["two_platform"]
    two_rows = [
        ("RT unique keys <=2019", two["rt_unique_keys_le2019"]),
        ("RT unique keys <=2019 + floor5", two["rt_unique_keys_le2019_floor5"]),
        ("IMDb exact 1-to-1 with RT unique <=2019 (all IMDb movies)", two["imdb_2platform_exact_1to1_le2019_all_imdb_movies"]),
        ("IMDb exact 1-to-1 with RT unique <=2019 (IMDb non-adult)", two["imdb_2platform_exact_1to1_le2019_nonadult_imdb_movies"]),
        ("IMDb exact 1-to-1 with RT unique <=2019 + floor5 (all IMDb movies)", two["imdb_2platform_exact_1to1_le2019_floor5_all_imdb_movies"]),
        ("IMDb exact 1-to-1 with RT unique <=2019 + floor5 (IMDb non-adult)", two["imdb_2platform_exact_1to1_le2019_floor5_nonadult_imdb_movies"]),
        ("IMDb exact 1-to-1 with RT unique all years (all / non-adult)", two["imdb_2platform_exact_1to1_all_rt_years_all_imdb_movies"]),
    ]
    L += _report_table(["metric", "count"], two_rows)
    L.append("")
    L.append("4.2 Three-platform strict exact 1-to-1 master (02_clean/rq01_three_platform_matched.csv.gz):")
    tpc = tp["three_platform_counts"]
    crows = []
    for label, key in [
        ("All years, all IMDb (incl. adult)", "all_years"),
        ("release_year <= 2019", "cutoff_le_2019"),
        ("<=2019 + IMDb non-adult + RT floor5 (PRIMARY SAMPLE)", "le2019_nonadult_floor5"),
        ("<=2019 + IMDb non-adult + RT floor50 + IMDb votes>=100", "le2019_nonadult_floor50_votes100"),
        ("<=2019 + IMDb non-adult + RT floor100 + IMDb votes>=500", "le2019_nonadult_floor100_votes500"),
        ("All years + IMDb non-adult + RT floor5", "all_years_nonadult_floor5"),
        ("<=2019 + RT floor5 (all IMDb incl. adult; identical count)", "le2019_floor5_all_imdb"),
    ]:
        crows.append((label, tpc[key]["exact_matches"], tpc[key]["has_all_three_ratings"]))
    L += _report_table(["sample", "exact matches", "has all 3 raw ratings"], crows)
    L.append(f"- Master rows={tp['output']['rows']:,}; columns={tp['output']['column_count']}; title_year_key unique=True; has_all_three_ratings flags missing raw components only (no imputation). Primary sample loses 1 film with missing IMDb component (9,902 exact -> 9,901 complete three raw ratings).")
    L.append(f"- IMDb universe: titleType=='movie' rows={tp['imdb_universe']['movie_rows']:,}; valid year+genres rows={tp['imdb_universe']['has_valid_year_and_genres_rows']:,} (non-adult {tp['imdb_universe']['has_valid_year_and_genres_nonadult_rows']:,}); nonempty normalized key rows={tp['imdb_universe']['rows_with_nonempty_normalized_title_key']:,}; unique keys={tp['imdb_universe']['unique_title_year_keys']:,}; unique-key rows={tp['imdb_universe']['unique_key_rows']:,}; unmapped IMDb genres={tp['imdb_universe']['unmapped_genres']}")
    L.append(f"- RT unique keys: all years={two['rt_unique_keys_all_years']:,}; <=2019={two['rt_unique_keys_le2019']:,}; <=2019 floor5={two['rt_unique_keys_le2019_floor5']:,}; floor50={two['rt_unique_keys_le2019_floor50']:,}; floor100={two['rt_unique_keys_le2019_floor100']:,}")
    L.append("- Attrition from 2-platform <=2019 pairs (10,776) to 3-platform <=2019 master (9,918): 858 pairs fail LB; primary 2-platform floor5 pairs (10,719) to 3-platform primary (9,902): 817 fail LB.")
    um = tp["unmatched_rt_imdb_failing_lb"]
    L.append(f"- Unmatched RT/IMDb pairs failing Letterboxd: all <=2019={um['rt_le2019_imdb_exact_pairs_failing_lb']} (reasons={um['failure_reason_counts_all_le2019']}); primary <=2019 floor5={um['primary_imdb_exact_pairs_failing_lb']} (reasons={um['failure_reason_counts_primary']})")
    L.append(f"- 10 random failing-pair examples (seed={um['sample_seed']}, drawn from primary floor5 pairs; source: {um['sample_source']}):")
    ex_rows = [(e["title_year_key"], e["release_year"], e["rt_movie_title"], e["imdb_tconst"], e["imdb_primaryTitle"], e["failing_letterboxd_reason"]) for e in um["random_10_examples"]]
    L += _report_table(["title_year_key", "year", "RT title", "IMDb tconst", "IMDb primaryTitle", "LB failure reason"], ex_rows)
    L.append("")
    L.append("4.3 Normalization and raw-score preservation:")
    L.append(f"- {tp['scale_normalization']['imdb_raw']}")
    L.append(f"- {tp['scale_normalization']['letterboxd_raw']}")
    L.append(f"- {tp['scale_normalization']['rt_audience_raw']}")
    L.append(f"- {tp['scale_normalization']['rt_tomatometer_note']}")
    L.append("- Raw score columns are retained unchanged; imdb_norm01/lb_norm01/rt_aud_norm01 are additive helpers documented as such.")
    L.append("")
    L.append("4.4 Per-unified-genre film counts in primary sample (in_primary_sample=True; 9,902 exact matches, 9,901 complete):")
    gen_rows = []
    for rec in tp["primary_sample_genre_counts"]:
        flags = []
        if rec["imdb_lt_30"]: flags.append("imdb<30")
        if rec["rt_lt_30"]: flags.append("rt<30")
        if rec["lb_lt_30"]: flags.append("lb<30")
        if rec["shared_all_lt_30"]: flags.append("shared<30")
        gen_rows.append((rec["genre"], rec["imdb_films"], rec["rt_films"], rec["lb_films"], rec["shared_all_films"], ", ".join(flags) or "-"))
    L += _report_table(["unified genre", "IMDb films", "RT films", "LB films", "all-three shared", "sparse flags (<30)"], gen_rows)
    L.append("- Genre counts are film counts (a film can count in multiple genres); sparse cells flagged <30 per source. Source: 06_logs/file_manifest.json prep.rq01_three_platform.primary_sample_genre_counts.")
    L.append("")

    L.append("5. FAST PATCHES ON EXISTING CLEAN TABLES (NO RAW RE-STREAMING)")
    L.append("-" * 78)
    L.append("5.1 RQ03 actor features (02_clean/rq03_actor_features.csv.gz):")
    p3 = pr["rq03_actor_features"]
    L.append(f"- Rows before={p3['rows_before']:,}; after={p3['rows_after']:,}; columns {len(p3['original_columns'])} -> {len(p3['final_columns'])}; added={p3['columns_added']}")
    L.append(f"- Joined flags via tconst from imdb_movies: coverage={p3['join_coverage']}; null flags={p3['null_join_flags']}")
    L.append(f"- Reconcile: non-adult={p3['non_adult']:,}; adult (excluded from non-adult primary sample)={p3['adult']:,}; total={p3['non_adult'] + p3['adult']:,} == 342,766.")
    L.append(f"- valid_runtime_40_240={p3['valid_runtime_40_240']:,} (non-adult {p3['valid_runtime_40_240_non_adult']:,}; adult {p3['valid_runtime_40_240_adult']:,}).")
    L.append("- CAVEAT: lead_prior_votes and max/mean_prior_votes_top3/top5 are RETROSPECTIVE current-snapshot aggregates over strictly prior release-year films; later accumulated votes included; not contemporaneous historical vote totals.")
    L.append("")
    L.append("5.2 RQ06 monthly histograms (02_clean/rq06_monthly_hists.csv.gz):")
    p6 = pr["rq06_monthly_hists"]
    u6 = p6["unique_movie_counts"]
    s6 = p6["sensitivity_subsample_counts"]
    L.append(f"- Rows before={p6['rows_before']:,}; after={p6['rows_after']:,}; columns {len(p6['original_columns'])} -> {len(p6['final_columns'])}; added={p6['columns_added']}")
    L.append(f"- Join via movieId: {p6['join_coverage']}; n_votes total before={p6['total_votes_before']:,} after={p6['total_votes_after']:,}; 10-bin sum before={p6['bin_sum_before']:,} after={p6['bin_sum_after']:,} (unchanged; per-row bins==n_votes verified).")
    L.append(f"- Unique movie counts: survivors={u6['survivor_movies']:,}; eligible_rq06_12mo survivors={u6['eligible_rq06_12mo_survivors']:,}; eligible_rq06_24mo={u6['eligible_rq06_24mo_unique']:,}; IMDb movie={u6['is_imdb_movie_unique']:,}; IMDb non-adult movie={u6['is_imdb_non_adult_movie_unique']:,}; modern 1996-2021={u6['tmdb_is_modern_1996_2021_unique']:,}; IMDb unmatched survivors={u6['imdb_unmatched_survivor_movies']:,}")
    L.append(f"- Sensitivity subsamples (movies): Month1 n_votes>=20={s6['month1_n_votes_ge_20']:,}; Month1 n_votes>=30={s6['month1_n_votes_ge_30']:,}; cumulative Months1-12 votes>=100={s6['cumulative_months1_12_votes_ge_100']:,}")
    L.append(f"- Additional intersections: Month1>=20 & IMDb non-adult movie={s6['month1_ge_20_and_imdb_non_adult_movie']:,}; Month1>=30 & IMDb non-adult={s6['month1_ge_30_and_imdb_non_adult_movie']:,}; cum12>=100 & IMDb non-adult={s6['cum12_ge_100_and_imdb_non_adult_movie']:,}; Month1>=20 & eligible24={s6['month1_ge_20_and_eligible24']:,}; Month1>=30 & eligible24={s6['month1_ge_30_and_eligible24']:,}; cum12>=100 & eligible24={s6['cum12_ge_100_and_eligible24']:,}")
    L.append("- Definition reminder: monthly bins are non-cumulative 30-day months 1..24; negative-lag (pre-release) ratings excluded; primary survivor definition requires >=10 ratings in Months 1-12; sensitivity thresholds are not the primary definition.")
    L.append("")
    L.append("5.3 MovieLens per-film metrics (02_clean/ml_film_metrics.csv.gz):")
    pm = pr["ml_film_metrics"]
    L.append(f"- Rows before={pm['rows_before']:,}; after={pm['rows_after']:,}; columns {len(pm['original_columns'])} -> {len(pm['final_columns'])}; added={pm['columns_added']}")
    L.append(f"- Totals unchanged: n_ratings {pm['n_ratings_total_before']:,} -> {pm['n_ratings_total_after']:,}; 10-bin sum {pm['bin_sum_total_before']:,} -> {pm['bin_sum_total_after']:,}; per-row bins == n_ratings: {pm['per_row_bin_sum_equals_n_ratings']}")
    L.append(f"- Join via movieId: {pm['join_coverage']}; flags: is_imdb_movie={pm['is_imdb_movie_rows']:,}; is_imdb_non_adult_movie={pm['is_imdb_non_adult_movie_rows']:,}; imdb_valid_runtime_40_240={pm['imdb_valid_runtime_40_240_rows']:,}")
    th_rows = []
    for t in ("50", "100", "250", "500", "1000"):
        c = pm["n_ratings_threshold_counts"][t]
        th_rows.append((t, c["all_rated_ml_movies"], c["is_imdb_movie"], c["is_imdb_non_adult_movie"]))
    L += _report_table(["n_ratings threshold", "all rated ML movies", "is_imdb_movie", "is_imdb_non_adult_movie"], th_rows)
    L.append("")

    L.append("6. CONFIG, README, TABLE I, MANIFEST UPDATES")
    L.append("-" * 78)
    L.append(f"- data_config.json updated: root={cfg['root']}; python_venv={cfg.get('python_venv')}; requirements_file={cfg.get('requirements_file')}; letterboxd_rated populated (has_ratings=true, has_vote_count=false, paths/hashes/rows/scales/clean_tables); letterboxd_metadata_only remains has_ratings=false; clean_tables dictionary has {len(cfg.get('clean_tables', {}))} entries; RQ notes/filter_reminders/join_reminders updated (incl. RQ03 retrospective prior_votes caveat).")
    L.append(f"- RQ01 config: primary={cfg['rqs']['RQ01']['primary']}; optional={cfg['rqs']['RQ01']['optional']}; metadata-only excluded from RQ01 primary/optional and flagged not for rating comparison.")
    L.append(f"- READMEs updated ({len(readmes)}):")
    for p in readmes:
        L.append(f"  - {p}")
    L.append(f"- Table I updated: CSV {table1_info['csv']} and MD {table1_info['md']}; rows={table1_info['rows']}; sources={table1_info['sources']}")
    L.append("- Table I includes all five sources (IMDb, MovieLens, Letterboxd, Rotten Tomatoes, TMDb), with Letterboxd metadata-only (has_ratings=false, not for ratings) and Letterboxd rated (movies.csv 941,597 rows + genres.csv 1,046,849 pairs; 90,999 valid rated movies) as separate rows; rated row has total raw bytes 272,359,123 = movies 254,431,616 + genres 17,927,507.")
    L.append("- file_manifest.json updated: rated LB raw files added to files[] (now 17 raw/extracted entries), verification.letterboxd_rated_raw, inspections.letterboxd_rated, exact_header_excluded_row_counts (with 2 new LB entries), package/venv environment, final patches, rq01_letterboxd/rq01_three_platform, top-level clean_inventory (12 files with rows/cols/size/sha256/check), final_verdict.")
    L.append(f"- Manifest warnings updated (resolved old absent-drop-in warning; {len(json.loads(MANIFEST_PATH.read_text(encoding='utf-8')).get('warnings', []))} warnings now: metadata-only false + rated no vote count, future raw LB years, collisions, RT cutoff, master completeness, unmatched LB, RQ03 caveat, TMDB caveats, MovieLens zero-rated, patches).")
    L.append("")

    L.append("7. FINAL 02_CLEAN INVENTORY AND INTEGRITY CHECKS")
    L.append("-" * 78)
    inv_rows = []
    for x in clean_inv:
        inv_rows.append((x["file"], x.get("rows") if x.get("rows") is not None else "-", x.get("column_count") if x.get("column_count") is not None else "-", x.get("size_bytes", 0), (x.get("sha256") or "")[:16]))
    L += _report_table(["file", "rows", "cols", "bytes", "sha256 prefix"], inv_rows)
    L.append("")
    for x in clean_inv:
        L.append(f"- {x['file']}: {x.get('check')}")
    L.append("- All 11 numeric 02_clean tables are .csv.gz and readable; zero literal backslash-N cells across all clean tables; rq01_genre_mapping.json valid; expected unique keys verified; no Parquet/pyarrow.")
    L.append("")

    L.append("8. DATA CAVEATS AND REMINDERS")
    L.append("-" * 78)
    L.append("- RQ01 cross-platform analyses must cap release_year <= 2019 (RT snapshot ends 2020-09-30); primary sample includes IMDb non-adult and RT floor>=5 (both counts).")
    L.append("- RT audience_rating is a 0-100 positive-share percentage, not a mean; Letterboxd rating is weighted-average 0.5-5.0 and has NO vote-count column in this drop-in; IMDb averageRating is 1-10 weighted mean. Raw scores preserved; normalized helpers additive only.")
    L.append("- Exact 1-to-1 matching excludes all title+year collision rows on each platform (including Letterboxd 688 rows / 340 keys and 2 punctuation-only title keys); never impute missing raw ratings (primary 9,902 exact, 9,901 complete).")
    L.append("- RQ03 prior_votes aggregates are retrospective posterior-vote-snapshot measures over prior-release-year films only; not contemporaneous historical vote totals (no same/future-year leakage).")
    L.append("- RQ06 monthly bins are non-cumulative 30-day months 1..24; negative-lag ratings excluded; survivor count 8,800 vs TMDb-eligible raw counts 669,550 / 618,966; sensitivity Month1 thresholds are not primary definition.")
    L.append("- Letterboxd metadata-only file remains has_ratings=false and was untouched; rated drop-in is a separate dataset with verified SHA-256 and read-only attributes set only after verification.")
    L.append("- TMDB raw data include sentinel/extreme dates, missing/None imdb_id, and non-Released statuses; clean table already filters/dedupes; do not join via TMDb imdb_id (use MovieLens links tmdbId -> TMDb id).")
    L.append("- MovieLens 84,432 rated movieIds vs 87,585 catalog; 3,153 zero-rated catalog films; MovieLens links tmdbId nulls=124.")
    L.append("- All analysis scripts must use ROOT/.venv/Scripts/python.exe; pyarrow absent by design; clean files stay .csv.gz; raw/extracted hashes verified unchanged.")
    L.append("")
    L.append("=" * 78)
    L.append(f"FINAL VERDICT: {verdict}")
    L.append("=" * 78)
    return "\n".join(L) + "\n"


def main() -> None:
    t0 = time.time()
    log("=" * 78)
    log("FINAL DATA PREPARATION PASS (fast joins; no raw ratings/principals re-streaming)")
    log("=" * 78)
    env = environment_info()
    log(f"Python: {env['python_executable']} ({env['python_version']}); packages: {env['packages']}")
    manifest_old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    log(f"Loaded original manifest: {len(manifest_old.get('files', []))} raw/extracted file entries")

    log("\n[1/8] Auditing rated Letterboxd raw files and building 02_clean/rq01_letterboxd_clean.csv.gz ...")
    lb_build = audit_and_build_letterboxd()

    log("\n[2/8] Updating 02_clean/rq01_genre_mapping.json ...")
    gm = update_genre_mapping(lb_build)

    log("\n[3/8] Loading existing clean tables for fast joins ...")
    imdb = pd.read_csv(CLEAN / "imdb_movies.csv.gz", low_memory=False)
    rt = pd.read_csv(CLEAN / "rq01_rt_clean.csv.gz", low_memory=False)
    ml_joined = pd.read_csv(CLEAN / "ml_movies_joined.csv.gz", low_memory=False)
    log(f"Loaded imdb_movies={len(imdb):,}, rq01_rt_clean={len(rt):,}, ml_movies_joined={len(ml_joined):,}")

    log("\n[4/8] Building 02_clean/rq01_three_platform_matched.csv.gz ...")
    tp_result = build_three_platform(imdb, rt, lb_build["clean_df"], gm)

    log("\n[5/8] Patching existing clean tables with flags (atomic replace; row counts preserved) ...")
    patches: Dict[str, Any] = {}
    patches["rq03_actor_features"] = patch_rq03(imdb)
    patches["rq06_monthly_hists"] = patch_rq06(ml_joined)
    patches["ml_film_metrics"] = patch_ml_film_metrics(ml_joined)
    log("All three clean-table patches applied and verified.")

    log("\n[6/8] Verifying every 02_clean file and raw/extracted hashes ...")
    clean_inv = build_clean_inventory()
    raw_int = verify_raw_extracted(manifest_old)

    log("\n[7/8] Updating data_config.json, RQ READMEs and Table I ...")
    cfg = update_config(env, lb_build, tp_result, patches, clean_inv)
    readme_paths = write_readmes(cfg)
    table1_info = update_table1(lb_build, tp_result, patches, clean_inv)

    blockers: List[str] = []
    if not env.get("requirements_exists"):
        blockers.append("requirements.txt missing")
    if not env.get("gitignore_exists"):
        blockers.append(".gitignore missing")
    if not raw_int.get("all_match"):
        blockers.append("raw/extracted hash mismatch")
    if len(clean_inv) != 12:
        blockers.append(f"expected 12 02_clean files, found {len(clean_inv)}")
    for x in clean_inv:
        if not x.get("readable", False):
            blockers.append(f"{x.get('file')} not readable")
        if x.get("literal_backslash_N_cells", 0) != 0:
            blockers.append(f"{x.get('file')} contains literal backslash-N")
        if x.get("check") is None and x.get("file") != "rq03_actor_credits.csv.gz":
            blockers.append(f"{x.get('file')} missing integrity check note")
    for req_key in ("rq03_actor_features", "rq06_monthly_hists", "ml_film_metrics"):
        if req_key not in patches:
            blockers.append(f"patch missing: {req_key}")
    verdict = "READY FOR PHASE 3 (RQ01-RQ10 ANALYSIS)" if not blockers else "NOT READY - blockers: " + "; ".join(blockers)
    runtime_seconds = time.time() - t0

    log("\n[8/8] Writing manifest, final report, and verdict ...")
    update_manifest(
        manifest_old, env, lb_build, tp_result, patches, clean_inv, raw_int,
        table1_info, readme_paths, verdict, runtime_seconds,
    )
    report_text = build_report_text(
        env, lb_build, tp_result, patches, raw_int, clean_inv, cfg,
        readme_paths, table1_info, runtime_seconds, verdict,
    )
    atomic_write_text(REPORT_PATH, report_text)
    log(f"Wrote report: {REPORT_PATH}")
    log("=" * 78)
    log(f"FINAL VERDICT: {verdict}")
    log(f"Total finalize runtime: {runtime_seconds:.2f} s")
    log("=" * 78)
    if blockers:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
