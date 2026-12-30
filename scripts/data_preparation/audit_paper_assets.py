"""Automated audit of Phase 3 paper assets.

Checks
------
1. Figures: presence, sizes, PDF page count/media box, minimum embedded font
   size (>= 6.5 pt), PNG non-blank pixels, and byte-for-byte match with the
   canonical RQ figure outputs.
2. LaTeX tables: tabular column counts, balanced braces, reserved-character
   hygiene, forbidden p-value renderings, and NaN/Inf tokens.
3. Supporting CSVs: parseable, non-empty, no literal NaN/Inf tokens.
4. Key-numbers JSON: valid strict JSON (no NaN/Infinity), finite floats, and
   cross-checks against the canonical RQ summary JSON files.
5. Writing pack: expected headings, assets referenced, no 0.000 p-values.
6. Integrity: SHA-256 re-hash of raw/extracted/clean files against the data
   preparation manifest.

Writes `06_logs/phase3_asset_audit.txt` and exits non-zero on any failure.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "05_paper_assets"
TABLES = ASSETS / "tables"
FIGS = ASSETS / "figures"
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

EXPECTED_FIGURES = [
    "fig_rq01_platforms.pdf",
    "fig_rq01_platforms.png",
    "fig_rq02_extremes.pdf",
    "fig_rq02_extremes.png",
    "fig_rq03_actors.pdf",
    "fig_rq03_actors.png",
    "fig_rq04_temporal_age.pdf",
    "fig_rq04_temporal_age.png",
    "fig_rq04_supp_entropy_by_decade.pdf",
    "fig_rq04_supp_entropy_by_decade.png",
    "fig_rq05_hybridization.pdf",
    "fig_rq05_hybridization.png",
    "fig_rq06_stabilization.pdf",
    "fig_rq06_stabilization.png",
    "fig_rq07_high_low_tiers.pdf",
    "fig_rq07_high_low_tiers.png",
    "fig_rq08_entropy.pdf",
    "fig_rq08_entropy.png",
    "fig_rq09_runtime.pdf",
    "fig_rq09_runtime.png",
    "fig_rq10_popularity.pdf",
    "fig_rq10_popularity.png",
]

EXPECTED_TEX = [
    "table1_dataset_summary.tex",
    "table2_rq_methods.tex",
    "table3_sec4a_platforms_extremes.tex",
    "table4_sec4b_dispersion_tiers.tex",
    "table5_sec4c_temporal.tex",
    "table6_sec4d_cast_runtime_pop.tex",
]

MIN_FONT_PT = 6.5
FONT_TOL = 0.01

RESULTS: list[str] = []
FAILURES: list[str] = []


def check(ok: bool, message: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    RESULTS.append(f"[{tag}] {message}")
    if not ok:
        FAILURES.append(message)
    return ok


def info(message: str) -> None:
    RESULTS.append(f"[INFO] {message}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Figures
# ---------------------------------------------------------------------------
def pdf_font_sizes(path: Path) -> list[float]:
    sizes: list[float] = []
    data = path.read_bytes()
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            dec = zlib.decompress(m.group(1))
        except Exception:
            continue
        for tm in re.finditer(rb"/[^\s]+\s+([\d.]+)\s+Tf", dec):
            try:
                sizes.append(float(tm.group(1)))
            except ValueError:
                continue
    return sizes


def pdf_media_box(path: Path) -> tuple[float, float] | None:
    b = path.read_bytes()
    m = re.search(rb"/MediaBox\s*\[([^\]]+)\]", b)
    if not m:
        return None
    parts = [float(x) for x in m.group(1).split()]
    if len(parts) != 4:
        return None
    return parts[2] - parts[0], parts[3] - parts[1]


def audit_figures() -> None:
    present = {p.name for p in FIGS.iterdir() if p.is_file()}
    check(all(n in present for n in EXPECTED_FIGURES),
          f"All {len(EXPECTED_FIGURES)} expected figure files exist in 05_paper_assets/figures")
    extra = sorted(present - set(EXPECTED_FIGURES))
    check(not extra, f"No unexpected files in 05_paper_assets/figures (extra={extra})")

    for name in EXPECTED_FIGURES:
        p = FIGS / name
        if not p.exists():
            continue
        check(p.stat().st_size > 0, f"{name}: non-zero size ({p.stat().st_size} bytes)")

    for name in EXPECTED_FIGURES:
        if not name.endswith(".pdf"):
            continue
        p = FIGS / name
        if not p.exists():
            continue
        pages = len(re.findall(rb"/Type\s*/Page\b", p.read_bytes()))
        check(pages == 1, f"{name}: single page (found {pages})")
        mb = pdf_media_box(p)
        check(mb is not None, f"{name}: MediaBox parsed")
        sizes = pdf_font_sizes(p)
        check(bool(sizes), f"{name}: embedded font sizes found ({len(sizes)})")
        if sizes:
            mn = min(sizes)
            check(mn >= MIN_FONT_PT - FONT_TOL, f"{name}: minimum embedded font {mn:.2f} pt >= {MIN_FONT_PT} pt")

    for name in EXPECTED_FIGURES:
        if not name.endswith(".png"):
            continue
        p = FIGS / name
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im)
        nonwhite = float(np.mean(np.any(arr < 245, axis=2)))
        check(0.005 < nonwhite < 0.95, f"{name}: non-blank ink fraction {nonwhite:.3f}")
        # Savefig uses bbox_inches='tight' with padding; outer border should be white.
        pad = max(2, int(0.01 * min(im.size)))
        border = np.concatenate([
            arr[:pad, :, :].reshape(-1, 3),
            arr[-pad:, :, :].reshape(-1, 3),
            arr[:, :pad, :].reshape(-1, 3),
            arr[:, -pad:, :].reshape(-1, 3),
        ])
        border_dark = float(np.mean(np.any(border < 245, axis=1)))
        check(border_dark < 0.02, f"{name}: white outer border (dark fraction {border_dark:.4f})")

    # canonical match
    for n, folder in CANON.items():
        for p in sorted((RQ_ROOT / folder / "figures").glob("*")):
            if p.suffix.lower() not in (".pdf", ".png"):
                continue
            dst = FIGS / p.name
            if not dst.exists():
                check(False, f"{p.name}: canonical figure missing from assets")
                continue
            check(sha256_file(p) == sha256_file(dst), f"{p.name}: assets copy matches canonical RQ output")


# ---------------------------------------------------------------------------
# 2. LaTeX tables
# ---------------------------------------------------------------------------
def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            out.append("")
            continue
        # strip unescaped % onward
        idx = -1
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                idx = i
                break
            i += 1
        out.append(line[:idx] if idx >= 0 else line)
    return "\n".join(out)


def count_cols(spec: str) -> int:
    # remove nested brace groups
    depth = 0
    cleaned = []
    for ch in spec:
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            continue
        if depth == 0:
            cleaned.append(ch)
    return sum(1 for ch in cleaned if ch in "lcrXpmb")


def unescaped_amp_count(line: str) -> int:
    count = 0
    for i, ch in enumerate(line):
        if ch != "&":
            continue
        bs = 0
        j = i - 1
        while j >= 0 and line[j] == "\\":
            bs += 1
            j -= 1
        if bs % 2 == 0:
            count += 1
    return count


def audit_table_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    body = strip_comments(text)
    check("\\begin{table" in body and "\\end{table" in body, f"{path.name}: complete table* environment")
    check("\\caption{" in body and "\\label{" in body, f"{path.name}: caption and label present")

    # reserved characters
    bad_chars = []
    for ln, line in enumerate(body.splitlines(), 1):
        for ch in ("_", "#"):
            for m in re.finditer(re.escape(ch), line):
                if m.start() == 0 or line[m.start() - 1] != "\\":
                    bad_chars.append((ln, ch))
        for m in re.finditer("%", line):
            if m.start() == 0 or line[m.start() - 1] != "\\":
                bad_chars.append((ln, "%"))
    check(not bad_chars, f"{path.name}: no unescaped _ # % in text (offenders={bad_chars[:5]})")
    double_esc = re.findall(r"\\\\[%_&#]", body)
    check(not double_esc, f"{path.name}: no double-backslash before reserved characters (found={double_esc[:5]})")

    # braces
    depth = 0
    min_depth = 0
    for ch in body:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            min_depth = min(min_depth, depth)
    check(depth == 0 and min_depth >= 0, f"{path.name}: balanced braces (final={depth}, min={min_depth})")

    # p-values
    bad_p = re.findall(r"(?<![\d.])0\.0+(?![\d])", body)
    check(not bad_p, f"{path.name}: no 0.000-style p-values (found={bad_p[:5]})")

    # NaN / Inf tokens
    bad_tokens = re.findall(r"\b(NaN|Inf|Infinity|nan|inf)\b", body)
    check(not bad_tokens, f"{path.name}: no NaN/Inf tokens (found={bad_tokens[:5]})")
    absurd = [m for m in re.findall(r"(?<![\d.])(\d{3,}(?:\.\d+)?)\s*\\%", body) if float(m) != 100.0]
    check(not absurd, f"{path.name}: no implausible percentages (found={absurd[:5]})")

    # tabular environments
    env_re = re.compile(r"\\begin\{(tabularx|tabular)\}(?:\{[^{}]*\})?\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    env_matches = list(env_re.finditer(body))
    check(bool(env_matches), f"{path.name}: at least one tabular environment")
    if not env_matches:
        return
    check(body.count("\\begin{tabularx}") + body.count("\\begin{tabular}") ==
          body.count("\\end{tabularx}") + body.count("\\end{tabular}"),
          f"{path.name}: tabular begin/end counts match")
    for env in env_matches:
        kind, spec = env.group(1), env.group(2)
        ncols = count_cols(spec)
        check(ncols > 0, f"{path.name}: {kind} column count parsed ({ncols})")
        end = body.find(f"\\end{{{kind}}}", env.end())
        chunk = body[env.end():end] if end > 0 else ""
        offenders = []
        for ln_off, line in enumerate(chunk.splitlines(), 1):
            s = line.strip()
            if not s:
                continue
            row_like = s.startswith("\\multicolumn") or unescaped_amp_count(s) > 0
            if not s.endswith("\\\\"):
                if row_like:
                    offenders.append((ln_off, "missing \\\\ row terminator", s[:80]))
                continue
            if s.startswith("\\") and any(s.startswith(cmd) for cmd in (
                    "\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "\\end", "\\begin")):
                continue
            sep = unescaped_amp_count(s)
            cells = s.split("&") if sep == 0 else None
            # split on unescaped ampersands manually
            cells = []
            cur = []
            i = 0
            while i < len(s):
                if s[i] == "&":
                    bs = 0
                    j = i - 1
                    while j >= 0 and s[j] == "\\":
                        bs += 1
                        j -= 1
                    if bs % 2 == 0:
                        cells.append("".join(cur))
                        cur = []
                        i += 1
                        continue
                cur.append(s[i])
                i += 1
            cells.append("".join(cur))
            span = 0
            for c in cells:
                m = re.match(r"\s*\\multicolumn\{(\d+)\}", c)
                span += int(m.group(1)) if m else 1
            if span != ncols:
                offenders.append((ln_off, span, ncols, s[:80]))
        check(not offenders, f"{path.name}: all {kind} rows have {ncols} columns (bad={offenders[:3]})")


def audit_tables() -> None:
    for name in EXPECTED_TEX:
        p = TABLES / name
        check(p.exists(), f"{name}: exists")
        if p.exists():
            check("Required in preamble" in p.read_text(encoding="utf-8"),
                  f"{name}: preamble requirement comment present")
            audit_table_file(p)

    csvs = sorted(TABLES.glob("table*_*.csv"))
    check(len(csvs) >= 20, f"Supporting CSVs present ({len(csvs)} files)")
    for p in csvs:
        try:
            df = pd.read_csv(p, keep_default_na=False)
            ok = len(df) > 0
        except Exception as exc:  # noqa: BLE001
            ok = False
            info(f"{p.name}: read error {exc}")
        check(ok, f"{p.name}: parseable non-empty CSV")
        raw = p.read_text(encoding="utf-8", errors="replace")
        bad = re.findall(r"\b(NaN|Inf|Infinity|nan|inf)\b", raw)
        check(not bad, f"{p.name}: no NaN/Inf tokens (found={bad[:5]})")


# ---------------------------------------------------------------------------
# 3. JSON
# ---------------------------------------------------------------------------
def load_summary(n: int) -> dict:
    p = next((RQ_ROOT / CANON[n] / "outputs").glob(f"rq{n:02d}_summary.json"))
    return json.loads(p.read_text(encoding="utf-8"))


def iter_floats(node: Any):
    if isinstance(node, dict):
        for v in node.values():
            yield from iter_floats(v)
    elif isinstance(node, list):
        for v in node:
            yield from iter_floats(v)
    elif isinstance(node, float):
        yield node


def audit_json() -> None:
    p = ASSETS / "phase3_key_numbers.json"
    check(p.exists(), "phase3_key_numbers.json: exists")
    if not p.exists():
        return
    raw = p.read_text(encoding="utf-8")
    bad = re.findall(r"\b(NaN|Infinity|-Infinity)\b", raw)
    check(not bad, f"phase3_key_numbers.json: no NaN/Infinity tokens (found={bad[:5]})")
    obj = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    check(all(k in obj for k in [f"rq{i:02d}" for i in range(1, 11)]), "phase3_key_numbers.json: rq01..rq10 keys")
    bad_floats = [x for x in iter_floats(obj) if not math.isfinite(x)]
    check(not bad_floats, f"phase3_key_numbers.json: all floats finite (bad={bad_floats[:5]})")
    check(obj.get("seed") == 20261229, "phase3_key_numbers.json: fixed seed 20261229 recorded")

    # cross-checks against canonical summaries
    j1, j2, j4, j5, j6, j7, j8, j9, j10 = (load_summary(i) for i in (1, 2, 4, 5, 6, 7, 8, 9, 10))
    checks = [
        ("rq01 film correlations", obj["rq01"]["film_correlations_primary"], j1["film_correlations_primary"]),
        ("rq02 film-level block", obj["rq02"]["overall_film_level"], j2["overall_film_level"]),
        ("rq02 pooled block", obj["rq02"]["overall_pooled"], j2["overall_pooled"]),
        ("rq04 Lens A primary n", obj["rq04"]["lensA"]["primary_n"], j4["lensA"]["primary_n"]),
        ("rq04 Lens B cells n>=30", obj["rq04"]["lensB"]["cells_after_n30"], j4["lensB"]["cells_after_n30"]),
        ("rq04 Lens B age buckets", obj["rq04"]["lensB"]["overall_age_buckets"], j4["lensB"]["overall_age_buckets"]),
        ("rq05 primary n", obj["rq05"]["scope"]["primary_n"], j5["scope"]["primary_n"]),
        ("rq06 overall block", obj["rq06"]["overall"], j6["overall"]),
        ("rq07 primary by genre", obj["rq07"]["primary_by_genre"], j7["primary_by_genre"]),
        ("rq08 KW block", obj["rq08"]["kw_entropy_across_genres"], j8["kw_entropy_across_genres"]),
        ("rq09 primary quadratic", obj["rq09"]["overall_quadratic_primary"], j9["overall_quadratic_primary"]),
        ("rq10 overall block", obj["rq10"]["overall_top10_vs_rest"], j10["overall_top10_vs_rest"]),
    ]
    for label, a, b in checks:
        check(a == b, f"phase3_key_numbers.json cross-check: {label} matches canonical summary")

    # RQ07 logit OR tables saved in key numbers must match canonical CSVs
    for fn, key in (("rq07_logit_low_le4.csv", "logit_low_top_genre_or"),
                    ("rq07_logit_high_ge8.csv", "logit_high_top_genre_or")):
        df = pd.read_csv(RQ_ROOT / CANON[7] / "outputs" / fn)
        recs = df[df["term"].str.startswith("genre_")].sort_values("odds_ratio", ascending=False).head(5)
        check(len(obj["rq07"][key]) == 5, f"phase3_key_numbers.json: {key} has five records")
        check(abs(obj["rq07"][key][0]["odds_ratio"] - float(recs.iloc[0]["odds_ratio"])) < 1e-12,
              f"phase3_key_numbers.json: {key} top OR matches canonical CSV")


# ---------------------------------------------------------------------------
# 4. Writing pack
# ---------------------------------------------------------------------------
def audit_writing_pack() -> None:
    p = ASSETS / "paper_writing_pack.md"
    check(p.exists(), "paper_writing_pack.md: exists")
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    check(p.stat().st_size > 20_000, f"paper_writing_pack.md: substantive size ({p.stat().st_size} bytes)")
    for i in range(1, 11):
        check(f"### RQ{i:02d}" in text, f"paper_writing_pack.md: RQ{i:02d} section present")
    for name in ("table1_dataset_summary.tex", "table6_sec4d_cast_runtime_pop.tex",
                 "fig_rq10_popularity.pdf", "phase3_key_numbers.json"):
        check(name in text, f"paper_writing_pack.md: references {name}")
    bad = re.findall(r"\bp(?:_holm)?\s*[=:]\s*0\.0+(?![\d])", text)
    check(not bad, f"paper_writing_pack.md: no 0.000-style p-values after p= (found={bad[:5]})")
    absurd = [m for m in re.findall(r"(?<![\d.])(\d{3,}(?:\.\d+)?)\s*%", text) if float(m) != 100.0]
    check(not absurd, f"paper_writing_pack.md: no implausible percentages (found={absurd[:5]})")
    bad_tok = re.findall(r"\b(NaN|Inf|Infinity|nan|inf)\b", text)
    check(not bad_tok, f"paper_writing_pack.md: no NaN/Inf tokens (found={bad_tok[:5]})")
    check("booktabs" in text and "tabularx" in text, "paper_writing_pack.md: preamble guidance present")


# ---------------------------------------------------------------------------
# 5. Integrity hashes
# ---------------------------------------------------------------------------
def audit_integrity() -> None:
    manifest_p = LOGS / "file_manifest.json"
    check(manifest_p.exists(), "file_manifest.json: exists")
    if not manifest_p.exists():
        return
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    entries: list[tuple[str, str]] = []
    for e in m.get("verification", {}).get("raw_canonical_sha256", []):
        entries.append((e["file"], e["sha256"]))
    for e in m.get("files", []):
        if e.get("group") == "extracted":
            entries.append((e["relative_path"], e["sha256"]))
    for e in m.get("clean_inventory", []):
        entries.append((e["relative_path"], e["sha256"]))

    ok_count = 0
    for rel, expected in entries:
        p = ROOT / rel
        if not p.exists():
            check(False, f"{rel}: manifest file exists")
            continue
        actual = sha256_file(p)
        if actual == expected:
            ok_count += 1
        else:
            check(False, f"{rel}: SHA-256 mismatch (expected {expected[:12]}.. got {actual[:12]}..)")
    check(ok_count == len(entries), f"Integrity: {ok_count}/{len(entries)} raw/extracted/clean files match manifest SHA-256")

    fr = m.get("verification", {}).get("final_raw_extracted_integrity", {})
    check(fr.get("all_match") is True, "file_manifest.json: final raw/extracted integrity all_match=True")
    check(fr.get("metadata_only_letterboxd_untouched_sha_match") is True,
          "file_manifest.json: metadata-only Letterboxd untouched (hash match)")
    check(fr.get("original_raw_files_read_only") is True,
          "file_manifest.json: original raw files read-only")


def main() -> int:
    RESULTS.append("PHASE 3 ASSET AUDIT")
    RESULTS.append("=" * 78)
    RESULTS.append(f"Audit UTC: {dt.datetime.now(dt.timezone.utc).isoformat()}")
    RESULTS.append(f"ROOT: {ROOT}")
    RESULTS.append(f"Python: {sys.version.split()[0]}")
    RESULTS.append("")

    audit_figures()
    audit_tables()
    audit_json()
    audit_writing_pack()
    audit_integrity()

    RESULTS.append("")
    RESULTS.append("=" * 78)
    if FAILURES:
        RESULTS.append(f"VERDICT: FAIL ({len(FAILURES)} failures)")
        for f in FAILURES:
            RESULTS.append(f"  - {f}")
    else:
        RESULTS.append("VERDICT: ALL CHECKS PASSED")
    RESULTS.append("=" * 78)

    out = LOGS / "phase3_asset_audit.txt"
    out.write_text("\n".join(RESULTS) + "\n", encoding="utf-8")
    print("\n".join(RESULTS))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
