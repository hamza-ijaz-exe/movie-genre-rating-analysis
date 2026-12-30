"""Master Phase 3 runner: executes all ten RQ scripts sequentially.

Captures exit code, runtime, stdout/stderr per script; never silently swallows
non-zero exits (records all, then exits non-zero if any failed).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "06_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCRIPTS = [
    ("RQ01", ROOT / "03_rqs" / "RQ01_platform_comparison" / "scripts" / "run_rq01.py"),
    ("RQ02", ROOT / "03_rqs" / "RQ02_extreme_ratings" / "scripts" / "run_rq02.py"),
    ("RQ03", ROOT / "03_rqs" / "RQ03_actor_prominence" / "scripts" / "run_rq03.py"),
    ("RQ04", ROOT / "03_rqs" / "RQ04_film_age" / "scripts" / "run_rq04.py"),
    ("RQ05", ROOT / "03_rqs" / "RQ05_genre_hybridization" / "scripts" / "run_rq05.py"),
    ("RQ06", ROOT / "03_rqs" / "RQ06_12mo_stabilization" / "scripts" / "run_rq06.py"),
    ("RQ07", ROOT / "03_rqs" / "RQ07_high_vs_low_share" / "scripts" / "run_rq07.py"),
    ("RQ08", ROOT / "03_rqs" / "RQ08_rating_entropy" / "scripts" / "run_rq08.py"),
    ("RQ09", ROOT / "03_rqs" / "RQ09_runtime_skewness" / "scripts" / "run_rq09.py"),
    ("RQ10", ROOT / "03_rqs" / "RQ10_vote_volume_vs_rating" / "scripts" / "run_rq10.py"),
]


def main() -> int:
    started = dt.datetime.now(dt.timezone.utc)
    t_all = time.time()
    log_path = LOG_DIR / "phase3_run_all.log"
    results = []
    lines = []
    lines.append("=" * 78)
    lines.append("PHASE 3 MASTER RUNNER")
    lines.append("=" * 78)
    lines.append(f"Started UTC: {started.isoformat()}")
    lines.append(f"Python: {sys.executable}")
    lines.append(f"ROOT: {ROOT}")
    lines.append("")

    for rq, script in SCRIPTS:
        t0 = time.time()
        if not script.exists():
            res = {
                "rq": rq, "script": str(script.relative_to(ROOT)).replace("\\", "/"),
                "exists": False, "exit_code": None, "runtime_seconds": 0.0,
                "stdout_tail": "", "stderr_tail": "SCRIPT MISSING",
            }
            results.append(res)
            lines.append(f"[{rq}] MISSING SCRIPT: {script}")
            continue
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = round(time.time() - t0, 2)
        out_tail = "\n".join(proc.stdout.splitlines()[-8:])
        err_tail = "\n".join(proc.stderr.splitlines()[-12:])
        res = {
            "rq": rq, "script": str(script.relative_to(ROOT)).replace("\\", "/"),
            "exists": True, "exit_code": int(proc.returncode), "runtime_seconds": elapsed,
            "stdout_tail": out_tail, "stderr_tail": err_tail,
        }
        results.append(res)
        status = "OK" if proc.returncode == 0 else "FAILED"
        lines.append(f"[{rq}] {status} exit={proc.returncode} runtime={elapsed:.2f}s script={res['script']}")
        if proc.returncode != 0:
            lines.append("  stderr tail:")
            for ln in proc.stderr.splitlines()[-12:]:
                lines.append("    " + ln)
        lines.append("")

    total = round(time.time() - t_all, 2)
    finished = dt.datetime.now(dt.timezone.utc)
    n_fail = sum(1 for r in results if r["exit_code"] != 0)
    lines.append("=" * 78)
    lines.append(f"Finished UTC: {finished.isoformat()}; total runtime: {total:.2f}s")
    lines.append(f"Summary: {len(results) - n_fail}/{len(results)} scripts exit 0; failures={n_fail}")
    lines.append("=" * 78)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "python": sys.executable,
        "total_runtime_seconds": total,
        "n_scripts": len(results),
        "n_exit_zero": len(results) - n_fail,
        "n_failed": n_fail,
        "runs": results,
        "log_file": str(log_path),
    }
    (LOG_DIR / "phase3_run_all_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
