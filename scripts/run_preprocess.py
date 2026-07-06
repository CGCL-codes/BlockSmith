#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "matrices_manifest.csv"
DEFAULT_MATRIX_ROOT = REPO_ROOT / "datasets"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "preprocess"
DEFAULT_BINARY = REPO_ROOT / "preprocess" / "programs" / "preprocess_main_cuda"

TAG_RE = {
    "preprocess_ms": re.compile(r"\[ours_preprocess_ms\]\s+total=([0-9.eE+-]+)"),
}

CSV_FIELDS = [
    "matrix_id",
    "matrix_name",
    "rows",
    "cols",
    "nonzeros",
    "status",
    "preprocess_ms",
    "reordered_mtx",
    "rcbcsr_txt",
]


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed: set[str] = set()
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "ok":
                completed.add(row.get("matrix_name", "").lower())
    return completed


def ensure_csv(path: Path, fresh: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and not fresh:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def parse_times(stdout: str) -> dict[str, str]:
    parsed = {key: "" for key in TAG_RE}
    for key, pattern in TAG_RE.items():
        match = pattern.search(stdout)
        if match:
            parsed[key] = match.group(1)
    return parsed


def scheduled_rows(
    rows: list[dict[str, str]],
    names: set[str],
    limit: int | None,
    completed: set[str],
    resume: bool,
) -> list[dict[str, str]]:
    result = []
    for row in rows:
        key = row["matrix_name"].lower()
        if names and key not in names:
            continue
        if resume and key in completed:
            continue
        result.append(row)
        if limit is not None and len(result) >= limit:
            break
    return result


def append_row(path: Path, row: dict[str, str]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run BlockSmith GPU preprocessing on the benchmark matrices."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--row-block", type=int, default=8)
    parser.add_argument("--col-block", type=int, default=0, help="0 enables the CUDA preprocessor auto-width policy.")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--timeout-sec", type=int, default=1800)
    parser.add_argument("--matrix", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--verbose-timing", action="store_true")
    args = parser.parse_args()

    if not args.binary.is_file():
        print(f"Missing preprocessor binary: {args.binary}", file=sys.stderr)
        print("Run scripts/build.sh first.", file=sys.stderr)
        return 1

    output_csv = args.output_root / "preprocess_results.csv"
    block_log = args.output_root / "reordered_blocks_log.csv"
    ensure_csv(output_csv, args.fresh_start)
    if args.fresh_start or not block_log.exists():
        block_log.parent.mkdir(parents=True, exist_ok=True)
        block_log.write_text("MatrixName,ReorderedBlockCount,PreprocessMs\n", encoding="utf-8")

    manifest = load_manifest(args.manifest)
    completed = set() if (args.no_resume or args.fresh_start) else load_completed(output_csv)
    jobs = scheduled_rows(
        manifest,
        {name.lower() for name in args.matrix},
        args.limit,
        completed,
        not args.no_resume,
    )
    print(f"Scheduled {len(jobs)} matrices.")

    env = os.environ.copy()
    if args.verbose_timing:
        env["BLOCKSMITH_PREPROCESS_TIMING_VERBOSE"] = "1"

    for idx, meta in enumerate(jobs, start=1):
        name = meta["matrix_name"]
        matrix_path = args.matrix_root / name / f"{name}.mtx"
        reordered_path = args.output_root / "reordered_mtx" / name / f"{name}.mtx"
        rcbcsr_path = args.output_root / "rcbcsr" / name / f"{name}.txt"
        reordered_path.parent.mkdir(parents=True, exist_ok=True)
        rcbcsr_path.parent.mkdir(parents=True, exist_ok=True)

        row = {
            "matrix_id": meta["matrix_id"],
            "matrix_name": name,
            "rows": meta["rows"],
            "cols": meta["cols"],
            "nonzeros": meta["nonzeros"],
            "status": "unknown",
            "preprocess_ms": "",
            "reordered_mtx": str(reordered_path),
            "rcbcsr_txt": str(rcbcsr_path),
        }

        if not matrix_path.is_file():
            row["status"] = "missing_matrix"
            append_row(output_csv, row)
            print(f"[{idx}/{len(jobs)}] {name}: missing matrix")
            continue

        cmd = [
            str(args.binary),
            str(matrix_path),
            str(reordered_path),
            str(args.row_block),
            str(args.col_block),
            str(args.threshold),
            str(rcbcsr_path),
            str(block_log),
        ]

        print(f"[{idx}/{len(jobs)}] {name}: preprocessing")
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=args.timeout_sec,
                env=env,
                check=False,
            )
            parsed = parse_times(proc.stdout)
            row.update(parsed)
            if proc.returncode == 0:
                row["status"] = "ok"
            elif proc.returncode == 10:
                row["status"] = "skipped_size"
            else:
                row["status"] = f"error_{proc.returncode}"
                tail = "\n".join(proc.stdout.splitlines()[-20:])
                if tail:
                    print(tail)
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"

        append_row(output_csv, row)
        print(
            f"[{idx}/{len(jobs)}] {name}: {row['status']} "
            f"preprocess={row['preprocess_ms'] or 'NA'} ms"
        )

    print(f"Results: {output_csv}")
    print(f"RC-BCSR output root: {args.output_root / 'rcbcsr'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
