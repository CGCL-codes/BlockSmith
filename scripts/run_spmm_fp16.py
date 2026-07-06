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
DEFAULT_RCBCSR_ROOT = REPO_ROOT / "outputs" / "preprocess" / "rcbcsr"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "spmm" / "blocksmith_fp16_n32.csv"
DEFAULT_BINARY = REPO_ROOT / "build" / "spmm" / "tcspmm_fp16"

KERNEL_HEADERS = {
    "--- Testing mma_kernel_base_transpose_fp16 ---": "base",
    "--- Testing mma_kernel_base_transpose_map_f2_fp16 ---": "f2",
    "--- Testing mma_kernel_base_transpose_balance_fp16 ---": "f2_balance",
    "--- Testing mma_kernel_base_transpose_map_f4_fp16 ---": "f4",
    "--- Testing mma_kernel_base_transpose_balance_f4_fp16 ---": "f4_balance",
}

CSV_FIELDS = [
    "matrix_id",
    "matrix_name",
    "rows",
    "cols",
    "nonzeros",
    "n",
    "status",
    "base_ms",
    "f2_ms",
    "f2_balance_ms",
    "f4_ms",
    "f4_balance_ms",
    "best_kernel",
    "best_ms",
    "best_gflops",
]


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ensure_csv(path: Path, fresh: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and not fresh:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def load_completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed: set[str] = set()
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") in {"all_pass", "diff_detected", "parsed"}:
                completed.add(row.get("matrix_name", "").lower())
    return completed


def parse_output(stdout: str) -> tuple[dict[str, str], dict[str, int | None]]:
    times = {f"{name}_ms": "" for name in KERNEL_HEADERS.values()}
    passes = {name: None for name in KERNEL_HEADERS.values()}
    current: str | None = None
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line in KERNEL_HEADERS:
            current = KERNEL_HEADERS[line]
            continue
        if current is None:
            continue
        match = re.match(r"Elapsed time:\s*([0-9.eE+-]+)\s*ms", line)
        if match:
            times[f"{current}_ms"] = match.group(1)
        elif "Results Check Passed" in line:
            passes[current] = 1
        elif line.startswith("Number of different elements:"):
            passes[current] = 0
    return times, passes


def scheduled_rows(rows, names, limit, completed, resume):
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


def add_best(row: dict[str, str]) -> None:
    choices = []
    for key in ("base_ms", "f2_ms", "f2_balance_ms", "f4_ms", "f4_balance_ms"):
        raw = row.get(key, "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if value > 0:
            choices.append((value, key.removesuffix("_ms")))
    if not choices:
        row["best_kernel"] = ""
        row["best_ms"] = ""
        row["best_gflops"] = ""
        return
    best_ms, best_kernel = min(choices)
    gflops = 2.0 * float(row["nonzeros"]) * float(row["n"]) / best_ms / 1e6
    row["best_kernel"] = best_kernel
    row["best_ms"] = f"{best_ms:.7f}"
    row["best_gflops"] = f"{gflops:.6f}"


def append_row(path: Path, row: dict[str, str]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run BlockSmith FP16 SpMM on preprocessed matrices.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    parser.add_argument("--rcbcsr-root", type=Path, default=DEFAULT_RCBCSR_ROOT)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--iter", type=int, default=50)
    parser.add_argument("--balance-size", type=int, default=16)
    parser.add_argument("--timeout-sec", type=int, default=1800)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--matrix", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if not args.binary.is_file():
        print(f"Missing SpMM binary: {args.binary}", file=sys.stderr)
        print("Run scripts/build.sh first.", file=sys.stderr)
        return 1
    if args.n % 32 != 0:
        print("FP16 N must be divisible by 32.", file=sys.stderr)
        return 1

    ensure_csv(args.output_csv, args.fresh_start)
    manifest = load_manifest(args.manifest)
    completed = set() if (args.no_resume or args.fresh_start) else load_completed(args.output_csv)
    jobs = scheduled_rows(
        manifest,
        {name.lower() for name in args.matrix},
        args.limit,
        completed,
        not args.no_resume,
    )
    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    print(f"Scheduled {len(jobs)} matrices.")
    for idx, meta in enumerate(jobs, start=1):
        name = meta["matrix_name"]
        matrix_path = args.matrix_root / name / f"{name}.mtx"
        rcbcsr_path = args.rcbcsr_root / name / f"{name}.txt"
        row = {
            "matrix_id": meta["matrix_id"],
            "matrix_name": name,
            "rows": meta["rows"],
            "cols": meta["cols"],
            "nonzeros": meta["nonzeros"],
            "n": str(args.n),
            "status": "unknown",
            "base_ms": "",
            "f2_ms": "",
            "f2_balance_ms": "",
            "f4_ms": "",
            "f4_balance_ms": "",
            "best_kernel": "",
            "best_ms": "",
            "best_gflops": "",
        }
        if not matrix_path.is_file():
            row["status"] = "missing_matrix"
            append_row(args.output_csv, row)
            print(f"[{idx}/{len(jobs)}] {name}: missing matrix")
            continue
        if not rcbcsr_path.is_file():
            row["status"] = "missing_rcbcsr"
            append_row(args.output_csv, row)
            print(f"[{idx}/{len(jobs)}] {name}: missing RC-BCSR")
            continue

        cmd = [
            str(args.binary),
            str(matrix_path),
            str(rcbcsr_path),
            str(args.n),
            str(args.iter),
            str(args.balance_size),
        ]
        print(f"[{idx}/{len(jobs)}] {name}: FP16 SpMM")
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
            times, passes = parse_output(proc.stdout)
            row.update(times)
            add_best(row)
            if proc.returncode != 0:
                row["status"] = f"error_{proc.returncode}"
            elif all(value == 1 for value in passes.values()):
                row["status"] = "all_pass"
            elif any(value == 0 for value in passes.values()):
                row["status"] = "diff_detected"
            else:
                row["status"] = "parsed"
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"

        append_row(args.output_csv, row)
        print(f"[{idx}/{len(jobs)}] {name}: {row['status']} best={row['best_ms'] or 'NA'} ms")

    print(f"Results: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
