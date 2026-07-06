#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "matrices_manifest.csv"
DEFAULT_INPUT = REPO_ROOT / "outputs" / "preprocess" / "preprocess_results.csv"
DEFAULT_REFERENCE = REPO_ROOT / "results_reference" / "preprocess" / "blocksmith_reorder_overhead_n256.csv"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "preprocess" / "blocksmith_reorder_overhead_n256.csv"

FIELDS = [
    "matrix_id",
    "matrix_name",
    "rows",
    "cols",
    "nonzeros",
    "blocksmith_preprocess_ms",
    "cusparse_n256_ms",
    "blocksmith_overhead_x",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_run_times(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    times: dict[str, str] = {}
    for row in read_csv(path):
        if row.get("status") != "ok":
            continue
        key = row.get("matrix_name", "").lower()
        value = row.get("preprocess_ms", "")
        if key and value:
            times[key] = value
    return times


def numeric_or_blank(raw: str) -> str:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return f"{value:.6f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute the BlockSmith preprocess-overhead CSV."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reference-times",
        action="store_true",
        help="Ignore run output and emit the checked-in reference BlockSmith times.",
    )
    args = parser.parse_args()

    manifest = read_csv(args.manifest)
    reference = {row["matrix_name"].lower(): row for row in read_csv(args.reference_csv)}
    run_times = {} if args.reference_times else load_run_times(args.input_csv)

    rows = []
    for meta in manifest:
        key = meta["matrix_name"].lower()
        ref = reference.get(key, {})
        bs_raw = run_times.get(key, ref.get("blocksmith_preprocess_ms", ""))
        cus_raw = ref.get("cusparse_n256_ms", "")
        bs = numeric_or_blank(bs_raw)
        cus = numeric_or_blank(cus_raw)
        overhead = ""
        if bs and cus:
            overhead = f"{float(bs) / float(cus):.6f}"
        rows.append(
            {
                "matrix_id": meta["matrix_id"],
                "matrix_name": meta["matrix_name"],
                "rows": meta["rows"],
                "cols": meta["cols"],
                "nonzeros": meta["nonzeros"],
                "blocksmith_preprocess_ms": bs,
                "cusparse_n256_ms": cus,
                "blocksmith_overhead_x": overhead,
            }
        )

    write_csv(args.output_csv, rows, FIELDS)

    sorted_rows = sorted(
        rows,
        key=lambda r: (
            r["blocksmith_overhead_x"] == "",
            float(r["blocksmith_overhead_x"]) if r["blocksmith_overhead_x"] else float("inf"),
            r["matrix_name"].lower(),
        ),
    )
    for idx, row in enumerate(sorted_rows, start=1):
        row["matrix_id_sorted_by_overhead"] = str(idx)
    sorted_output = args.output_csv.with_name(args.output_csv.stem + "_sorted_by_overhead.csv")
    write_csv(
        sorted_output,
        sorted_rows,
        ["matrix_id_sorted_by_overhead"] + FIELDS,
    )

    visible = sum(1 for row in rows if row["blocksmith_overhead_x"])
    print(f"Wrote {args.output_csv}")
    print(f"Wrote {sorted_output}")
    print(f"Rows with BlockSmith overhead: {visible}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
