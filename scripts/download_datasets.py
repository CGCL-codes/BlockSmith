#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "matrices_manifest.csv"
DEFAULT_MATRIX_ROOT = REPO_ROOT / "datasets"
DEFAULT_ARCHIVE_ROOT = REPO_ROOT / "downloads" / "suitesparse"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def matrix_rows(
    rows: Iterable[dict[str, str]],
    names: set[str],
    limit: int | None,
) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for row in rows:
        if names and row["matrix_name"].lower() not in names:
            continue
        result.append(row)
        if limit is not None and len(result) >= limit:
            break
    return result


def download_file(url: str, dest: Path, retries: int, timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, part.open("wb") as f:
                shutil.copyfileobj(response, f)
            part.replace(dest)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(2 * attempt, 10))


def safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in tar.getmembers():
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"Unsafe archive member: {member.name}")
        members.append(member)
    return members


def extract_matrix(archive: Path, matrix_name: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        candidates = []
        for member in safe_members(tar):
            if not member.isfile() or not member.name.lower().endswith(".mtx"):
                continue
            candidates.append(member)

        if not candidates:
            raise RuntimeError(f"No .mtx file found in {archive}")

        exact_name = f"{matrix_name}.mtx".lower()
        member = next(
            (m for m in candidates if Path(m.name).name.lower() == exact_name),
            candidates[0],
        )
        src = tar.extractfile(member)
        if src is None:
            raise RuntimeError(f"Could not extract {member.name} from {archive}")
        with src, target.open("wb") as out:
            shutil.copyfileobj(src, out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the BlockSmith benchmark matrices from SuiteSparse."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--matrix", action="append", default=[], help="Download only this matrix name. May be repeated.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Redownload and re-extract existing matrices.")
    parser.add_argument("--keep-archives", action="store_true", help="Keep downloaded tar.gz files.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    names = {name.lower() for name in args.matrix}
    jobs = matrix_rows(rows, names, args.limit)
    if not jobs:
        print("No matrices selected.", file=sys.stderr)
        return 1

    print(f"Downloading {len(jobs)} matrices from {args.manifest}")
    for idx, row in enumerate(jobs, start=1):
        name = row["matrix_name"]
        url = row["url"]
        archive = args.archive_root / row["archive"]
        target = args.matrix_root / name / f"{name}.mtx"

        if args.dry_run:
            print(f"[{idx}/{len(jobs)}] {name}: {url} -> {target}")
            continue

        if target.is_file() and not args.force:
            print(f"[{idx}/{len(jobs)}] {name}: exists")
            continue

        if not archive.is_file() or args.force:
            print(f"[{idx}/{len(jobs)}] {name}: downloading")
            download_file(url, archive, args.retries, args.timeout)
        else:
            print(f"[{idx}/{len(jobs)}] {name}: using cached archive")

        extract_matrix(archive, name, target)
        if not args.keep_archives:
            archive.unlink(missing_ok=True)
        print(f"[{idx}/{len(jobs)}] {name}: ready at {target}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
