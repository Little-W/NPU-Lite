#!/usr/bin/env python3
"""Validate repository-relative Verilator file lists without elaboration."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def check_file(path: Path, root: Path, visited: set[Path]) -> list[str]:
    path = path.resolve()
    if path in visited:
        return []
    visited.add(path)
    errors: list[str] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("+incdir+"):
            candidate = root / line[len("+incdir+") :]
            if not candidate.is_dir():
                errors.append(f"{path}:{number}: missing include directory {candidate}")
            continue
        if line.startswith("-f "):
            nested = root / line[3:].strip()
            if not nested.is_file():
                errors.append(f"{path}:{number}: missing nested file list {nested}")
            else:
                errors.extend(check_file(nested, root, visited))
            continue
        if line.startswith("-") or line.startswith("+"):
            errors.append(f"{path}:{number}: unsupported option {line}")
            continue
        candidate = root / line
        if not candidate.is_file():
            errors.append(f"{path}:{number}: missing source {candidate}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("filelists", nargs="+", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []
    for filelist in args.filelists:
        path = filelist if filelist.is_absolute() else root / filelist
        if not path.is_file():
            errors.append(f"missing file list {path}")
            continue
        errors.extend(check_file(path, root, set()))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"validated {len(args.filelists)} file list(s) from {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
