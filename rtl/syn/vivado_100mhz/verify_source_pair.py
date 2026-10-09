#!/usr/bin/env python3
"""Reject synthesis comparisons that differ outside their declared RTL edits."""

import argparse
import hashlib
import json
from pathlib import Path


def source_files(root, scopes):
    files = {}
    for scope in scopes:
        directory = root / scope
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {".sv", ".svh", ".v", ".xdc"}:
                relative = path.relative_to(root).as_posix()
                files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def compare_sources(baseline, candidate, allowed, scopes):
    before = source_files(baseline, scopes)
    after = source_files(candidate, scopes)
    changed = sorted(name for name in before.keys() | after.keys()
                     if before.get(name) != after.get(name))
    unexpected = sorted(set(changed) - set(allowed))
    return {
        "passed": bool(before) and bool(after) and not unexpected,
        "baseline_files": before,
        "candidate_files": after,
        "changed_files": changed,
        "unexpected_changes": unexpected,
        "added_files": sorted(after.keys() - before.keys()),
        "removed_files": sorted(before.keys() - after.keys()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--scope", action="append", default=None,
                        help="Relative source directory; default: rtl")
    parser.add_argument("--allow", action="append", default=[],
                        help="Exact relative path permitted to differ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_sources(args.baseline, args.candidate, args.allow,
                             args.scope or ["rtl"])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in
                     ("passed", "changed_files", "unexpected_changes")}))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
