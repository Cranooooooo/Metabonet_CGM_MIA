#!/usr/bin/env python3
"""Check that regenerated files match the committed ones, number by number.

    python scripts/compare_outputs.py [--rtol 1e-9] PATH [PATH ...]

For every tracked file under the given paths that differs from HEAD, the committed and
the regenerated text are split into numbers and everything else. Non-numeric text must
match exactly; numbers must agree to a relative tolerance (default 1e-9). Byte equality
is too strict for this purpose: the last digit of a float can change with the CPU, the
BLAS build or how many digits a writer prints, without any result changing.
Exit status 0 when everything agrees, 1 otherwise.
"""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys

NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def changed(paths):
    out = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", *paths], capture_output=True, text=True, check=True)
    return [p for p in out.stdout.split() if p]


def split(text):
    nums = [float(m) for m in NUM.findall(text)]
    return nums, NUM.sub("#", text)


def compare(path, rtol, atol=1e-12):
    old = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, text=True).stdout
    try:
        new = open(path, encoding="utf-8").read()
    except FileNotFoundError:
        return f"{path}: missing after regeneration"
    (a, ta), (b, tb) = split(old), split(new)
    if ta != tb:
        for i, (x, y) in enumerate(zip(ta.splitlines(), tb.splitlines())):
            if x != y:
                return f"{path}: text differs at line {i + 1}:\n    - {x[:160]}\n    + {y[:160]}"
        return f"{path}: text differs (line count {len(ta.splitlines())} -> {len(tb.splitlines())})"
    worst = 0.0
    for x, y in zip(a, b):
        if not math.isclose(x, y, rel_tol=rtol, abs_tol=atol):
            return f"{path}: number differs: {x!r} -> {y!r}"
        if x != y:
            worst = max(worst, abs(x - y) / max(abs(x), abs(y)))
    print(f"  ok  {path}  ({len(a)} numbers, max relative difference {worst:.1e})")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    files = changed(args.paths)
    if not files:
        print("every regenerated file is byte-identical to the committed version")
        return 0
    bad = [r for r in (compare(f, args.rtol) for f in files) if r]
    for r in bad:
        print("FAIL", r)
    print(f"{len(files) - len(bad)}/{len(files)} changed files agree within rtol={args.rtol:g}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
