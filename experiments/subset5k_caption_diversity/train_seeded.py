#!/usr/bin/env python3
"""Run the unmodified repository train.py with a runtime-overridden seed.

The upstream train.py currently calls set_seed(123) directly. This adapter
patches only the imported set_seed function at runtime, then executes the
original train.py unchanged. No source file in the repository is edited.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    forwarded = list(args.train_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if not forwarded:
        parser.error("Pass the original train.py arguments after --.")

    os.chdir(ROOT)
    from src import train_util

    original_set_seed = train_util.set_seed

    def fixed_seed(_requested_seed=123):
        print(
            "[seed-adapter] upstream requested seed {}; applying seed {}".format(
                _requested_seed, args.seed
            ),
            flush=True,
        )
        return original_set_seed(args.seed)

    train_util.set_seed = fixed_seed
    sys.argv = [str(ROOT / "train.py")] + forwarded
    runpy.run_path(str(ROOT / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
