#!/usr/bin/env python3
"""Tiny adapters to existing experiment scripts; no upstream file edits."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'experiments/subset5k_caption_diversity'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('raw_prepare','train'))
    p.add_argument('--runtime', type=Path)
    a, forwarded = p.parse_known_args()
    if forwarded and forwarded[0] == '--':
        forwarded = forwarded[1:]
    if a.action == 'raw_prepare':
        import prepare as old_prepare  # OLD inserted ahead of this experiment
        if Path(old_prepare.__file__).resolve().parent != OLD:
            raise RuntimeError('Incorrect prepare module')
        old_prepare.ARMS = ('raw',)
        sys.argv = [str(OLD/'prepare.py'), *forwarded]
        old_prepare.main()
    else:
        import train_seeded
        if not a.runtime or not (a.runtime/'train.py').is_file():
            p.error('--runtime is required for train')
        # Existing adapter chdirs to ROOT; point it at the isolated output runtime.
        train_seeded.ROOT = a.runtime.resolve()
        sys.argv = [str(OLD/'train_seeded.py'), *forwarded]
        train_seeded.main()


if __name__ == '__main__':
    main()
