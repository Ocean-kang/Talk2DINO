#!/usr/bin/env python3
"""Select a fixed, reproducible sample from the shared held-out validation IDs."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-ids", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--image-ids", default="", help="Optional comma-separated explicit IDs.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    val_ids = [int(x) for x in json.loads(Path(args.val_ids).read_text(encoding="utf-8"))]
    if len(val_ids) != len(set(val_ids)):
        raise ValueError("val_ids.json contains duplicates.")

    output = Path(args.output)
    if output.is_file() and not args.force:
        old = json.loads(output.read_text(encoding="utf-8"))
        ids = [int(x) for x in old.get("image_ids", [])]
        if len(ids) == args.sample_size and set(ids).issubset(set(val_ids)):
            print("[manifest] reusing existing fixed manifest:", output)
            print("[manifest] {} image IDs".format(len(ids)))
            return
        raise RuntimeError(
            "Existing manifest does not match requested size/validation IDs. "
            "Use --force to replace it."
        )

    if args.image_ids.strip():
        selected = [int(x.strip()) for x in args.image_ids.split(",") if x.strip()]
        if len(selected) != len(set(selected)):
            raise ValueError("--image-ids contains duplicates.")
        missing = set(selected) - set(val_ids)
        if missing:
            raise ValueError("Explicit IDs are not in validation split: {}".format(sorted(missing)))
    else:
        if args.sample_size <= 0 or args.sample_size > len(val_ids):
            raise ValueError("--sample-size must be in [1, number of validation IDs].")
        shuffled = sorted(val_ids)
        random.Random(args.seed).shuffle(shuffled)
        selected = shuffled[: args.sample_size]

    payload = {
        "split": "validation",
        "source_val_ids": str(Path(args.val_ids).resolve()),
        "sample_seed": args.seed,
        "sample_size": len(selected),
        "image_ids": selected,
        "note": "The same image IDs are used for every trained weight and every caption arm.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[manifest] saved {} IDs -> {}".format(len(selected), output))


if __name__ == "__main__":
    main()
