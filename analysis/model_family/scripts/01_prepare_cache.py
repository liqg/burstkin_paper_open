#!/usr/bin/env python3
"""Prepare the /tmp training cache for NASC-seq2 and E14.

Only system ``/tmp`` is written; the processed denoising objects on NFS are
read-only inputs.  Run once before the arm fits so concurrent jobs do not
rebuild the same layers.
"""
from __future__ import annotations

import argparse

import common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(common.DATASETS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for name in args.datasets:
        common.make_cache(name, force=args.force)


if __name__ == "__main__":
    main()
