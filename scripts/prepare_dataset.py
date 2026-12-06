#!/usr/bin/env python3
"""Selects evaluation patents into a JSONL file, from USPTO weekly grant full-text files or
from a Harvard USPTO Patent Dataset (HUPD) archive.

    python scripts/prepare_dataset.py data/ipg260106.zip --per-domain 3 --out data/patents.jsonl
    python scripts/prepare_dataset.py data/hupd/data/sample-jan-2016.tar.gz --out data/patents.jsonl

The weekly files ("Patent Grant Full Text Data, No Images") come from the USPTO bulk data
site. Each record keeps the summary and detailed description as the stand-in disclosure and
the first independent method claim, as section VII of the paper describes.
"""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claimopt.data import select, select_hupd  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("files", nargs="+", help="ipgYYMMDD.zip or .xml files, or one HUPD .tar.gz")
ap.add_argument("--per-domain", type=int, default=3)
ap.add_argument("--max-words", type=int, default=6000, help="truncate each disclosure")
ap.add_argument("--out", default="data/patents.jsonl")
args = ap.parse_args()

if args.files[0].endswith(".tar.gz"):
    records = select_hupd(args.files[0], args.per_domain, args.max_words)
else:
    records = select(args.files, args.per_domain, args.max_words)
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(r.to_json() + "\n" for r in records), encoding="utf-8")
counts = collections.Counter(r.domain for r in records)
print(f"{len(records)} patents written to {out}")
for domain, n in counts.items():
    print(f"  {domain}: {n}")
