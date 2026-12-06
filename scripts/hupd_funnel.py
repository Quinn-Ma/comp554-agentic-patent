#!/usr/bin/env python3
"""Counts how many applications of a HUPD archive survive each selection rule, and writes
every application that survives all of them to a JSONL file.

    python scripts/hupd_funnel.py data/hupd/data/sample-jan-2016.tar.gz --out results/funnel.json --eligible data/hupd_eligible.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claimopt.data import DOMAINS, domain_of, iter_hupd, parse_hupd  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("archive")
ap.add_argument("--out", required=True, help="JSON file for the counts")
ap.add_argument("--eligible", required=True, help="JSONL file for the eligible applications")
args = ap.parse_args()

steps = Counter()
decisions = Counter()
in_domain = Counter()
eligible = Counter()
Path(args.eligible).parent.mkdir(parents=True, exist_ok=True)
with open(args.eligible, "w", encoding="utf-8") as out:
    for doc in iter_hupd(args.archive):
        steps["applications"] += 1
        decisions[doc.get("decision") or "missing"] += 1
        if doc.get("decision") != "ACCEPTED" or not doc.get("patent_number"):
            continue
        steps["granted"] += 1
        domain = domain_of(doc.get("main_cpc_label") or "")
        if not domain:
            continue
        steps["in_domain"] += 1
        in_domain[domain] += 1
        if not ((doc.get("summary") or "").strip() and (doc.get("full_description") or "").strip()):
            continue
        steps["with_summary_and_description"] += 1
        record = parse_hupd(doc)
        if record is None:
            continue
        steps["with_independent_method_claim"] += 1
        eligible[domain] += 1
        out.write(record.to_json() + "\n")
        if steps["applications"] % 5000 == 0:
            print(dict(steps), flush=True)

result = {"steps": dict(steps), "decisions": dict(decisions),
          "in_domain": {name: in_domain[name] for name, _ in DOMAINS},
          "eligible": {name: eligible[name] for name, _ in DOMAINS}}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
