#!/usr/bin/env python3
"""Runs the pipeline on every patent of a JSONL file; finished patents are skipped.

    python scripts/run_batch.py --data data/patents.jsonl --out runs/batch --max-iters 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claimopt.data import load_jsonl  # noqa: E402
from claimopt.evaluate import run_record  # noqa: E402
from claimopt.llm import AnthropicLLM  # noqa: E402
from claimopt.pipeline import Config  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="claude-opus-5-5")
ap.add_argument("--effort", default="medium")
ap.add_argument("--max-iters", type=int, default=20)
ap.add_argument("--limit", type=int, help="only the first N patents")
args = ap.parse_args()

records = load_jsonl(args.data)[:args.limit]
llm = AnthropicLLM(model=args.model, effort=args.effort)
config = Config(max_iterations=args.max_iters)
for i, record in enumerate(records, 1):
    out_dir = Path(args.out) / record.number
    if (out_dir / "meta.json").exists():
        continue
    meta = run_record(record, llm, config, out_dir)
    print(f"[{i}/{len(records)}] {record.number} {record.domain}: coverage "
          f"{meta['coverage']:.2f}, {len(llm.calls)} calls so far", flush=True)
