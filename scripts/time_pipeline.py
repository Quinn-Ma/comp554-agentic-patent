#!/usr/bin/env python3
"""Time of the deterministic parts of one refinement iteration, and the size of every
prompt the pipeline would send, on the evaluation patents (extractive DKGs, no model).

    python scripts/time_pipeline.py data/patents.jsonl --out results/timing.json

One process, warm caches; each time is the median of repeated runs. Prompt sizes are in
characters; the report converts them to tokens.
"""
import argparse
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claimopt import prompts  # noqa: E402
from claimopt.data import load_jsonl  # noqa: E402
from claimopt.extract import candidates, extract  # noqa: E402
from claimopt.orchestrator import Orchestrator  # noqa: E402
from claimopt.scoring import ScoringAgent  # noqa: E402


def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("data")
ap.add_argument("--df", default="data/hupd_df.json.gz")
ap.add_argument("--documents", type=int, default=3265, help="disclosures behind the df table")
ap.add_argument("--out", default="results/timing.json")
args = ap.parse_args()

with gzip.open(args.df, "rt", encoding="utf-8") as f:
    df = Counter(json.load(f))
records = load_jsonl(args.data)
candidates(records[0].disclosure)          # load the tagger and WordNet before timing
rows = []
for r in records:
    t_cand = median_time(lambda: candidates(r.disclosure), 3)
    counts = candidates(r.disclosure)
    x = extract(r.disclosure, r.summary_words, df, args.documents, counts)
    t_extract = median_time(lambda: extract(r.disclosure, r.summary_words, df, args.documents, counts), 3)
    agent = ScoringAgent(x.dkg)
    t_init = median_time(lambda: ScoringAgent(x.dkg), 20)
    t_score = median_time(lambda: agent.score(r.method_claim), 20)
    report = agent.score(r.method_claim)

    def plan_and_compile():
        plan = Orchestrator().plan(report.scores)
        return prompts.compile_prompt(r.method_claim, plan, report, x.dkg, [])

    t_plan = median_time(plan_and_compile, 200)
    refine = len(prompts.REFINE_SYSTEM) + len(plan_and_compile())
    schema = len(json.dumps(prompts.DKG_SCHEMA))
    dkg_prompt = len(prompts.DKG_SYSTEM) + schema + len("INVENTION DISCLOSURE\n" + r.disclosure)
    draft = len(prompts.DRAFT_SYSTEM) + len(r.disclosure) + len(prompts.describe_graph(x.dkg)) + 50
    compliance = (len(prompts.COMPLIANCE_SYSTEM) + len(json.dumps(prompts.COMPLIANCE_SCHEMA))
                  + len(r.method_claim) + len(prompts.describe_graph(x.dkg)) + 40)
    dkg_json = len(json.dumps(x.dkg.to_dict()))
    rows.append({"number": r.number, "domain": r.domain, "claim_words": len(r.method_claim.split()),
                 "claim_chars": len(r.method_claim), "disclosure_words": len(r.disclosure.split()),
                 "entities": len(x.dkg.entities), "relations": len(x.dkg.relations),
                 "ms_candidates": t_cand * 1e3, "ms_extract": t_extract * 1e3,
                 "ms_scorer_init": t_init * 1e3, "ms_score": t_score * 1e3,
                 "ms_plan_compile": t_plan * 1e3,
                 "chars_refine_prompt": refine, "chars_dkg_prompt": dkg_prompt,
                 "chars_draft_prompt": draft, "chars_compliance_prompt": compliance,
                 "chars_dkg_json": dkg_json, "chars_graph_text": len(prompts.describe_graph(x.dkg))})
    print(f"{r.number} {r.domain[:14]:14s} words {rows[-1]['claim_words']:3d} "
          f"score {t_score * 1e3:6.2f} ms plan+compile {t_plan * 1e3:5.2f} ms refine {refine} chars",
          flush=True)

keys = [k for k in rows[0] if k.startswith(("ms_", "chars_", "claim_", "entities", "relations"))]
summary = {k: {"median": statistics.median(r[k] for r in rows), "min": min(r[k] for r in rows),
               "max": max(r[k] for r in rows)} for k in keys}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
