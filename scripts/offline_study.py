#!/usr/bin/env python3
"""Offline study of the Scoring Agent on real patent applications, with extractive DKGs.

    python scripts/offline_study.py data/hupd_eligible.jsonl --out results/offline --workers 16

Pass 1 counts, for every candidate entity name, how many disclosures contain it. Pass 2
builds the extractive DKG of each disclosure, scores its as-filed method claim, and scores
five controlled edits of that claim, each meant to move one metric in a known direction.
No language model is called.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimopt.agents import claim_coverage  # noqa: E402
from claimopt.data import DOMAINS, load_jsonl  # noqa: E402
from claimopt.extract import candidates, extract  # noqa: E402
from claimopt.models import OBJECTIVES  # noqa: E402
from claimopt.scoring import ScoringAgent  # noqa: E402


def narrow(claim):
    """Closed transition: the first "comprising" becomes "consisting of". Breadth should fall."""
    if not re.search(r"\bcomprising\b", claim):
        return None
    return re.sub(r"\bcomprising\b", "consisting of", claim, count=1)


def drop_last(claim):
    """The last claim element is removed. Novelty preservation should not rise."""
    if claim.count(";") < 2:
        return None
    return claim[:claim.rindex(";")].rstrip() + "."


def break_antecedent(claim):
    """The first "a"/"an" after the transition becomes "the". Fidelity should fall."""
    m = re.search(r"\b(comprising|comprises|including|consisting of)\b", claim)
    if not m:
        return None
    body = claim[m.end():]
    if not re.search(r"\b(a|an)\s+", body):
        return None
    return claim[:m.end()] + re.sub(r"\b(a|an)\s+", "the ", body, count=1)


def add_result(claim):
    """A result clause without structure is appended. Abstraction risk should rise."""
    return claim.rstrip().rstrip(".") + ", thereby improving performance and reducing cost."


def merge(claim):
    """All elements are run together into one. Complexity should rise."""
    if ";" not in claim:
        return None
    return claim.replace(";", ",")


EDITS = {"narrow_transition": (narrow, "breadth", -1),
         "drop_last_element": (drop_last, "novelty", -1),
         "break_antecedent": (break_antecedent, "fidelity", -1),
         "add_result_clause": (add_result, "abstraction", +1),
         "merge_elements": (merge, "complexity", +1)}

_DF: Counter = Counter()
_DOCS = 0


def _init(df_path, docs):
    global _DF, _DOCS
    if df_path:
        with gzip.open(df_path, "rt", encoding="utf-8") as f:
            _DF = Counter(json.load(f))
    _DOCS = docs


def _names(line):
    record = json.loads(line)
    return list(candidates(record["disclosure"]))


def _study(line):
    record = json.loads(line)
    t0 = time.perf_counter()
    counts = candidates(record["disclosure"])
    x = extract(record["disclosure"], record.get("summary_words", 0), _DF, _DOCS, counts)
    t1 = time.perf_counter()
    agent = ScoringAgent(x.dkg)
    claim = record["method_claim"]
    base = agent.score(claim)
    t2 = time.perf_counter()
    edits = {}
    for name, (edit, _, _) in EDITS.items():
        edited = edit(claim)
        edits[name] = agent.score(edited).scores.to_dict() if edited else None
    coverage, _ = claim_coverage(x.dkg, claim)
    return {"number": record["number"], "domain": record["domain"], "cpc": record["cpc"],
            "claim_words": len(claim.split()), "disclosure_words": record["disclosure_words"],
            "entities": len(x.dkg.entities), "novel": len(x.dkg.novel_ids()),
            "relations": len(x.dkg.relations), "coverage": coverage,
            "elements": claim.count(";") + 1,
            "seconds_extract": t1 - t0, "seconds_score": t2 - t1,
            "scores": base.scores.to_dict(), "parts": base.parts, "edits": edits}


def summarize(rows):
    keys = ("utility", *OBJECTIVES)
    domains = []
    for name, _ in DOMAINS:
        group = [r for r in rows if r["domain"] == name]
        if group:
            domains.append({"domain": name, "patents": len(group),
                            **{k: statistics.mean(r["scores"][k] for r in group) for k in keys},
                            "utility_sd": statistics.stdev([r["scores"]["utility"] for r in group]) if len(group) > 1 else 0.0})
    overall = {k: statistics.mean(r["scores"][k] for r in rows) for k in keys}
    spread = {k: statistics.stdev(r["scores"][k] for r in rows) for k in keys}
    edits = []
    for name, (_, target, sign) in EDITS.items():
        pairs = [(r["scores"], r["edits"][name]) for r in rows if r["edits"][name]]
        delta = {k: [e[k] - b[k] for b, e in pairs] for k in keys}
        moved = [d * sign for d in delta[target]]
        others = [k for k in OBJECTIVES if k != target]
        edits.append({"edit": name, "target": target, "expected": "up" if sign > 0 else "down",
                      "applicable": len(pairs),
                      "share_expected": sum(m > 1e-9 for m in moved) / len(pairs),
                      "share_unchanged": sum(abs(m) <= 1e-9 for m in moved) / len(pairs),
                      "share_opposite": sum(m < -1e-9 for m in moved) / len(pairs),
                      "mean_delta": {k: statistics.mean(delta[k]) for k in keys},
                      "mean_abs_delta_others": statistics.mean(
                          abs(v) for k in others for v in delta[k])})
    meta = {k: statistics.median(r[k] for r in rows)
            for k in ("claim_words", "disclosure_words", "entities", "novel", "relations",
                      "coverage", "elements", "seconds_extract", "seconds_score")}
    meta["coverage_at_least_half"] = sum(r["coverage"] >= 0.5 for r in rows) / len(rows)
    return {"patents": len(rows), "overall": overall, "sd": spread, "domains": domains,
            "edits": edits, "medians": meta}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data")
    ap.add_argument("--out", default="results/offline")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--df", default="data/hupd_df.json.gz", help="document frequency cache")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    lines = [l for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    lines = lines[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df_path = Path(args.df)
    if not df_path.exists():
        t = time.perf_counter()
        df = Counter()
        with mp.Pool(args.workers) as pool:
            for names in pool.imap_unordered(_names, lines, chunksize=8):
                df.update(names)
        df = {k: v for k, v in df.items() if v >= 2}
        df_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(df_path, "wt", encoding="utf-8") as f:
            json.dump(df, f)
        print(f"pass 1: {len(lines)} disclosures, {len(df)} names in two or more, "
              f"{time.perf_counter() - t:.0f} s", flush=True)

    t = time.perf_counter()
    with mp.Pool(args.workers, initializer=_init, initargs=(str(df_path), len(lines))) as pool:
        rows = list(pool.imap(_study, lines, chunksize=8))
    print(f"pass 2: {len(rows)} patents, {time.perf_counter() - t:.0f} s", flush=True)

    with (out / "scores.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("patents", "overall", "medians")}, indent=2))
    for e in summary["edits"]:
        print(f"{e['edit']:18s} n={e['applicable']:4d} expected {e['share_expected']:.3f} "
              f"unchanged {e['share_unchanged']:.3f} opposite {e['share_opposite']:.3f} "
              f"d{e['target'][:5]} {e['mean_delta'][e['target']]:+.3f} "
              f"others {e['mean_abs_delta_others']:.3f} dU {e['mean_delta']['utility']:+.3f}")


if __name__ == "__main__":
    main()
