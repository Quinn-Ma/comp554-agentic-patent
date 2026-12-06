"""Batch evaluation over a patent set, and the tables and figure of section VII."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from . import agents
from .data import DOMAINS, PatentRecord
from .llm import LLM
from .models import OBJECTIVES
from .pipeline import Config, optimize


def run_record(record: PatentRecord, llm: LLM, config: Config, out_dir: Path) -> dict:
    """DKG (validated against the issued claim), first draft, then the refinement loop."""
    first_call = len(llm.calls)
    dkg, coverage = agents.build_validated_dkg(record.disclosure, record.method_claim, llm)
    claim = agents.draft_claim(record.disclosure, dkg, llm)
    setup_calls = [c.to_dict() for c in llm.calls[first_call:]]
    trace = optimize(dkg, claim, llm, config)
    trace.calls = [c.to_dict() for c in llm.calls[first_call:]]
    trace.save(out_dir)
    meta = {"number": record.number, "domain": record.domain, "cpc": record.cpc,
            "title": record.title, "coverage": coverage, "setup_calls": len(setup_calls),
            "disclosure_words": record.disclosure_words}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_runs(batch_dir: str | Path) -> list[dict]:
    """Every finished run in a batch directory: its meta data plus its trace."""
    runs = []
    for meta_path in sorted(Path(batch_dir).glob("*/meta.json")):
        run = json.loads(meta_path.read_text(encoding="utf-8"))
        run["trace"] = json.loads((meta_path.parent / "trace.json").read_text(encoding="utf-8"))
        runs.append(run)
    return runs


def _initial_final(run: dict) -> tuple[dict, dict]:
    steps = run["trace"]["steps"]
    return steps[0]["scores"], max(steps, key=lambda s: s["scores"]["utility"])["scores"]


def _sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def domain_table(runs: list[dict]) -> list[dict]:
    """Table I: utility before and after optimization, per technology domain."""
    rows = []
    for name, _ in DOMAINS:
        group = [_initial_final(r) for r in runs if r["domain"] == name]
        if not group:
            continue
        initial = [i["utility"] for i, _ in group]
        final = [f["utility"] for _, f in group]
        gains = [(f - i) / i * 100 for i, f in zip(initial, final)]
        rows.append({"domain": name, "patents": len(group),
                     "initial": statistics.mean(initial), "final": statistics.mean(final),
                     "improvement_pct": statistics.mean(gains), "final_sd": _sd(final)})
    return rows


def metric_table(runs: list[dict]) -> list[dict]:
    """Table II: each metric before and after optimization, over all patents."""
    rows = []
    for metric in OBJECTIVES:
        initial = [_initial_final(r)[0][metric] for r in runs]
        final = [_initial_final(r)[1][metric] for r in runs]
        start, end = statistics.mean(initial), statistics.mean(final)
        rows.append({"metric": metric, "initial": start, "final": end,
                     "change_pct": (end - start) / start * 100 if start else 0.0,
                     "final_sd": _sd(final)})
    return rows


def cost_table(runs: list[dict], price_in: float, price_out: float) -> dict:
    """Model calls, tokens, latency and an estimated price per patent ($ per million tokens)."""
    calls = [c for r in runs for c in r["trace"]["calls"]]
    refine = [c for c in calls if c["role"] == "refine"]
    tokens_in = sum(c["input_tokens"] for c in calls)
    tokens_out = sum(c["output_tokens"] for c in calls)
    n = max(len(runs), 1)
    return {
        "patents": len(runs),
        "calls_per_patent": len(calls) / n,
        "iterations_per_patent": statistics.mean(len(r["trace"]["steps"]) - 1 for r in runs) if runs else 0,
        "input_tokens_per_refine": statistics.mean(c["input_tokens"] for c in refine) if refine else 0,
        "output_tokens_per_refine": statistics.mean(c["output_tokens"] for c in refine) if refine else 0,
        "seconds_per_refine": statistics.mean(c["seconds"] for c in refine) if refine else 0,
        "cost_per_patent_usd": (tokens_in * price_in + tokens_out * price_out) / 1e6 / n,
    }


def convergence(runs: list[dict], iterations: int) -> dict[str, list[float]]:
    """Mean of each metric and the utility per iteration. A run that stopped early keeps
    its last value, so every iteration averages over all runs."""
    curves = {k: [] for k in ("utility", *OBJECTIVES)}
    for t in range(iterations + 1):
        for key in curves:
            values = []
            for r in runs:
                steps = r["trace"]["steps"]
                values.append(steps[min(t, len(steps) - 1)]["scores"][key])
            curves[key].append(statistics.mean(values) if values else 0.0)
    return curves
