"""The score-guided refinement loop (section VI of the paper) and its trace."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import agents
from .llm import LLM
from .models import DKG, OBJECTIVES
from .orchestrator import Orchestrator
from .prompts import REFINE_SYSTEM, compile_prompt
from .scoring import ScoringAgent


@dataclass
class Config:
    max_iterations: int = 20
    epsilon: float = 1e-3          # convergence threshold on the utility, eq. (8)
    patience: int = 2              # consecutive iterations below epsilon before stopping
    compliance_interval: int = 10  # run the Compliance Agent every this many iterations
    focus: int = 2                 # objectives targeted per iteration


@dataclass
class Trace:
    dkg: DKG
    steps: list[dict] = field(default_factory=list)   # one per candidate claim, step 0 first
    calls: list[dict] = field(default_factory=list)   # every LLM call
    stopped: str = ""

    def best(self) -> dict:
        return max(self.steps, key=lambda s: s["scores"]["utility"])

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.json").write_text(json.dumps(
            {"stopped": self.stopped, "dkg": self.dkg.to_dict(), "steps": self.steps,
             "calls": self.calls}, indent=2), encoding="utf-8")
        (out / "final_claim.txt").write_text(self.best()["claim"] + "\n", encoding="utf-8")
        with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "utility", *OBJECTIVES])
            for s in self.steps:
                writer.writerow([s["iteration"], f"{s['scores']['utility']:.4f}",
                                 *[f"{s['scores'][k]:.4f}" for k in OBJECTIVES]])


def optimize(dkg: DKG, claim: str, llm: LLM, config: Config = Config(), log=None) -> Trace:
    """Refines `claim` until the utility converges or the iteration limit is reached.

    Each iteration scores the claim, computes the priority vector, compiles a refinement
    prompt and applies the model's edit. The returned trace keeps every candidate; its
    best() is the highest-utility claim seen, which need not be the last one.
    """
    scorer, orchestrator = ScoringAgent(dkg), Orchestrator(focus=config.focus)
    trace = Trace(dkg)
    claim = agents.clean_claim(claim)
    report = scorer.score(claim)
    constraints: list[str] = []
    quiet = 0

    def record(iteration, plan=None):
        step = {"iteration": iteration, "claim": claim, "scores": report.scores.to_dict(),
                "opv": plan.opv if plan else None,
                "directives": plan.directives if plan else None,
                "constraints": list(constraints)}
        trace.steps.append(step)
        if log:
            log(step)

    record(0)
    for iteration in range(1, config.max_iterations + 1):
        plan = orchestrator.plan(report.scores)
        prompt = compile_prompt(claim, plan, report, dkg, constraints)
        previous = report.scores.utility()
        claim = agents.clean_claim(llm.complete("refine", REFINE_SYSTEM, prompt))
        report = scorer.score(claim)
        if iteration % config.compliance_interval == 0:
            constraints = agents.compliance_check(claim, report, dkg, llm)
        record(iteration, plan)
        quiet = quiet + 1 if abs(report.scores.utility() - previous) < config.epsilon else 0
        if quiet >= config.patience:
            trace.stopped = "converged"
            break
    else:
        trace.stopped = "iteration limit"

    # Final compliance pass on the claim that will be returned.
    best = trace.best()
    best["final_compliance"] = agents.compliance_check(
        best["claim"], scorer.score(best["claim"]), dkg, llm)
    trace.calls = [c.to_dict() for c in llm.calls]
    return trace


def run(disclosure: str, llm: LLM, config: Config = Config(), dkg: DKG | None = None,
        claim: str | None = None, log=None) -> Trace:
    """Full pipeline from a disclosure: build the DKG, draft a first claim, then optimize."""
    dkg = dkg or agents.build_dkg(disclosure, llm)
    claim = claim or agents.draft_claim(disclosure, dkg, llm)
    return optimize(dkg, claim, llm, config, log)
