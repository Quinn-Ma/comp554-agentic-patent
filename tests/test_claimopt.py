"""Offline tests: scoring on the bundled examples, the orchestrator policy, and the loop
driven by a scripted model."""
import json
from pathlib import Path

import pytest

from claimopt import textproc as tp
from claimopt.agents import clean_claim, rule_checks
from claimopt.llm import ScriptedLLM
from claimopt.models import DKG, OBJECTIVES, Scores
from claimopt.orchestrator import Orchestrator
from claimopt.pipeline import Config, optimize, run
from claimopt.prompts import compile_prompt
from claimopt.scoring import ScoringAgent

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(example):
    read = lambda name: (EXAMPLES / example / name).read_text(encoding="utf-8")  # noqa: E731
    return DKG.load(EXAMPLES / example / "dkg.json"), read("claim_initial.txt"), read("claim_revised.txt")


def test_utility_matches_the_paper_table():
    # Table II initial scores average to the 0.79 reported in Table I.
    scores = Scores(breadth=0.64, novelty=0.93, detectability=0.88, fidelity=0.86,
                    abstraction=0.22, complexity=0.36)
    assert scores.utility() == pytest.approx(0.788, abs=1e-3)


def test_split_elements():
    preamble, elements = tp.split_elements("A widget comprising: a base; and a lid coupled to the base.")
    assert preamble == "A widget comprising:"
    assert elements == ["a base", "a lid coupled to the base"]


@pytest.mark.parametrize("example", ["chair", "teleop"])
def test_revised_claim_scores_better(example):
    dkg, initial, revised = load(example)
    agent = ScoringAgent(dkg)
    before, after = agent.score(initial).scores, agent.score(revised).scores
    assert after.utility() > before.utility() + 0.1
    assert after.novelty == 1.0 and after.fidelity == 1.0
    assert after.abstraction < before.abstraction
    assert all(0.0 <= getattr(s, k) <= 1.0 for s in (before, after) for k in OBJECTIVES)


def test_chair_findings():
    dkg, initial, _ = load("chair")
    diag = ScoringAgent(dkg).score(initial).diagnostics
    assert {"consisting of", "exactly", "only", "never"} <= set(diag["limiting_operators"])
    assert "translational movement" in diag["missing_novel_entities"]
    assert {"lumbar contact", "gas spring", "back rest"} <= set(diag["missing_antecedents"])
    assert diag["mixed_terminology"] == ["backrest: back rest, backrest"]


def test_abstract_method_claim_is_flagged():
    dkg, initial, revised = load("teleop")
    agent = ScoringAgent(dkg)
    assert agent.score(initial).scores.abstraction > 0.9      # verbs with no structure at all
    assert agent.score(revised).parts["structural_nouns"] >= 5


def test_entity_names_are_not_read_as_verbs():
    dkg, _, revised = load("teleop")
    verbs = ScoringAgent(dkg).score(revised).diagnostics["functional_verbs"]
    assert "frames" not in verbs and "estimating" in verbs


def test_orchestrator_targets_the_largest_gap():
    plan = Orchestrator(focus=2).plan(Scores(0.9, 0.9, 0.9, 0.9, 0.8, 0.1))
    assert sum(plan.opv.values()) == pytest.approx(1.0)
    assert plan.ranked()[0] == "abstraction"
    assert plan.directives["abstraction"] == "improve"
    assert list(plan.directives.values()).count("improve") == 2


def test_orchestrator_restores_a_regression_and_discounts_a_stall():
    orch = Orchestrator(focus=1)
    start = Scores(0.5, 0.9, 0.9, 0.9, 0.1, 0.1)
    assert orch.plan(start).directives["breadth"] == "improve"
    # Breadth was targeted and did not move, while novelty dropped.
    plan = orch.plan(Scores(0.5, 0.7, 0.9, 0.9, 0.1, 0.1))
    assert plan.directives["novelty"] == "restore"
    first = Orchestrator(focus=1).plan(start).opv["breadth"]
    assert plan.opv["breadth"] < first


def test_prompt_carries_findings_and_constraints():
    dkg, initial, _ = load("chair")
    report = ScoringAgent(dkg).score(initial)
    plan = Orchestrator().plan(report.scores)
    prompt = compile_prompt(initial, plan, report, dkg, ["Use a single period."])
    assert "CURRENT CLAIM" in prompt and "DISCLOSURE GRAPH" in prompt
    assert "Use a single period." in prompt
    assert "linkage (novelty-bearing" in prompt
    top = plan.ranked()[0]
    assert prompt.index("1. ") < prompt.index("PRESERVE")
    assert plan.directives[top] == "improve"


def test_clean_claim_and_rule_checks():
    dkg, initial, _ = load("chair")
    assert clean_claim("```\nClaim: 1. A chair comprising: a frame.\n```") == "A chair comprising: a frame."
    report = ScoringAgent(dkg).score(initial)
    found = rule_checks("a chair with a frame", report)
    assert any("single period" in f for f in found)
    assert any("transitional phrase" in f for f in found)
    assert any("lumbar contact" in f for f in found)


def scripted(revised, compliance=None):
    return ScriptedLLM({
        "refine": [revised],
        "compliance": [json.dumps({"deficiencies": compliance or []})],
    })


def test_loop_improves_then_converges():
    dkg, initial, revised = load("chair")
    llm = scripted(revised)
    trace = optimize(dkg, initial, llm, Config(max_iterations=10, patience=2))
    utilities = [s["scores"]["utility"] for s in trace.steps]
    assert utilities[1] > utilities[0]
    assert trace.stopped == "converged" and len(trace.steps) == 4   # 0, improve, then two flat
    assert trace.best()["claim"] == clean_claim(revised)
    assert trace.best()["final_compliance"] == []
    assert [c["role"] for c in trace.calls] == ["refine"] * 3 + ["compliance"]


def test_compliance_runs_on_schedule_and_feeds_the_next_prompt():
    dkg, initial, revised = load("chair")
    llm = scripted(revised, [{"issue": "Term unclear.", "instruction": "Define the linkage."}])
    trace = optimize(dkg, initial, llm, Config(max_iterations=4, patience=99, compliance_interval=2))
    assert trace.stopped == "iteration limit"
    assert trace.steps[2]["constraints"] == ["Term unclear. Define the linkage."]
    refine_prompts = [p for role, p in llm.prompts if role == "refine"]
    assert "COMPLIANCE CONSTRAINTS" not in refine_prompts[1]
    assert "Define the linkage." in refine_prompts[2]


def test_run_builds_the_graph_and_first_draft(tmp_path):
    dkg, initial, revised = load("chair")
    llm = scripted(revised)
    llm.replies["dkg"] = [json.dumps(dkg.to_dict())]
    llm.replies["draft"] = [initial]
    trace = run("disclosure text", llm, Config(max_iterations=3))
    assert [c["role"] for c in trace.calls][:2] == ["dkg", "draft"]
    trace.save(tmp_path)
    rows = (tmp_path / "scores.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("iteration,utility,breadth") and len(rows) == len(trace.steps) + 1
    assert json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))["stopped"]
