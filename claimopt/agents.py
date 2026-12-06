"""The LLM-backed agents around the loop: DKG constructor, first draft, Compliance Agent."""
from __future__ import annotations

import json
import re

from . import prompts
from .llm import LLM
from .models import DKG
from .scoring import Report


def clean_claim(text: str) -> str:
    """Strips what a model may wrap around a claim: code fences, a label, a claim number."""
    text = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())
    text = re.sub(r"^(revised claim|claim)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\d+\.\s+", "", text)
    return " ".join(text.split())


def build_dkg(disclosure: str, llm: LLM, feedback: str = "") -> DKG:
    """DKG constructor. The paper builds the graph with dependency parsing, NER and OpenIE;
    here the model extracts it in one structured call."""
    prompt = f"INVENTION DISCLOSURE\n{disclosure.strip()}"
    if feedback:
        prompt += f"\n\nNOTE ON A PREVIOUS EXTRACTION\n{feedback}"
    reply = llm.complete("dkg", prompts.DKG_SYSTEM, prompt, schema=prompts.DKG_SCHEMA)
    return DKG.from_dict(json.loads(reply))


def claim_coverage(dkg: DKG, reference_claim: str) -> tuple[float, list[str]]:
    """Share of the DKG entities a reference claim recites that the novelty subgraph holds,
    and the names of the recited entities it misses."""
    from .scoring import ScoringAgent
    recited = {entity_id for _, _, entity_id, _ in ScoringAgent(dkg).find(reference_claim)}
    missed = sorted(dkg.entity(i).name for i in recited - dkg.novel_ids())
    return (len(recited & dkg.novel_ids()) / len(recited) if recited else 0.0), missed


def build_validated_dkg(disclosure: str, reference_claim: str, llm: LLM,
                        threshold: float = 0.5, attempts: int = 2) -> tuple[DKG, float]:
    """Builds the DKG and checks it against the issued claim, as in section VII of the paper:
    when too few of the claim's entities are novelty-bearing, the graph is extracted again.
    Returns the graph with the best coverage and that coverage."""
    dkg = build_dkg(disclosure, llm)
    coverage, missed = claim_coverage(dkg, reference_claim)
    for _ in range(attempts - 1):
        if coverage >= threshold:
            break
        feedback = ("The previous extraction marked too little of the core invention as "
                    "novelty-bearing. Reconsider whether these features belong to the "
                    f"inventive contribution: {', '.join(missed) or 'none were recognised'}.")
        retry = build_dkg(disclosure, llm, feedback)
        retry_coverage, retry_missed = claim_coverage(retry, reference_claim)
        if retry_coverage > coverage:
            dkg, coverage, missed = retry, retry_coverage, retry_missed
    return dkg, coverage


def draft_claim(disclosure: str, dkg: DKG, llm: LLM) -> str:
    """First candidate claim, generated from the novelty-bearing subgraph."""
    prompt = (f"INVENTION DISCLOSURE\n{disclosure.strip()}\n\n"
              f"DISCLOSURE GRAPH\n{prompts.describe_graph(dkg)}")
    return clean_claim(llm.complete("draft", prompts.DRAFT_SYSTEM, prompt))


def rule_checks(claim: str, report: Report) -> list[str]:
    """Compliance findings that need no model: claim form and antecedent basis."""
    found = []
    body = claim.strip()
    if not body.endswith(".") or "." in re.sub(r"\d\.\d", "", body[:-1]):
        found.append("Write the claim as one sentence with a single period at the end.")
    if not re.match(r"(A|An)\s", body):
        found.append("Begin the claim with \"A\" or \"An\" and the claimed subject matter.")
    if not re.search(r"\b(comprising|comprises|consisting of|including)\b", body):
        found.append("Add a transitional phrase such as \"comprising\" after the preamble.")
    if re.search(r"\bmeans for\b", body, flags=re.IGNORECASE):
        found.append("\"means for\" invokes 35 U.S.C. 112(f); name the structure unless "
                     "means-plus-function treatment is intended.")
    found += [f"Give \"the {phrase}\" an antecedent or introduce it with \"a\"/\"an\"."
              for phrase in report.diagnostics["missing_antecedents"]]
    return found


def compliance_check(claim: str, report: Report, dkg: DKG, llm: LLM) -> list[str]:
    """Compliance Agent: rule checks plus a model review; returns refinement constraints."""
    prompt = f"CLAIM\n{claim.strip()}\n\nDISCLOSURE GRAPH\n{prompts.describe_graph(dkg)}"
    reply = llm.complete("compliance", prompts.COMPLIANCE_SYSTEM, prompt,
                         schema=prompts.COMPLIANCE_SCHEMA)
    reviewed = [f"{d['issue']} {d['instruction']}".strip()
                for d in json.loads(reply)["deficiencies"]]
    return rule_checks(claim, report) + reviewed
