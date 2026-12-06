"""Prompts: the fixed agent instructions and the Optimization Prompt Compiler."""
from __future__ import annotations

from .models import DKG, ENTITY_TYPES, OBSERVABILITY, RELATION_KINDS
from .orchestrator import Plan
from .scoring import Report

REFINE_SYSTEM = (
    "You help a patent practitioner refine one independent patent claim. You are given the "
    "current claim, a ranked list of refinement directives computed from quantitative "
    "metrics, and the knowledge graph of the invention disclosure. Make targeted edits to "
    "the current claim; do not redraft it from scratch, and leave alone whatever the "
    "directives do not touch. Every feature you recite must be supported by the disclosure "
    "graph. The claim is one sentence that ends with a period. Reply with the revised claim "
    "text only."
)

DRAFT_SYSTEM = (
    "You help a patent practitioner draft a first candidate independent claim from an "
    "invention disclosure and its knowledge graph. Build the claim from the entities and "
    "relationships marked as novelty-bearing, adding only the other entities needed to make "
    "the claim complete. The claim is one sentence that ends with a period. Reply with the "
    "claim text only."
)

DKG_SYSTEM = (
    "You extract a Disclosure Knowledge Graph from an invention disclosure for use in patent "
    "claim drafting. Entities are the technical things the disclosure names: components, "
    "operations, signals, data, parameters and technical effects. Give each entity a short "
    "lower-case noun-phrase name as a claim would recite it, and list other wordings the "
    "disclosure uses for it as aliases. Relations are the labelled links between entities. "
    "Mark an entity as novel when it is part of what the disclosure presents as new over "
    "what was known; context that known systems share is not novel. For observability, "
    "judge how readily a third party could verify the feature in a competing product: "
    "external structure, interfaces, standard protocols and user-visible behaviour are easy "
    "to observe, internal logic and firmware are not."
)

COMPLIANCE_SYSTEM = (
    "You review one independent patent claim against USPTO drafting requirements, as a "
    "check before a practitioner reads it. Report only real deficiencies in these areas: "
    "definiteness under 35 U.S.C. 112(b), including unclear or relative terms; antecedent "
    "basis (MPEP 2173.05(e)); claim form, one sentence ending in a period (MPEP 608.01(m)); "
    "unintended means-plus-function language under 35 U.S.C. 112(f); written-description "
    "support, meaning features the disclosure graph does not contain; and wording that "
    "claims a result or an abstract idea without the structure or steps that achieve it "
    "(35 U.S.C. 101). For each deficiency give the issue and a one-sentence instruction "
    "that would fix it. An empty list is the right answer for a clean claim."
)

DKG_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "name": {"type": "string"},
                "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                "observability": {"type": "string", "enum": list(OBSERVABILITY)},
                "novel": {"type": "boolean"},
                "aliases": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["id", "name", "type", "observability", "novel", "aliases"],
            "additionalProperties": False}},
        "relations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "label": {"type": "string"},
                "target": {"type": "string"},
                "kind": {"type": "string", "enum": list(RELATION_KINDS)},
            },
            "required": ["source", "label", "target", "kind"],
            "additionalProperties": False}},
    },
    "required": ["entities", "relations"],
    "additionalProperties": False,
}

COMPLIANCE_SCHEMA = {
    "type": "object",
    "properties": {"deficiencies": {"type": "array", "items": {
        "type": "object",
        "properties": {"issue": {"type": "string"}, "instruction": {"type": "string"}},
        "required": ["issue", "instruction"],
        "additionalProperties": False}}},
    "required": ["deficiencies"],
    "additionalProperties": False,
}

LABELS = {"breadth": "Breadth", "novelty": "Novelty preservation",
          "detectability": "Commercial detectability", "fidelity": "Formulation fidelity",
          "abstraction": "Abstraction risk", "complexity": "Claim complexity"}


def describe_graph(dkg: DKG) -> str:
    """The DKG as plain text for a prompt."""
    lines = ["Entities:"]
    for e in dkg.entities:
        aliases = f"; also called {', '.join(e.aliases)}" if e.aliases else ""
        novel = "novelty-bearing, " if e.novel else ""
        lines.append(f"- {e.name} ({novel}{e.type}, {e.observability.replace('_', ' ')}{aliases})")
    lines.append("Relationships:")
    lines += [f"- {dkg.entity(r.source).name} {r.label} {dkg.entity(r.target).name}"
              for r in dkg.relations]
    return "\n".join(lines)


def _listed(items: list[str]) -> str:
    return "; ".join(items)


def _instruction(objective: str, diag: dict[str, list]) -> str:
    """What to change for one objective, with the scoring agent's findings filled in."""
    if objective == "breadth":
        text = ("Widen the scope wherever the disclosure supports it. Prefer open wording "
                "such as \"comprising\", \"one or more\" and \"configured to\".")
        if diag["limiting_operators"]:
            text += f" Replace or drop these limiting terms: {_listed(diag['limiting_operators'])}."
        if diag["vague_terms"]:
            text += (f" These terms are too general to have a boundary; name the disclosed "
                     f"feature instead: {_listed(diag['vague_terms'])}.")
        return text
    if objective == "novelty":
        text = "Keep every novelty-bearing feature and the relationships between them."
        if diag["missing_novel_entities"]:
            text += f" Missing features: {_listed(diag['missing_novel_entities'])}."
        if diag["missing_novel_relations"]:
            text += (" Relationships not yet stated in a single element: "
                     f"{_listed(diag['missing_novel_relations'])}.")
        return text
    if objective == "detectability":
        text = "Express the invention through features a third party can observe in a product."
        if diag["low_observability_entities"]:
            text += (" Internal features now recited, to rephrase by their observable effect "
                     f"where possible: {_listed(diag['low_observability_entities'])}.")
        if diag["unused_observable_entities"]:
            text += (" Observable disclosed features not yet recited, to use only if the claim "
                     f"needs them: {_listed(diag['unused_observable_entities'])}.")
        return text
    if objective == "fidelity":
        text = ("Correct the drafting form: introduce each element with \"a\" or \"an\" before "
                "referring to it with \"the\", use one name per element, and state structure "
                "before the wherein clauses that limit it.")
        if diag["missing_antecedents"]:
            text += f" No antecedent for: {_listed(diag['missing_antecedents'])}."
        if diag["mixed_terminology"]:
            text += f" Mixed names: {_listed(diag['mixed_terminology'])}."
        return text
    if objective == "abstraction":
        text = ("Lower the abstraction risk: tie each functional step to the disclosed "
                "structure that performs it, and state how a result is achieved.")
        if diag["functional_verbs"]:
            text += f" Functional verbs now in the claim: {_listed(diag['functional_verbs'])}."
        return text
    text = "Simplify the wording: shorten long elements and avoid stacked dependent clauses."
    if diag["longest_element"]:
        text += f" Longest element: \"{diag['longest_element'][0]}\"."
    return text


def compile_prompt(claim: str, plan: Plan, report: Report, dkg: DKG,
                   constraints: list[str]) -> str:
    """Optimization Prompt Compiler: ranked directives plus the context the model needs."""
    good = report.scores.goodness()
    act, keep = [], []
    for objective in plan.ranked():
        directive = plan.directives[objective]
        if directive == "preserve":
            keep.append(f"- {LABELS[objective]}")
            continue
        lead = "The last edit made this worse; undo the loss. " if directive == "restore" else ""
        act.append(f"{len(act) + 1}. {LABELS[objective]} (priority {plan.opv[objective]:.2f}, "
                   f"now {good[objective]:.2f} of 1.00). {lead}"
                   f"{_instruction(objective, report.diagnostics)}")
    sections = ["CURRENT CLAIM", claim.strip(), "",
                "DIRECTIVES, highest priority first", *act]
    if keep:
        sections += ["", "PRESERVE: do not make these worse", *keep]
    if constraints:
        sections += ["", "COMPLIANCE CONSTRAINTS from the last compliance check",
                     *[f"- {c}" for c in constraints]]
    sections += ["", "DISCLOSURE GRAPH", describe_graph(dkg)]
    return "\n".join(sections)
