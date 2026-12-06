"""Scoring Agent: computes the six formulation metrics of a candidate claim against its DKG.

Every metric is deterministic. Section V of the paper describes the metrics but not the
parsers or constants behind them, so the formulas below are this project's reading of it;
README.md lists each choice.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import textproc as tp
from .models import DKG, OBSERVABILITY, Scores

ABSTRACTION_SCALE = 0.5   # kappa in eq. (6)


@dataclass
class Report:
    scores: Scores
    parts: dict[str, float] = field(default_factory=dict)       # sub-scores, for inspection
    diagnostics: dict[str, list] = field(default_factory=dict)  # findings for the prompt compiler


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


class ScoringAgent:
    def __init__(self, dkg: DKG):
        self.dkg = dkg
        forms = [(form, e.id) for e in dkg.entities for form in e.forms()]
        # Longest forms first, so "seat frame" is not read as a mention of "seat".
        self._forms = [(re.compile(r"\b" + r"\s+".join(map(re.escape, form.split()))
                                   + r"(?:e?s)?\b"), form, entity_id)
                       for form, entity_id in sorted(forms, key=lambda f: len(f[0]), reverse=True)]
        self._components = {e.id for e in dkg.entities if e.type == "component"}

    def find(self, text: str) -> list[tuple[int, int, str, str]]:
        """Non-overlapping entity mentions as (start, end, entity id, surface form)."""
        low, taken, found = text.lower(), [], []
        for pattern, form, entity_id in self._forms:
            for m in pattern.finditer(low):
                if all(m.end() <= s or m.start() >= e for s, e in taken):
                    taken.append(m.span())
                    found.append((m.start(), m.end(), entity_id, form))
        return found

    def _parse(self, text: str) -> tuple[tp.Parsed, dict[str, set[str]]]:
        found = self.find(text)
        mentioned: dict[str, set[str]] = {}
        for _, _, entity_id, form in found:
            mentioned.setdefault(entity_id, set()).add(form)
        spans = [(s, e, entity_id in self._components) for s, e, entity_id, _ in found]
        return tp.parse(text, spans), mentioned

    def score(self, claim: str) -> Report:
        preamble, elements = tp.split_elements(claim)
        segments = [preamble] + elements if preamble else elements
        parsed, seg_mentions = map(list, zip(*(self._parse(s) for s in segments)))
        mentioned: dict[str, set[str]] = {}
        for found in seg_mentions:
            for entity_id, forms in found.items():
                mentioned.setdefault(entity_id, set()).update(forms)
        phrases = [(i, np) for i, p in enumerate(parsed) for np in p.phrases]
        name = lambda entity_id: self.dkg.entity(entity_id).name  # noqa: E731

        parts, diag = {}, {}

        # --- Breadth: lexical (information content), structural (modifier density), effective
        heads = [np.head for _, np in phrases]
        limiting = tp.count_phrases(claim, tp.LIMITING)
        bare, _ = self._parse(tp.strip_phrases(claim, tp.BROADENING + tp.ASSOCIATIVE))
        modifiers = sum(np.premodifiers for np in bare.phrases) + bare.adverbs + sum(limiting.values())
        cores = len(bare.phrases) + len(bare.functional_verbs)
        vague = [h for h in heads if tp.is_vague(h)]
        parts["lexical_breadth"] = _mean(1 - tp.noun_ic(h) / tp.ic_max() for h in heads)
        parts["structural_breadth"] = cores / (cores + modifiers) if cores + modifiers else 0.0
        parts["effective_breadth"] = 1 - len(vague) / len(heads) if heads else 0.0
        breadth = _mean([parts["lexical_breadth"], parts["structural_breadth"],
                         parts["effective_breadth"]])
        diag["limiting_operators"] = sorted(limiting)
        diag["vague_terms"] = sorted(set(vague))

        # --- Novelty: share of the novelty-bearing subgraph (nodes and edges) the claim keeps
        novel_ids = self.dkg.novel_ids()
        novel_edges = self.dkg.novel_relations()
        kept_edges = [r for r in novel_edges
                      if any(r.source in m and r.target in m for m in seg_mentions)]
        size = len(novel_ids) + len(novel_edges)
        novelty = (len(novel_ids & mentioned.keys()) + len(kept_edges)) / size if size else 1.0
        diag["missing_novel_entities"] = sorted(name(i) for i in novel_ids - mentioned.keys())
        diag["missing_novel_relations"] = [f"{name(r.source)} {r.label} {name(r.target)}"
                                           for r in novel_edges if r not in kept_edges]

        # --- Detectability: mean observability of the entities the claim recites
        coefficient = {e.id: OBSERVABILITY[e.observability] for e in self.dkg.entities}
        detectability = _mean(coefficient[i] for i in mentioned)
        diag["low_observability_entities"] = sorted(name(i) for i in mentioned if coefficient[i] <= 0.4)
        diag["unused_observable_entities"] = sorted(
            e.name for e in self.dkg.entities if e.id not in mentioned and coefficient[e.id] >= 0.9)

        # --- Fidelity: ordering, antecedent basis, dependency, terminology (equal weights)
        missing, forward = [], []
        for k, (_, np) in enumerate(phrases):
            if np.definite and not tp.has_antecedent(np, [p for _, p in phrases[:k]]):
                text = " ".join(np.words)
                missing.append(text)
                if any(not later.definite and tp.has_antecedent(np, [later])
                       for _, later in phrases[k + 1:]):
                    forward.append(text)
        definite = sum(np.definite for _, np in phrases)
        parts["antecedent"] = 1 - len(missing) / definite if definite else 1.0

        first_body = len(segments) - len(elements)
        seen, last_intro = set(), first_body
        for i in range(first_body, len(segments)):
            if (seg_mentions[i].keys() & self._components) - seen:
                last_intro = i
            seen |= seg_mentions[i].keys()
        early = [i for i in range(first_body, last_intro)
                 if tp.count_phrases(segments[i], ["wherein", "whereby"])]
        parts["ordering"] = max(0.0, 1 - (len(forward) + len(early)) / max(1, len(elements)))

        connected = 0
        for i in range(first_body + 1, len(segments)):
            earlier_entities = set().union(*(m.keys() for m in seg_mentions[:i]))
            earlier_heads = {np.words for j, np in phrases if j < i}
            own_heads = {np.words for j, np in phrases if j == i}
            if seg_mentions[i].keys() & earlier_entities or own_heads & earlier_heads:
                connected += 1
        parts["dependency"] = connected / (len(elements) - 1) if len(elements) > 1 else 1.0

        mixed = {name(i): sorted(forms) for i, forms in mentioned.items() if len(forms) > 1}
        parts["terminology"] = 1 - len(mixed) / len(mentioned) if mentioned else 1.0
        fidelity = _mean([parts["ordering"], parts["antecedent"], parts["dependency"],
                          parts["terminology"]])
        diag["missing_antecedents"] = missing
        diag["mixed_terminology"] = [f"{k}: {', '.join(v)}" for k, v in mixed.items()]

        # --- Abstraction risk: functional verbs per structural noun, eq. (6)
        verbs = [v for p in parsed for v in p.functional_verbs]
        structural = sum(np.structural if np.structural is not None
                         else tp.is_structural_noun(np.head) for _, np in phrases)
        # tanh in place of the paper's unspecified sigmoid, so that no functional verbs gives 0.
        abstraction = math.tanh(ABSTRACTION_SCALE * len(verbs) / max(structural, 1))
        parts["functional_verbs"] = len(verbs)
        parts["structural_nouns"] = structural
        diag["functional_verbs"] = sorted(set(verbs))

        # --- Complexity: clause nesting, element length, clause-operator density
        body = elements or segments
        marker_counts = [sum(tp.count_phrases(s, tp.CLAUSE_MARKERS).values()) for s in body]
        lengths = [len(tp.words(s)) for s in body]
        total_words = max(1, len(tp.words(claim)))
        depth = max(marker_counts, default=0)
        density = 100 * sum(marker_counts) / total_words
        complexity = _mean([depth / (depth + 2), _mean(lengths) / (_mean(lengths) + 40),
                            density / (density + 5)])
        parts["max_clause_markers"] = depth
        parts["mean_element_words"] = _mean(lengths)
        diag["longest_element"] = [max(body, key=lambda s: len(tp.words(s)))] if body else []

        scores = Scores(breadth, novelty, detectability, fidelity, abstraction, complexity)
        return Report(scores, parts, diag)
