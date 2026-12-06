"""Extractive DKG constructor: a Disclosure Knowledge Graph built from part-of-speech
patterns and sentence co-occurrence, with no language model.

The paper builds its graph with dependency parsing, named-entity recognition and open
information extraction. This module is a light version of that approach, used to run the
Scoring Agent on real patents offline. Every rule below is this project's choice:

- Entities are noun phrases of one to three words (after dropping ordinals and other
  non-descriptive modifiers) that the disclosure uses at least three times on their own,
  the 40 most frequent. A phrase that occurs only inside a longer chosen phrase is dropped.
- The entity type and observability category come from keyword lists on the head noun,
  then from its WordNet supersense (artifact nouns are components).
- Novelty-bearing entities are those the summary mentions that are most specific to this
  disclosure: summary count times inverse document frequency over a corpus of disclosures.
- Relations join entities mentioned next to each other in a sentence at least twice; the
  words between them give the label and the kind.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from . import textproc as tp
from .textproc import wn
from .models import DKG, Entity, Relation

MAX_ENTITIES = 40
MIN_COUNT = 3
MAX_WORDS = 3

# Modifiers that say which one, not what it is ("first electrode", "such data").
_SKIP_MODIFIERS = {"first", "second", "third", "fourth", "fifth", "other", "such", "same",
                   "certain", "various", "plurality", "example", "exemplary", "present",
                   "conventional", "each", "more", "least", "one", "two", "three", "many",
                   "several", "particular", "specific", "respective", "corresponding",
                   "given", "new", "further", "additional", "above", "below", "following",
                   "preferred", "illustrative", "known", "related", "different", "single",
                   "multiple", "said", "current", "previous", "next", "suitable", "possible"}
# Head nouns that name parts of the document or are too general to be an entity.
_SKIP_HEADS = {"embodiment", "invention", "disclosure", "example", "fig", "figure", "drawing",
               "description", "reference", "claim", "aspect", "implementation", "case", "way",
               "part", "use", "art", "application", "patent", "view", "step", "manner",
               "order", "instance", "term", "purpose", "form", "feature", "detail", "thereof",
               "herein", "method", "process", "technique", "approach", "result", "addition",
               "variation", "modification", "skill", "person", "scope", "spirit", "number",
               "plurality", "type", "kind", "set", "group", "end", "side", "point", "time",
               "operation", "function", "e", "g", "i", "ie", "eg", "etc", "thing", "lot",
               "fact", "respect", "regard", "basis", "extent", "need", "problem", "advantage",
               "object", "background", "summary", "section", "page", "table", "line", "item"}

_SIGNAL = {"signal", "pulse", "wave", "waveform", "current", "voltage", "beam", "light",
           "sound", "carrier", "radiation", "emission"}
_DATA = {"data", "information", "value", "message", "packet", "image", "frame", "record",
         "list", "map", "index", "bit", "bitstream", "stream", "file", "code", "entry",
         "identifier", "address", "header", "instruction", "request", "response", "command",
         "statistic", "profile", "schedule", "content", "metadata", "key", "word", "string",
         "picture", "video", "audio", "text", "syntax", "palette", "field", "flag", "table"}
_PARAMETER = {"rate", "temperature", "threshold", "level", "speed", "size", "ratio",
              "pressure", "amount", "distance", "angle", "power", "duration", "period",
              "count", "length", "width", "thickness", "height", "depth", "weight",
              "capacity", "concentration", "density", "resistance", "position", "state",
              "mode", "condition", "frequency", "range", "degree", "torque", "load", "force",
              "velocity", "acceleration", "intensity", "magnitude", "quantity", "parameter"}
_EFFECT = {"efficiency", "reduction", "improvement", "stability", "accuracy",
           "performance", "reliability", "safety", "cost", "loss", "noise", "interference",
           "damage", "wear", "consumption", "quality"}
# WordNet supersense of the head noun, for nouns the keyword lists do not cover.
_LEXNAME_TYPE = {"noun.act": "operation", "noun.process": "operation", "noun.event": "operation",
                 "noun.communication": "data", "noun.attribute": "parameter",
                 "noun.quantity": "parameter", "noun.state": "parameter", "noun.time": "parameter",
                 "noun.phenomenon": "effect"}

_USER_VISIBLE = {"display", "screen", "button", "icon", "menu", "indicator", "user", "handle",
                 "knob", "alarm", "lamp", "led", "keyboard", "speaker", "window", "image",
                 "picture", "video", "graphic", "panel", "label", "lever", "pedal", "switch"}
_EXTERNAL_INTERFACE = {"interface", "port", "connector", "terminal", "antenna", "plug",
                       "socket", "jack", "cable", "pin", "outlet", "inlet", "nozzle",
                       "opening", "connection", "coupling", "tip", "probe", "needle"}
_PROTOCOL = {"protocol", "standard", "packet", "header", "address", "bitstream", "codec",
             "channel", "network", "link", "frame", "syntax"}
_FIRMWARE = {"firmware", "software", "program", "instruction", "application", "routine",
             "driver", "microcode"}
_INTERNAL_HARDWARE = {"processor", "memory", "circuit", "circuitry", "controller", "register",
                      "cache", "chip", "module", "unit", "buffer", "core", "bus", "storage",
                      "medium", "transistor", "layer", "substrate", "film", "region", "die",
                      "logic", "ram", "rom", "cpu", "gate", "cell", "array", "electrode",
                      "trace", "via", "wafer", "filter", "converter", "regulator", "driver"}
_INTERNAL_PARAMETER = {"threshold", "mode", "state", "condition", "count", "parameter",
                       "range", "degree", "flag"}

_STRUCTURAL_VERBS = re.compile(
    r"\b(comprise[sd]?|comprising|include[sd]?|including|ha[sv]e?|having|contain[sed]*|"
    r"consist[sing]*|coupled|connected|attached|mounted|disposed|formed|positioned|"
    r"located|arranged|of|in|on|within|between|inside|over|under)\b")
_TEMPORAL = re.compile(r"\b(after|before|then|subsequently|prior to|following|during|while|"
                       r"until|once|upon)\b")
_CAUSAL = re.compile(r"\b(cause[sd]?|causing|results? in|resulting|leads? to|thereby|so that|"
                     r"such that|prevents?|preventing|reduces?|increases?|enables?)\b")
_DEPENDENCY = re.compile(r"\b(based on|according to|depend[sing]*|using|uses?|in response to|"
                         r"responsive to|determined by|as a function of|derived from|from)\b")
_DETERMINER = re.compile(r"\b(a|an|the|said|each|its|their|one or more)\b\s*")
_SENTENCE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")
_MARKUP = re.compile(r"<SOH>|<EOH>|\bFIGS?\.\s*\d+[A-Z]?\b")


def _clean(text: str) -> str:
    return " ".join(_MARKUP.sub(" ", text).split())


def candidates(text: str) -> Counter:
    """Counts of candidate entity names: the last one to three descriptive words of every
    noun phrase, singular and lower case."""
    found = Counter()
    for np in tp.parse(_clean(text)).phrases:
        words = [w for w in np.words if w.isalpha() and len(w) > 1]
        while words and words[0] in _SKIP_MODIFIERS:
            words = words[1:]
        if not words or words[-1] in _SKIP_HEADS or any(w in _SKIP_MODIFIERS for w in words):
            continue
        for k in range(1, min(MAX_WORDS, len(words)) + 1):
            found[" ".join(words[-k:])] += 1
    return found


def _choose(counts: Counter) -> list[tuple[str, int]]:
    """Entities: longest phrases first, each kept if it is used often enough on its own."""
    kept: list[tuple[str, int]] = []
    for name, count in sorted(((n, c) for n, c in counts.items() if c >= MIN_COUNT),
                              key=lambda nc: (-len(nc[0].split()), -nc[1], nc[0])):
        inside = sum(c for longer, c in kept if longer.endswith(" " + name))
        alone = count - inside
        if alone >= MIN_COUNT:
            kept.append((name, alone))
    kept.sort(key=lambda nc: (-nc[1] * math.sqrt(len(nc[0].split())), nc[0]))
    return kept[:MAX_ENTITIES]


def entity_type(name: str) -> str:
    head = name.split()[-1]
    if head in _SIGNAL:
        return "signal"
    if head in _DATA:
        return "data"
    if head in _PARAMETER:
        return "parameter"
    if head in _EFFECT:
        return "effect"
    if tp.is_structural_noun(head):
        return "component"
    synsets = wn.synsets(head, pos=wn.NOUN)
    return _LEXNAME_TYPE.get(synsets[0].lexname(), "component") if synsets else "component"


def observability(name: str, kind: str) -> str:
    words = set(name.split())
    head = name.split()[-1]
    if words & _FIRMWARE:
        return "internal_firmware"
    if head in _USER_VISIBLE:
        return "user_visible"
    if head in _EXTERNAL_INTERFACE:
        return "external_interface"
    if words & _PROTOCOL:
        return "standard_protocol"
    if kind == "component":
        return "internal_structure" if words & _INTERNAL_HARDWARE else "external_structure"
    if kind == "data":
        return "data_format"
    if kind == "parameter":
        return "internal_logic" if head in _INTERNAL_PARAMETER else "observable_behavior"
    if kind == "operation":
        return "internal_logic"
    return "observable_behavior"                       # signals and effects


def _plural_alias(name: str) -> list[str]:
    """The scorer accepts -s and -es endings; this covers "battery" -> "batteries"."""
    if re.search(r"[^aeiou]y$", name):
        return [name[:-1] + "ies"]
    return []


def _relation_kind(between: str) -> str:
    if _TEMPORAL.search(between):
        return "temporal"
    if _CAUSAL.search(between):
        return "causal"
    if _DEPENDENCY.search(between):
        return "dependency"
    if _STRUCTURAL_VERBS.search(between):
        return "structural"
    return "functional"


@dataclass
class Extraction:
    dkg: DKG
    counts: dict[str, int]          # entity name -> uses on its own in the disclosure
    summary_counts: dict[str, int]  # entity name -> mentions in the summary
    specificity: dict[str, float]   # entity name -> the novelty ranking score


def extract(disclosure: str, summary_words: int, df: Counter | None = None, documents: int = 1,
            counts: Counter | None = None) -> Extraction:
    """Builds the DKG of one disclosure. `df` holds, for each candidate name, the number of
    disclosures in a corpus of `documents` that contain it; without it every name counts as
    specific. `counts` may pass in candidates(disclosure) when it is already computed."""
    from .scoring import ScoringAgent

    text = _clean(disclosure)
    counts = counts if counts is not None else candidates(disclosure)
    chosen = _choose(counts)
    entities = [Entity(id=f"e{i + 1}", name=name, type=entity_type(name),
                       observability=observability(name, entity_type(name)),
                       aliases=_plural_alias(name))
                for i, (name, _) in enumerate(chosen)]
    matcher = ScoringAgent(DKG(entities, []))

    # Novelty: mentions in the summary, weighted by how specific the name is to this disclosure.
    words = disclosure.split()
    summary = _clean(" ".join(words[:summary_words if summary_words >= 100 else 500]))
    in_summary = Counter(entity_id for _, _, entity_id, _ in matcher.find(summary))
    # A name missing from df occurs in this disclosure only (df may omit names seen once).
    found_in = {e.id: max(df.get(e.name, 0), 1) if df else 0 for e in entities}
    score = {e.id: in_summary[e.id] * math.log((documents + 1) / (found_in[e.id] + 1) + 1)
             for e in entities}
    ranked = [i for i in sorted(score, key=lambda i: (-score[i], i)) if score[i] > 0]
    novel = set(ranked[:min(10, max(3, round(0.25 * len(entities))))])
    for e in entities:
        e.novel = e.id in novel

    # Relations: neighbouring mentions in a sentence, kept when seen at least twice.
    pairs: Counter = Counter()
    labels: dict[tuple[str, str], Counter] = {}
    for sentence in _SENTENCE.split(text):
        found = sorted(matcher.find(sentence))
        for (s1, e1, a, _), (s2, e2, b, _) in zip(found, found[1:]):
            between = re.sub(r"\b\d+[a-z]?\b", " ", sentence[e1:s2].lower())
            if a == b or len(between.split()) > 8 or re.search(r"[.;:]", between):
                continue
            label = " ".join(_DETERMINER.sub("", between).replace(",", " ").split()) or "with"
            pairs[(a, b)] += 1
            labels.setdefault((a, b), Counter())[label] += 1
    relations = []
    for (a, b), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < 2 or len(relations) >= 3 * len(entities):
            continue
        label = labels[(a, b)].most_common(1)[0][0]
        relations.append(Relation(source=a, label=label, target=b, kind=_relation_kind(label)))

    names = {e.id: e.name for e in entities}
    return Extraction(DKG(entities, relations), dict(chosen),
                      {names[i]: n for i, n in in_summary.items()},
                      {names[i]: s for i, s in score.items()})
