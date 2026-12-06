"""Data model: the Disclosure Knowledge Graph (DKG) and the six-metric score vector."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ENTITY_TYPES = ("component", "operation", "signal", "data", "parameter", "effect")
RELATION_KINDS = ("structural", "functional", "temporal", "causal", "dependency")

# Observability coefficients for the detectability metric. The paper anchors the two ends
# (external interfaces and protocols near 1.0, internal firmware and background
# optimisation near 0.1); the values in between are this project's assumption.
OBSERVABILITY = {
    "external_structure": 1.0,
    "external_interface": 1.0,
    "standard_protocol": 0.9,
    "user_visible": 0.9,
    "observable_behavior": 0.7,
    "data_format": 0.5,
    "internal_structure": 0.4,
    "internal_logic": 0.2,
    "internal_firmware": 0.1,
}


@dataclass
class Entity:
    id: str
    name: str
    type: str
    observability: str
    novel: bool = False
    aliases: list[str] = field(default_factory=list)

    def forms(self) -> list[str]:
        """Surface forms that count as a mention, canonical name first."""
        return [self.name.lower()] + [a.lower() for a in self.aliases]


@dataclass
class Relation:
    source: str
    label: str
    target: str
    kind: str = "functional"


@dataclass
class DKG:
    entities: list[Entity]
    relations: list[Relation]

    def __post_init__(self):
        ids = {e.id for e in self.entities}
        if len(ids) != len(self.entities):
            raise ValueError("duplicate entity ids in DKG")
        for e in self.entities:
            if e.type not in ENTITY_TYPES:
                raise ValueError(f"entity {e.id}: unknown type {e.type!r}")
            if e.observability not in OBSERVABILITY:
                raise ValueError(f"entity {e.id}: unknown observability {e.observability!r}")
        for r in self.relations:
            if r.source not in ids or r.target not in ids:
                raise ValueError(f"relation {r.source}->{r.target} refers to a missing entity")
            if r.kind not in RELATION_KINDS:
                raise ValueError(f"relation {r.source}->{r.target}: unknown kind {r.kind!r}")

    def entity(self, entity_id: str) -> Entity:
        return next(e for e in self.entities if e.id == entity_id)

    def novel_ids(self) -> set[str]:
        return {e.id for e in self.entities if e.novel}

    def novel_relations(self) -> list[Relation]:
        """Edges of the novelty-bearing subgraph: both endpoints are novel."""
        novel = self.novel_ids()
        return [r for r in self.relations if r.source in novel and r.target in novel]

    @classmethod
    def from_dict(cls, data: dict) -> "DKG":
        return cls([Entity(**e) for e in data["entities"]],
                   [Relation(**r) for r in data["relations"]])

    @classmethod
    def load(cls, path: str | Path) -> "DKG":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)


# Objectives in the order used everywhere. Abstraction risk and complexity are minimised.
OBJECTIVES = ("breadth", "novelty", "detectability", "fidelity", "abstraction", "complexity")
MINIMISED = ("abstraction", "complexity")


@dataclass
class Scores:
    breadth: float
    novelty: float
    detectability: float
    fidelity: float
    abstraction: float
    complexity: float

    def goodness(self) -> dict[str, float]:
        """Every objective on a higher-is-better scale (minimised ones are inverted)."""
        return {k: (1 - getattr(self, k)) if k in MINIMISED else getattr(self, k)
                for k in OBJECTIVES}

    def utility(self) -> float:
        """Equally weighted utility, eq. (9): (B + N + D + F + (1 - A) + (1 - K)) / 6."""
        return sum(self.goodness().values()) / len(OBJECTIVES)

    def to_dict(self) -> dict:
        return {**asdict(self), "utility": self.utility()}
