"""Optimization Orchestrator: turns the score history into an Optimization Priority Vector.

The paper defines the policy only as OPV = Pi(S, delta S, history, claim, DKG). This one is
deterministic: an objective's priority is its remaining gap, discounted while it fails to
respond to being targeted, and raised when the last edit made it worse.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import OBJECTIVES, Scores

REGRESSION = 0.01   # a larger drop than this is answered with a "restore" directive
STALL = 0.005       # a targeted objective gaining less than this counts as stalled


@dataclass
class Plan:
    opv: dict[str, float]         # priority per objective, sums to 1
    directives: dict[str, str]    # objective -> "improve" | "restore" | "preserve"

    def ranked(self) -> list[str]:
        return sorted(OBJECTIVES, key=self.opv.get, reverse=True)


@dataclass
class Orchestrator:
    focus: int = 2                                   # objectives targeted per iteration
    history: list[Scores] = field(default_factory=list)
    _stalls: dict[str, int] = field(default_factory=lambda: dict.fromkeys(OBJECTIVES, 0))
    _targeted: tuple[str, ...] = ()

    def plan(self, scores: Scores) -> Plan:
        good = scores.goodness()
        previous = self.history[-1].goodness() if self.history else good
        delta = {k: good[k] - previous[k] for k in OBJECTIVES}

        for k in OBJECTIVES:
            if k in self._targeted:
                self._stalls[k] = self._stalls[k] + 1 if delta[k] < STALL else 0
            else:
                self._stalls[k] = max(0, self._stalls[k] - 1)   # give it another chance later

        raw = {k: (1 - good[k]) * 0.5 ** self._stalls[k] + 2 * max(0.0, -delta[k])
               for k in OBJECTIVES}
        total = sum(raw.values())
        opv = {k: raw[k] / total if total else 1 / len(OBJECTIVES) for k in OBJECTIVES}

        top = sorted(OBJECTIVES, key=opv.get, reverse=True)[:self.focus]
        directives = {}
        for k in OBJECTIVES:
            if delta[k] < -REGRESSION:
                directives[k] = "restore"
            elif k in top and raw[k] > 0:
                directives[k] = "improve"
            else:
                directives[k] = "preserve"
        self._targeted = tuple(k for k in OBJECTIVES if directives[k] != "preserve")
        self.history.append(scores)
        return Plan(opv, directives)
