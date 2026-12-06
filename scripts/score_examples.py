#!/usr/bin/env python3
"""Scores the initial and revised claim of every example (no LLM needed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimopt.models import DKG, OBJECTIVES  # noqa: E402
from claimopt.scoring import ScoringAgent  # noqa: E402

verbose = "-v" in sys.argv
print(f"{'example':8s} {'claim':8s} utility  " + "  ".join(f"{k[:6]:>6s}" for k in OBJECTIVES))
for example in sorted((ROOT / "examples").iterdir()):
    agent = ScoringAgent(DKG.load(example / "dkg.json"))
    for which in ("initial", "revised"):
        report = agent.score((example / f"claim_{which}.txt").read_text(encoding="utf-8"))
        s = report.scores
        print(f"{example.name:8s} {which:8s} {s.utility():7.3f}  "
              + "  ".join(f"{getattr(s, k):6.2f}" for k in OBJECTIVES))
        if verbose:
            print("    parts:", {k: round(v, 2) for k, v in report.parts.items()})
            for key, found in report.diagnostics.items():
                if found:
                    print(f"    {key}: {found}")
