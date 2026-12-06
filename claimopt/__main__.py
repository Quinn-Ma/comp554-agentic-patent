"""Command line: score a claim offline, or run the optimization loop with a model.

    python -m claimopt score --dkg examples/chair/dkg.json examples/chair/claim_initial.txt
    python -m claimopt run --disclosure examples/chair/disclosure.txt --out runs/chair
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .models import DKG, OBJECTIVES
from .pipeline import Config, run
from .scoring import ScoringAgent


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def cmd_score(args) -> int:
    agent = ScoringAgent(DKG.load(args.dkg))
    print(f"{'claim':24s} utility  " + "  ".join(f"{k[:6]:>6s}" for k in OBJECTIVES))
    for path in args.claims:
        report = agent.score(_read(path))
        s = report.scores
        print(f"{Path(path).name[:24]:24s} {s.utility():7.3f}  "
              + "  ".join(f"{getattr(s, k):6.2f}" for k in OBJECTIVES))
        if args.verbose:
            for key, found in report.diagnostics.items():
                if found:
                    print(f"    {key}: {found}")
    return 0


def cmd_run(args) -> int:
    import anthropic

    from .llm import AnthropicLLM, LLMError

    def log(step):
        s = step["scores"]
        targets = [k for k, d in (step["directives"] or {}).items() if d != "preserve"]
        print(f"[{step['iteration']:3d}] utility {s['utility']:.3f}  "
              + " ".join(f"{k[:3]}={s[k]:.2f}" for k in OBJECTIVES)
              + (f"  targeted: {', '.join(targets)}" if targets else ""), flush=True)

    config = Config(max_iterations=args.max_iters, compliance_interval=args.compliance_interval)
    try:
        llm = AnthropicLLM(model=args.model, effort=args.effort)
        trace = run(_read(args.disclosure), llm, config,
                    dkg=DKG.load(args.dkg) if args.dkg else None,
                    claim=_read(args.claim) if args.claim else None, log=log)
    except TypeError as e:
        # The SDK raises a TypeError when it finds no credentials at all.
        if "authentication" not in str(e):
            raise
        sys.exit("No Anthropic credentials found. Set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.AuthenticationError:
        sys.exit("The Anthropic credentials were rejected. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError as e:
        sys.exit(f"Rate limited by the API: {e.message}")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Anthropic API. Check the network connection.")
    except (anthropic.AnthropicError, LLMError) as e:
        sys.exit(f"LLM call failed: {e}")

    trace.save(args.out)
    best = trace.best()
    tokens_in = sum(c["input_tokens"] for c in trace.calls)
    tokens_out = sum(c["output_tokens"] for c in trace.calls)
    seconds = sum(c["seconds"] for c in trace.calls)
    print(f"\nStopped: {trace.stopped}. Best utility {best['scores']['utility']:.3f} at "
          f"iteration {best['iteration']} (start {trace.steps[0]['scores']['utility']:.3f}).")
    print(f"{len(trace.calls)} model calls, {tokens_in} input and {tokens_out} output tokens, "
          f"{seconds:.1f} s in the API.")
    print(f"Results in {args.out}\n\n{best['claim']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="claimopt", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="score claims against a DKG (no model needed)")
    score.add_argument("--dkg", required=True)
    score.add_argument("claims", nargs="+", help="text files, one claim each")
    score.add_argument("-v", "--verbose", action="store_true", help="show the findings")
    score.set_defaults(func=cmd_score)

    runp = sub.add_parser("run", help="optimize a claim for a disclosure with a model")
    runp.add_argument("--disclosure", required=True)
    runp.add_argument("--out", required=True, help="directory for trace.json, scores.csv")
    runp.add_argument("--dkg", help="use this DKG instead of extracting one")
    runp.add_argument("--claim", help="start from this claim instead of drafting one")
    runp.add_argument("--model", default="claude-opus-5-5")
    runp.add_argument("--effort", default="medium",
                      choices=["low", "medium", "high", "xhigh", "max"])
    runp.add_argument("--max-iters", type=int, default=20)
    runp.add_argument("--compliance-interval", type=int, default=10)
    runp.set_defaults(func=cmd_run)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
