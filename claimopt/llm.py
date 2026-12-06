"""LLM access. Every call is logged with its role, token counts and latency."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    """The model produced no usable answer (it declined, or the output was cut off)."""


@dataclass
class Call:
    role: str            # which agent asked: dkg, draft, refine, compliance
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


class LLM(Protocol):
    calls: list[Call]

    def complete(self, role: str, system: str, prompt: str, schema: dict | None = None) -> str:
        """Returns the model's text. With `schema`, the text is JSON matching that schema."""


# Models that accept the server-side refusal fallback.
_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class AnthropicLLM:
    """Claude through the Anthropic SDK. Credentials come from the environment."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium",
                 max_tokens: int = 16000, client=None):
        import anthropic
        self._client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.calls: list[Call] = []

    def complete(self, role: str, system: str, prompt: str, schema: dict | None = None) -> str:
        output_config: dict = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        request = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                       messages=[{"role": "user", "content": prompt}],
                       output_config=output_config)
        start = time.perf_counter()
        if self.model in _FALLBACK_MODELS:
            # If a safety classifier declines, the API reruns the request on a fallback model.
            response = self._client.beta.messages.create(
                **request, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        else:
            response = self._client.messages.create(**request)
        self.calls.append(Call(role, response.model, response.usage.input_tokens,
                               response.usage.output_tokens, time.perf_counter() - start))
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise LLMError(f"{role}: the model declined the request (category: {category})")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"{role}: the answer was cut off at max_tokens={self.max_tokens}")
        return "".join(b.text for b in response.content if b.type == "text").strip()


@dataclass
class ScriptedLLM:
    """Returns prepared replies per role. Used by the tests and for offline dry runs."""
    replies: dict[str, list[str]]
    calls: list[Call] = field(default_factory=list)
    prompts: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, role: str, system: str, prompt: str, schema: dict | None = None) -> str:
        self.prompts.append((role, prompt))
        self.calls.append(Call(role, "scripted", 0, 0, 0.0))
        queue = self.replies.get(role)
        if not queue:
            raise LLMError(f"{role}: no scripted reply left")
        return queue.pop(0) if len(queue) > 1 else queue[0]
