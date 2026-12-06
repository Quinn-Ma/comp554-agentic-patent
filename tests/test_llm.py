"""Checks the request the Anthropic adapter sends and how it reads the reply, against a
local mock transport. No network and no credentials are involved."""
import json

import anthropic
import httpx2
import pytest

from claimopt.llm import AnthropicLLM, LLMError


def make_llm(stop_reason="end_turn", model="claude-opus-5-5"):
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["beta"] = request.headers.get("anthropic-beta", "")
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": " A chair comprising: a frame. "}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 7}})

    client = anthropic.Anthropic(api_key="test-key-not-real", max_retries=0,
                                 http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return AnthropicLLM(model=model, client=client), seen


def test_request_shape_and_usage_log():
    llm, seen = make_llm()
    text = llm.complete("refine", "system text", "user text")
    assert text == "A chair comprising: a frame."
    body = seen["body"]
    assert seen["path"].endswith("/v1/messages")
    assert body["model"] == "claude-opus-5-5" and body["system"] == "system text"
    assert body["messages"] == [{"role": "user", "content": "user text"}]
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in seen["beta"]
    assert "temperature" not in body and "thinking" not in body
    call = llm.calls[0]
    assert (call.role, call.input_tokens, call.output_tokens) == ("refine", 12, 7)


def test_schema_becomes_structured_output():
    llm, seen = make_llm()
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    llm.complete("dkg", "s", "u", schema=schema)
    assert seen["body"]["output_config"]["format"] == {"type": "json_schema", "schema": schema}


def test_models_without_fallback_use_the_plain_endpoint():
    llm, seen = make_llm(model="claude-haiku-5-5")
    llm.complete("refine", "s", "u")
    assert "fallbacks" not in seen["body"] and "server-side-fallback" not in seen["beta"]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unusable_replies_raise(stop_reason):
    llm, _ = make_llm(stop_reason=stop_reason)
    with pytest.raises(LLMError):
        llm.complete("refine", "s", "u")
