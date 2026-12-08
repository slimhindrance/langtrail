# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""wrap_bedrock against fake boto3 bedrock-runtime clients. No AWS calls are made."""

import io
import json

import pytest

from lindeman_trace import record
from lindeman_trace.wrappers import ReplayableBody, unwrap_bedrock, wrap_bedrock
from tests.helpers import all_runs, by_name

RESPONSE_META = {"RequestId": "req-123", "HTTPStatusCode": 200, "HTTPHeaders": {}}


class FakeMeta:
    region_name = "eu-west-1"


class FakeClientError(Exception):
    def __init__(self, code):
        super().__init__(f"An error occurred ({code})")
        self.response = {
            "Error": {"Code": code, "Message": "slow down"},
            "ResponseMetadata": {"RequestId": "req-err", "HTTPStatusCode": 429},
        }


class FakeBedrock:
    """Mimics the boto3 bedrock-runtime client surface that wrap_bedrock touches."""

    meta = FakeMeta()

    def __init__(self, *, converse=None, stream_events=None, invoke_body=None, invoke_headers=None, invoke_stream=None, error=None):
        self._converse = converse
        self._stream_events = stream_events
        self._invoke_body = invoke_body
        self._invoke_headers = invoke_headers or {}
        self._invoke_stream = invoke_stream
        self._error = error
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(("converse", kwargs))
        if self._error:
            raise self._error
        return {**self._converse, "ResponseMetadata": RESPONSE_META}

    def converse_stream(self, **kwargs):
        self.calls.append(("converse_stream", kwargs))
        return {"stream": iter(self._stream_events), "ResponseMetadata": RESPONSE_META}

    def invoke_model(self, **kwargs):
        self.calls.append(("invoke_model", kwargs))
        return {
            "body": io.BytesIO(json.dumps(self._invoke_body).encode()),
            "contentType": "application/json",
            "ResponseMetadata": {**RESPONSE_META, "HTTPHeaders": self._invoke_headers},
        }

    def invoke_model_with_response_stream(self, **kwargs):
        self.calls.append(("invoke_model_with_response_stream", kwargs))
        events = [{"chunk": {"bytes": json.dumps(c).encode()}} for c in self._invoke_stream]
        return {"body": iter(events), "contentType": "application/json", "ResponseMetadata": RESPONSE_META}


CONVERSE_RESPONSE = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "Let me think.", "signature": "sig"}}},
                {"text": "Checking the weather."},
                {"toolUse": {"toolUseId": "tu-1", "name": "get_weather", "input": {"city": "Dublin"}}},
            ],
        }
    },
    "stopReason": "tool_use",
    "usage": {
        "inputTokens": 10,
        "outputTokens": 20,
        "totalTokens": 130,
        "cacheReadInputTokens": 100,
        "cacheWriteInputTokens": 0,
    },
    "metrics": {"latencyMs": 812},
}

PROFILE_ARN = "arn:aws:bedrock:eu-west-1:123456789012:inference-profile/eu.anthropic.claude-sonnet-4-20250514-v1:0"


def test_converse_records_everything(ledger):
    fake = wrap_bedrock(FakeBedrock(converse=CONVERSE_RESPONSE))
    resp = fake.converse(
        modelId=PROFILE_ARN,
        system=[{"text": "Be brief."}],
        messages=[{"role": "user", "content": [{"text": "Weather in Dublin?"}]}],
        inferenceConfig={"temperature": 0.2, "maxTokens": 300, "stopSequences": ["END"]},
        guardrailConfig={"guardrailIdentifier": "gr-1", "guardrailVersion": "2"},
    )
    assert resp["stopReason"] == "tool_use"  # caller's response untouched
    run = by_name(ledger, "bedrock.converse")
    md = run.metadata
    assert run.kind == "llm"
    assert md["provider"] == "amazon_bedrock"
    assert md["model"] == PROFILE_ARN
    assert md["model_base"] == "anthropic.claude-sonnet-4-20250514-v1:0"
    assert md["bedrock_model_arn"] == PROFILE_ARN
    assert md["bedrock_inference_profile"] == "eu.anthropic.claude-sonnet-4-20250514-v1:0"
    assert md["bedrock_region"] == "eu-west-1"
    assert md["bedrock_latency_ms"] == 812
    assert md["bedrock_stop_reason"] == "tool_use"
    assert md["bedrock_request_id"] == "req-123"
    assert md["bedrock_guardrail_id"] == "gr-1"
    assert md["temperature"] == 0.2 and md["max_tokens"] == 300 and md["stop"] == ["END"]
    assert run.inputs["messages"][0] == {"role": "system", "content": [{"text": "Be brief."}]}
    usage = run.outputs["usage"]
    assert usage == {
        "input_tokens": 110,
        "output_tokens": 20,
        "total_tokens": 130,
        "input_token_details": {"cache_read": 100, "cache_creation": 0},
    }
    content = run.outputs["message"]["content"]
    assert content[0] == {"type": "thinking", "thinking": "Let me think.", "signature": "sig"}
    assert content[1] == {"type": "text", "text": "Checking the weather."}
    assert content[2] == {"type": "tool_use", "id": "tu-1", "name": "get_weather", "input": {"city": "Dublin"}}
    # Rollup columns
    row = ledger.store.run_row(str(run.id))
    assert (row["provider"], row["model"]) == ("amazon_bedrock", "anthropic.claude-sonnet-4-20250514-v1:0")
    assert (row["input_tokens"], row["cache_read_tokens"], row["output_tokens"]) == (110, 100, 20)


def test_converse_geo_profile_id_and_guardrail_trace(ledger):
    resp = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Blocked."}]}},
        "stopReason": "guardrail_intervened",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
        "metrics": {"latencyMs": 50},
        "trace": {"guardrail": {"inputAssessment": {"gr-1": {"contentPolicy": {"filters": [{"type": "VIOLENCE"}]}}}}},
    }
    fake = wrap_bedrock(FakeBedrock(converse=resp))
    fake.converse(modelId="us.amazon.nova-pro-v1:0", messages=[{"role": "user", "content": [{"text": "x"}]}])
    run = by_name(ledger, "bedrock.converse")
    assert run.metadata["model_base"] == "amazon.nova-pro-v1:0"
    assert run.metadata["bedrock_inference_profile"] == "us.amazon.nova-pro-v1:0"
    assert run.metadata["bedrock_guardrail_intervened"] is True
    assert "inputAssessment" in run.outputs["guardrail_trace"]
    assert "input_token_details" not in run.outputs["usage"]


def test_converse_error_recorded_with_aws_details(ledger):
    fake = wrap_bedrock(FakeBedrock(error=FakeClientError("ThrottlingException")))
    with pytest.raises(FakeClientError):
        fake.converse(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[])
    run = by_name(ledger, "bedrock.converse")
    assert "ThrottlingException" in run.error
    assert run.metadata["error_code"] == "ThrottlingException"
    assert run.metadata["request_id"] == "req-err"


def test_converse_image_bytes_are_not_stored(ledger):
    fake = wrap_bedrock(FakeBedrock(converse=CONVERSE_RESPONSE))
    fake.converse(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        messages=[{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": b"\x89PNG" * 100}}}]}],
    )
    run = by_name(ledger, "bedrock.converse")
    assert run.inputs["messages"][0]["content"][0]["image"]["source"]["bytes"] == {"omitted_bytes": 400}


def test_converse_stream_wraps_only_inner_stream(ledger):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "s1"}}}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "Hel"}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "lo"}}},
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {"contentBlockStart": {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t9", "name": "lookup"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"q": '}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '"x"}'}}}},
        {"contentBlockStop": {"contentBlockIndex": 2}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {
                "usage": {"inputTokens": 3, "outputTokens": 7, "totalTokens": 60, "cacheReadInputTokens": 50, "cacheWriteInputTokens": 0},
                "metrics": {"latencyMs": 99},
            }
        },
    ]
    fake = wrap_bedrock(FakeBedrock(stream_events=events))
    resp = fake.converse_stream(modelId="anthropic.claude-3-7-sonnet-20250219-v1:0", messages=[])
    assert set(resp) == {"stream", "ResponseMetadata"}
    assert all_runs(ledger) == [] or by_name(ledger, "bedrock.converse_stream").end_time is None
    received = list(resp["stream"])
    assert received == events
    run = by_name(ledger, "bedrock.converse_stream")
    assert run.inputs["stream"] is True
    assert run.end_time is not None
    content = run.outputs["message"]["content"]
    assert content[0] == {"type": "thinking", "thinking": "hmm", "signature": "s1"}
    assert content[1] == {"type": "text", "text": "Hello"}
    assert content[2]["input"] == {"q": "x"}
    assert run.outputs["usage"]["input_token_details"]["cache_read"] == 50
    assert run.outputs["usage"]["input_tokens"] == 53
    assert run.metadata["bedrock_latency_ms"] == 99
    tokens = [e["kwargs"]["token"] for e in run.events if e["name"] == "new_token"]
    assert tokens == ["hmm", "Hel", "lo"]


def test_converse_stream_exception_event_is_an_error(ledger):
    events = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "par"}}},
        {"modelStreamErrorException": {"message": "model failed"}},
    ]
    fake = wrap_bedrock(FakeBedrock(stream_events=events))
    list(fake.converse_stream(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[])["stream"])
    run = by_name(ledger, "bedrock.converse_stream")
    assert "modelStreamErrorException: model failed" in run.error
    assert run.outputs["message"]["content"] == [{"type": "text", "text": "par"}]
    assert run.outputs["usage"] is None


def test_converse_stream_abandoned_still_ends(ledger):
    events = [{"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": str(i)}}} for i in range(5)]
    fake = wrap_bedrock(FakeBedrock(stream_events=events))
    stream = fake.converse_stream(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[])["stream"]
    next(iter(stream))
    stream.close()
    run = by_name(ledger, "bedrock.converse_stream")
    assert run.end_time is not None and run.outputs["message"]["content"][0]["text"] == "0"


# ------------------------------------------------------------- invoke_model
FAMILY_CASES = [
    (
        "anthropic.claude-3-5-haiku-20241022-v1:0",
        {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 50, "system": "sys", "messages": [{"role": "user", "content": "hi"}]},
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "output_tokens": 3, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 8},
        },
        "Hello!",
        {"input_tokens": 52, "output_tokens": 3, "cache_read": 40, "cache_creation": 8},
        "end_turn",
    ),
    (
        "amazon.nova-lite-v1:0",
        {"messages": [{"role": "user", "content": [{"text": "hi"}]}], "inferenceConfig": {"max_new_tokens": 10}},
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "Nova says hi"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 4, "totalTokens": 9, "cacheReadInputTokenCount": 2, "cacheWriteInputTokenCount": 0},
        },
        "Nova says hi",
        {"input_tokens": 7, "output_tokens": 4, "cache_read": 2, "cache_creation": 0},
        "end_turn",
    ),
    (
        "amazon.titan-text-express-v1",
        {"inputText": "hi", "textGenerationConfig": {"maxTokenCount": 20}},
        {"inputTextTokenCount": 3, "results": [{"tokenCount": 6, "outputText": "Titan text", "completionReason": "FINISH"}]},
        "Titan text",
        {"input_tokens": 3, "output_tokens": 6},
        "FINISH",
    ),
    (
        "meta.llama3-1-8b-instruct-v1:0",
        {"prompt": "<|begin_of_text|>hi", "max_gen_len": 30, "temperature": 0.5},
        {"generation": "Llama reply", "prompt_token_count": 11, "generation_token_count": 5, "stop_reason": "stop"},
        "Llama reply",
        {"input_tokens": 11, "output_tokens": 5},
        "stop",
    ),
    (
        "mistral.mistral-7b-instruct-v0:2",
        {"prompt": "<s>[INST] hi [/INST]", "max_tokens": 30},
        {"outputs": [{"text": "Mistral reply", "stop_reason": "stop"}]},
        "Mistral reply",
        None,
        "stop",
    ),
    (
        "cohere.command-r-v1:0",
        {"message": "hi", "chat_history": [{"role": "USER", "message": "earlier"}], "preamble": "be nice"},
        {"text": "Cohere reply", "finish_reason": "COMPLETE", "meta": {"billed_units": {"input_tokens": 9, "output_tokens": 2}}},
        "Cohere reply",
        {"input_tokens": 9, "output_tokens": 2},
        "COMPLETE",
    ),
    (
        "deepseek.r1-v1:0",
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
        {
            "choices": [{"message": {"role": "assistant", "content": "Answer", "reasoning_content": "thought"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 3}},
        },
        "Answer",
        {"input_tokens": 8, "output_tokens": 12, "cache_read": 3},
        "stop",
    ),
]


@pytest.mark.parametrize("model_id,request_body,response_body,text,usage,stop", FAMILY_CASES, ids=[c[0].split(".")[0] for c in FAMILY_CASES])
def test_invoke_model_families(ledger, model_id, request_body, response_body, text, usage, stop):
    fake = wrap_bedrock(FakeBedrock(invoke_body=response_body))
    resp = fake.invoke_model(modelId=model_id, body=json.dumps(request_body))
    # The caller can still read the body; seek(0) makes it readable again.
    assert json.loads(resp["body"].read()) == response_body
    resp["body"].seek(0)
    assert json.loads(resp["body"].read()) == response_body
    run = by_name(ledger, "bedrock.invoke_model")
    assert run.metadata["provider"] == "amazon_bedrock"
    texts = [b.get("text") for b in run.outputs["message"]["content"] if b.get("type") == "text"]
    assert texts == [text]
    assert run.outputs["message"]["stop_reason"] == stop
    assert run.inputs.get("messages"), run.inputs
    got = run.outputs["usage"]
    if usage is None:
        assert got is None
    else:
        assert got["input_tokens"] == usage["input_tokens"] and got["output_tokens"] == usage["output_tokens"]
        details = got.get("input_token_details", {})
        for key in ("cache_read", "cache_creation"):
            if key in usage:
                assert details[key] == usage[key]
    if model_id.startswith("deepseek"):
        assert run.outputs["message"]["content"][0] == {"type": "thinking", "thinking": "thought"}
    if model_id.startswith("cohere"):
        assert [m["role"] for m in run.inputs["messages"]] == ["system", "user", "user"]


def test_invoke_model_unknown_family_keeps_raw_json(ledger):
    fake = wrap_bedrock(FakeBedrock(invoke_body={"weird": {"shape": [1, 2]}}))
    fake.invoke_model(modelId="newvendor.model-x", body=json.dumps({"input": "x"}))
    run = by_name(ledger, "bedrock.invoke_model")
    assert run.outputs["raw"] == {"weird": {"shape": [1, 2]}}
    assert run.inputs == {"body": {"input": "x"}}


def test_invoke_model_header_usage_fallback_and_bytes_body(ledger):
    headers = {
        "x-amzn-bedrock-input-token-count": "12",
        "x-amzn-bedrock-output-token-count": "4",
        "x-amzn-bedrock-invocation-latency": "321",
    }
    fake = wrap_bedrock(FakeBedrock(invoke_body={"outputs": [{"text": "m", "stop_reason": "stop"}]}, invoke_headers=headers))
    fake.invoke_model(modelId="mistral.mistral-large-2402-v1:0", body=json.dumps({"prompt": "x"}).encode())
    run = by_name(ledger, "bedrock.invoke_model")
    assert run.outputs["usage"]["input_tokens"] == 12
    assert run.metadata["bedrock_latency_ms"] == 321


def test_invoke_model_embeddings(ledger):
    fake = wrap_bedrock(FakeBedrock(invoke_body={"embedding": [0.1] * 1024, "inputTextTokenCount": 6}))
    fake.invoke_model(modelId="amazon.titan-embed-text-v2:0", body=json.dumps({"inputText": "embed me"}))
    run = by_name(ledger, "bedrock.invoke_model")
    assert run.kind == "embedding"
    assert run.outputs["embeddings"] == {"dims": 1024}  # vectors summarized, not stored
    assert run.outputs["usage"]["input_tokens"] == 6


def test_replayable_body():
    body = ReplayableBody(b"line1\nline2")
    assert list(body.iter_lines()) == [b"line1", b"line2"]
    body.close()
    assert body.read() == b"line1\nline2"
    body.seek(0)
    assert b"".join(body.iter_chunks(3)) == b"line1\nline2"


INVOKE_STREAM_CASES = [
    (
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        [
            {"type": "message_start", "message": {"id": "m1", "role": "assistant", "content": [], "usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 20}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " there"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 6}},
            {"type": "message_stop", "amazon-bedrock-invocationMetrics": {"inputTokenCount": 5, "outputTokenCount": 6, "invocationLatency": 400, "firstByteLatency": 90}},
        ],
        "Hi there",
        (25, 6),
    ),
    (
        "meta.llama3-70b-instruct-v1:0",
        [
            {"generation": "Lla", "prompt_token_count": 9, "generation_token_count": 1, "stop_reason": None},
            {"generation": "ma", "prompt_token_count": None, "generation_token_count": 2, "stop_reason": "stop"},
        ],
        "Llama",
        (9, 2),
    ),
    (
        "amazon.titan-text-lite-v1",
        [
            {"outputText": "Ti", "index": 0, "inputTextTokenCount": 4, "totalOutputTextTokenCount": 1},
            {"outputText": "tan", "index": 0, "totalOutputTextTokenCount": 2, "completionReason": "FINISH"},
        ],
        "Titan",
        (4, 2),
    ),
    (
        "mistral.mistral-small-2402-v1:0",
        [{"outputs": [{"text": "Mis", "stop_reason": None}]}, {"outputs": [{"text": "tral", "stop_reason": "stop"}], "amazon-bedrock-invocationMetrics": {"inputTokenCount": 7, "outputTokenCount": 2}}],
        "Mistral",
        (7, 2),
    ),
    (
        "cohere.command-text-v14",
        [{"text": "Co", "is_finished": False}, {"text": "here", "is_finished": False}, {"is_finished": True, "finish_reason": "COMPLETE"}],
        "Cohere",
        None,
    ),
    (
        "amazon.nova-micro-v1:0",
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "No"}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "va"}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 2}}},
        ],
        "Nova",
        (3, 2),
    ),
]


@pytest.mark.parametrize("model_id,chunks,text,tokens", INVOKE_STREAM_CASES, ids=[c[0].split(".")[0] for c in INVOKE_STREAM_CASES])
def test_invoke_model_with_response_stream_families(ledger, model_id, chunks, text, tokens):
    fake = wrap_bedrock(FakeBedrock(invoke_stream=chunks))
    resp = fake.invoke_model_with_response_stream(modelId=model_id, body=json.dumps({"prompt": "x"}))
    events = list(resp["body"])
    assert len(events) == len(chunks)
    run = by_name(ledger, "bedrock.invoke_model_with_response_stream")
    texts = "".join(b.get("text", "") for b in run.outputs["message"]["content"] if b.get("type") == "text")
    assert texts == text
    if tokens is None:
        assert run.outputs["usage"] is None
    else:
        usage = run.outputs["usage"]
        assert (usage["input_tokens"], usage["output_tokens"]) == tokens
    assert run.metadata["bedrock_stream_chunks"] == len(chunks)


def test_wrap_is_idempotent_and_unwrap_restores(ledger):
    fake = FakeBedrock(converse=CONVERSE_RESPONSE)
    wrap_bedrock(wrap_bedrock(fake))
    fake.converse(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[])
    assert len(all_runs(ledger)) == 1
    unwrap_bedrock(fake)
    fake.converse(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[])
    assert len(all_runs(ledger)) == 1


def test_bedrock_call_nests_under_record_and_run_options(ledger):
    fake = wrap_bedrock(FakeBedrock(converse=CONVERSE_RESPONSE), run_options={"metadata": {"team": "ml"}, "tags": ["bedrock"]})

    @record
    def agent(q):
        fake.converse(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=[{"role": "user", "content": [{"text": q}]}])
        return "ok"

    agent("hi")
    llm, parent = by_name(ledger, "bedrock.converse"), by_name(ledger, "agent")
    assert llm.parent_id == parent.id
    assert llm.metadata["team"] == "ml" and "bedrock" in llm.tags
    assert llm.metadata["method"] == "wrapper"
