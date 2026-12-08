# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import pytest

from lindeman_trace import Score, record
from lindeman_trace.assessment import (
    CategoricalScoreConfig,
    ContinuousScoreConfig,
    EditDistance,
    EmbeddingDistance,
    LLMScorer,
    bedrock_judge,
    edit_distance_scorer,
    embedding_distance_scorer,
    assess,
    exact_match,
    exact_match_scorer,
    scorer,
)
from lindeman_trace.assessment.string_scorers import damerau_levenshtein, hamming, jaro_winkler_similarity, levenshtein
from tests.helpers import all_runs


def make_dataset(ledger):
    ds = ledger.create_dataset("arith")
    ledger.create_examples(
        inputs=[{"a": 1, "b": 2}, {"a": 2, "b": 2}, {"a": 5, "b": 5}],
        outputs=[{"sum": 3}, {"sum": 4}, {"sum": 11}],
        dataset_id=ds.id,
    )
    return ds


def test_assess_end_to_end(ledger):
    make_dataset(ledger)

    @record
    def add(a, b):
        return {"sum": a + b}

    def correct(outputs, expected_outputs):
        return outputs["sum"] == expected_outputs["sum"]

    def with_run(run, example):
        return {"key": "has_run", "score": run.example_id == example.id}

    def multi(inputs, outputs):
        return {"results": [{"key": "big", "score": outputs["sum"] > 5}, {"key": "label", "value": "ok"}]}

    def accuracy(outputs, expected_outputs):
        hits = sum(o["sum"] == r["sum"] for o, r in zip(outputs, expected_outputs))
        return {"key": "accuracy", "score": hits / len(outputs)}

    def target(inputs):
        return add(**inputs)

    results = assess(
        target,
        data="arith",
        scorers=[correct, with_run, multi],
        summary_scorers=[accuracy],
        assessment_prefix="add-v1",
        max_concurrency=2,
    )
    rows = list(results)
    assert len(rows) == 3
    assert results.assessment_name.startswith("add-v1-")
    scores = {r["example"].inputs["a"]: {e.key: e.score for e in r["scores"]["results"]} for r in rows}
    assert scores[1]["correct"] is True and scores[5]["correct"] is False
    assert all(s["has_run"] is True for s in scores.values())
    assert scores[5]["big"] is True
    summary = results.summary_scores["results"]
    assert summary[0].key == "accuracy" and summary[0].score == pytest.approx(2 / 3)

    project = ledger.read_project(results.assessment_name)
    assert project.dataset_id == ledger.read_dataset("arith").id
    roots = [r for r in all_runs(ledger, project=results.assessment_name) if r.parent_id is None]
    assert len(roots) == 3 and all(r.example_id for r in roots)
    # The traced function is nested under the root target run.
    assert len(all_runs(ledger, project=results.assessment_name, name="add")) == 3
    feedback = list(ledger.list_feedback(run_ids=[r.id for r in roots]))
    assert {f.key for f in feedback} == {"correct", "has_run", "big", "label"}
    assert any(f.key == "accuracy" for f in ledger.list_feedback(project_id=project.id))
    flat = results.to_rows()
    assert {"inputs.a", "outputs.sum", "expected.sum", "feedback.correct"} <= set(flat[0])


def test_assess_inline_data_repetitions_and_errors(ledger):
    def flaky(inputs):
        if inputs["x"] == 2:
            raise RuntimeError("target broke")
        return {"y": inputs["x"]}

    def broken_scorer(run, example):
        raise ValueError("scorer broke")

    def ok(outputs):
        return {"key": "ok", "score": 1}

    results = assess(
        flaky,
        data=[{"inputs": {"x": 1}, "outputs": {"y": 1}}, {"inputs": {"x": 2}, "outputs": {"y": 2}}],
        scorers=[ok, broken_scorer],
        num_repetitions=2,
        assessment_prefix="flaky",
    )
    rows = list(results)
    assert len(rows) == 4
    errored = [r for r in rows if r["run"].error]
    assert len(errored) == 2 and "target broke" in errored[0]["run"].error
    for row in rows:
        keys = {e.key: e for e in row["scores"]["results"]}
        assert keys["broken_scorer"].extra == {"error": True}
        assert "scorer broke" in keys["broken_scorer"].comment


def test_scorer_decorator_and_score(ledger):
    make_dataset(ledger)

    @scorer
    def length(run, example):
        return Score(key="length", score=len(str(run.outputs)))

    results = assess(lambda inputs: {"sum": inputs["a"] + inputs["b"]}, data="arith", scorers=[length])
    assert all(r["scores"]["results"][0].key == "length" for r in results)
    with pytest.raises(TypeError):
        Score(key="x", score="high")


def test_exact_match_and_edit_distance():
    assert exact_match({"a": 1}, {"a": 1})["score"] is True
    ev = exact_match_scorer(output_key="answer")
    assert ev({"answer": "x", "other": 1}, {"answer": "x"})["score"] is True
    assert levenshtein("kitten", "sitting") == 3
    assert damerau_levenshtein("ca", "abc") == 2  # unrestricted variant
    assert hamming("abc", "abd") == 1
    assert jaro_winkler_similarity("MARTHA", "MARHTA") == pytest.approx(0.9611, abs=1e-4)
    assert EditDistance("levenshtein").distance("abc", "abc") == 0.0
    assert EditDistance("levenshtein", normalize_score=False).distance("abc", "abd") == 1.0
    result = edit_distance_scorer(output_key="text")({"text": "hello"}, {"text": "hallo"})
    assert result["score"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        EditDistance("nope")


def test_embedding_distance_requires_encoder():
    with pytest.raises(TypeError):
        EmbeddingDistance(None)

    def encoder(texts):
        return [[1.0, 0.0] if t == "cat" else [0.0, 1.0] for t in texts]

    assert EmbeddingDistance(encoder).distance("cat", "cat") == pytest.approx(0.0)
    assert EmbeddingDistance(encoder, metric="euclidean").distance("cat", "dog") == pytest.approx(2 ** 0.5)
    ev = embedding_distance_scorer(encoder, output_key="o")
    assert ev({"o": "cat"}, {"o": "dog"})["score"] == pytest.approx(1.0)


def test_llm_judge_with_caller_supplied_model(ledger):
    make_dataset(ledger)
    seen = []

    def judge(messages, schema):
        seen.append((messages, schema))
        return {"score": 0.8, "explanation": "close enough"}

    scorer = LLMScorer(
        prompt_template=[("system", "You grade sums."), ("user", "Q: {input}\nA: {output}\nExpected: {expected}")],
        score_config=ContinuousScoreConfig(key="quality", description="How right"),
        model=judge,
    )
    results = assess(
        lambda inputs: {"sum": inputs["a"] + inputs["b"]},
        data="arith",
        scorers=[scorer],
        assessment_prefix="judge",
    )
    first = list(results)[0]["scores"]["results"][0]
    assert first.key == "quality" and first.score == 0.8 and first.comment == "close enough"
    messages, schema = seen[0]
    assert messages[0] == {"role": "system", "content": "You grade sums."}
    assert "Expected:" in messages[1]["content"]
    assert "score" in schema["required"]
    # The judge call is traced into the scorers project.
    assert all_runs(ledger, project="scorers", name="quality_judge")


def test_categorical_judge_validation():
    cfg = CategoricalScoreConfig(key="tone", choices=["polite", "rude"], description="Tone")
    from lindeman_trace.schemas import Run

    import datetime as dt
    import uuid

    rid = uuid.uuid4()
    run = Run(id=rid, name="r", kind="chain", start_time=dt.datetime.now(dt.timezone.utc), trace_id=rid,
              order_key="x", inputs={"q": "hi"}, outputs={"a": "hello"})
    good = LLMScorer(prompt_template="{input} {output}", score_config=cfg, model=lambda m, s: {"score": "polite"})
    assert good.score_run(run).value == "polite"
    bad = LLMScorer(prompt_template="{input} {output}", score_config=cfg, model=lambda m, s: {"score": "angry"})
    with pytest.raises(ValueError):
        bad.score_run(run)


def test_bedrock_judge_uses_forced_tool_use_on_fake_client():
    class FakeBedrock:
        def __init__(self):
            self.requests = []

        def converse(self, **request):
            self.requests.append(request)
            return {"output": {"message": {"content": [{"toolUse": {"toolUseId": "t", "name": "record_score", "input": {"score": 1, "explanation": "fine"}}}]}}}

    fake = FakeBedrock()
    model = bedrock_judge(fake, "anthropic.claude-3-5-haiku-20241022-v1:0")
    out = model([{"role": "system", "content": "grade"}, {"role": "user", "content": "x"}], {"type": "object"})
    assert out == {"score": 1, "explanation": "fine"}
    req = fake.requests[0]
    assert req["toolConfig"]["toolChoice"] == {"tool": {"name": "record_score"}}
    assert req["system"] == [{"text": "grade"}]
