# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""LLM-as-judge with a caller-supplied model callable (plus an optional Bedrock helper).

``model(messages, schema)`` receives ``[{"role", "content"}, ...]`` and a JSON
schema for the score, and returns a dict (or a JSON string) matching it.
"""

from __future__ import annotations

import dataclasses
import json
import re
import uuid
from typing import Any, Callable, Optional, Union

from lindeman_trace.assessment.scorer import Score, Scorer
from lindeman_trace.capture import record
from lindeman_trace.schemas import Example, Run

ModelFn = Callable[[list, dict], Any]
_VAR = re.compile(r"\{(\w+)\}")


@dataclasses.dataclass
class CategoricalScoreConfig:
    key: str
    choices: list
    description: str
    include_explanation: bool = False
    explanation_description: Optional[str] = None


@dataclasses.dataclass
class ContinuousScoreConfig:
    key: str
    description: str
    min: float = 0
    max: float = 1
    include_explanation: bool = False
    explanation_description: Optional[str] = None


ScoreConfig = Union[CategoricalScoreConfig, ContinuousScoreConfig]


def score_schema(config: ScoreConfig) -> dict:
    if isinstance(config, CategoricalScoreConfig):
        score: dict = {"type": "string", "enum": list(config.choices), "description": config.description}
    else:
        score = {"type": "number", "minimum": config.min, "maximum": config.max, "description": config.description}
    properties: dict = {"score": score}
    required = ["score"]
    if config.include_explanation:
        properties["explanation"] = {
            "type": "string",
            "description": config.explanation_description or "The explanation for the score.",
        }
        required.append("explanation")
    return {"title": config.key, "description": config.description, "type": "object", "properties": properties, "required": required}


def _single_value(data: Optional[dict], what: str) -> Any:
    data = data or {}
    if len(data) != 1:
        raise ValueError(f"{what} has {len(data)} keys; pass map_variables to choose the value")
    return next(iter(data.values()))


class LLMScorer(Scorer):
    """Judge runs with a model you supply. ``{input}``, ``{output}``, ``{expected}`` fill from the run/example."""

    def __init__(
        self,
        *,
        prompt_template: Union[str, list[tuple[str, str]]],
        score_config: ScoreConfig,
        model: ModelFn,
        map_variables: Optional[Callable[[Run, Optional[Example]], dict]] = None,
    ) -> None:
        if not callable(model):
            raise TypeError("model must be a callable(messages, schema) -> dict")
        self.template = [("user", prompt_template)] if isinstance(prompt_template, str) else list(prompt_template)
        self.score_config = score_config
        self.model = model
        self.map_variables = map_variables
        self.name = score_config.key
        self.schema = score_schema(score_config)
        variables = {v for _, text in self.template for v in _VAR.findall(text)}
        if variables - {"input", "output", "expected"} and map_variables is None:
            raise ValueError(f"Template uses {sorted(variables)}; pass map_variables for the extra ones")
        self._variables = variables
        self._judge = record(name=f"{self.name}_judge", kind="chain")(self._call_model)

    def _call_model(self, messages: list, schema: dict) -> Any:
        return self.model(messages, schema)

    def _values(self, run: Run, example: Optional[Example]) -> dict:
        if self.map_variables is not None:
            return dict(self.map_variables(run, example))
        values: dict = {}
        if "input" in self._variables:
            values["input"] = _single_value(run.inputs, "run.inputs")
        if "output" in self._variables:
            values["output"] = _single_value(run.outputs, "run.outputs")
        if "expected" in self._variables:
            values["expected"] = _single_value(example.outputs if example else None, "example.outputs")
        return values

    def build_messages(self, run: Run, example: Optional[Example]) -> list:
        values = self._values(run, example)

        def fill(text: str) -> str:
            return _VAR.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text)

        return [{"role": role, "content": fill(text)} for role, text in self.template]

    def score_run(
        self, run: Run, example: Optional[Example] = None, scorer_run_id: Optional[uuid.UUID] = None
    ) -> Score:
        messages = self.build_messages(run, example)
        extra = {"run_id": scorer_run_id} if scorer_run_id else {}
        raw = self._judge(messages, self.schema, lindeman_trace_extra=extra)
        if isinstance(raw, str):
            raw = json.loads(raw)
        if hasattr(raw, "model_dump"):
            raw = raw.model_dump()
        if not isinstance(raw, dict) or "score" not in raw:
            raise ValueError(f"Judge returned {raw!r}; expected an object with 'score'")
        comment = raw.get("explanation")
        if isinstance(self.score_config, CategoricalScoreConfig):
            if raw["score"] not in self.score_config.choices:
                raise ValueError(f"Judge chose {raw['score']!r}, not one of {self.score_config.choices}")
            return Score(key=self.name, value=raw["score"], comment=comment, source_run_id=scorer_run_id)
        score = float(raw["score"])
        if not self.score_config.min <= score <= self.score_config.max:
            raise ValueError(f"Judge score {score} outside [{self.score_config.min}, {self.score_config.max}]")
        return Score(key=self.name, score=score, comment=comment, source_run_id=scorer_run_id)


def bedrock_judge(
    bedrock_client: Any,
    model_id: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> ModelFn:
    """A judge model backed by a boto3 ``bedrock-runtime`` client you create (Converse + forced tool use).

    lindeman-trace does not create AWS clients or credentials; pass your own client
    (wrap it with ``wrap_bedrock`` to trace the judge calls as well).
    """

    def model(messages: list, schema: dict) -> dict:
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        convo = [
            {"role": "assistant" if m["role"] in ("assistant", "ai") else "user", "content": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        request: dict = {
            "modelId": model_id,
            "messages": convo,
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": "record_score",
                            "description": "Record the score for this assessment.",
                            "inputSchema": {"json": schema},
                        }
                    }
                ],
                "toolChoice": {"tool": {"name": "record_score"}},
            },
        }
        if system:
            request["system"] = system
        resp = bedrock_client.converse(**request)
        for block in resp["output"]["message"]["content"]:
            if "toolUse" in block:
                return block["toolUse"]["input"]
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        return json.loads(text)

    return model
