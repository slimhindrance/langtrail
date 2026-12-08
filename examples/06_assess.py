# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Score an app against a dataset with assess(), then compare runs in the viewer.

Runs as-is with no model: the app under test is a plain function and the
scorers are local. To judge with a model instead, see the LLMScorer note at
the bottom.

    python examples/06_assess.py
    lindeman-trace --db examples/assess.db serve      # Datasets → qa-basics
"""

from pathlib import Path

from lindeman_trace import Ledger
from lindeman_trace.assessment import assess, edit_distance_scorer, exact_match

ledger = Ledger(db_path=Path(__file__).with_name("assess.db"))

if not any(d.name == "qa-basics" for d in ledger.list_datasets()):
    ledger.create_dataset("qa-basics", description="Small arithmetic and capital-city questions")
    ledger.create_examples(
        inputs=[{"question": "2 + 2"}, {"question": "Capital of France"}, {"question": "Capital of Japan"}],
        outputs=[{"answer": "4"}, {"answer": "Paris"}, {"answer": "Tokyo"}],
        dataset_name="qa-basics",
    )


def my_app(inputs: dict) -> dict:
    """The thing being tested. In your project, call your real pipeline here."""
    known = {"2 + 2": "4", "Capital of France": "Paris", "Capital of Japan": "Kyoto"}
    return {"answer": known.get(inputs["question"], "unknown")}


def answered(outputs: dict) -> bool:
    """A custom scorer: any function taking inputs/outputs/expected_outputs by name."""
    return outputs["answer"] != "unknown"


results = assess(
    my_app,
    data="qa-basics",
    scorers=[exact_match, edit_distance_scorer(), answered],
    assessment_prefix="baseline",
    ledger=ledger,
)
ledger.flush()

for row in results.to_rows():
    scores = {k.removeprefix("feedback."): v for k, v in row.items() if k.startswith("feedback.")}
    print(f'{row["inputs.question"]:<18} → {row["outputs.answer"]:<6} {scores}')

# To judge with a model on Bedrock instead of string matching:
#   import boto3
#   from lindeman_trace.assessment import LLMScorer, ContinuousScoreConfig, bedrock_judge
#   from lindeman_trace.wrappers import wrap_bedrock
#   judge = LLMScorer(
#       prompt_template="Question: {input}\nAnswer: {output}\nExpected: {expected}\nScore 0-1.",
#       score_config=ContinuousScoreConfig(key="correctness"),
#       model=bedrock_judge(wrap_bedrock(boto3.client("bedrock-runtime")), "amazon.nova-lite-v1:0"),
#   )
#   assess(my_app, data="qa-basics", scorers=[judge], ledger=ledger)
