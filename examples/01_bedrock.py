# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record Amazon Bedrock calls: converse, converse_stream and invoke_model.

Needs: pip install "lindeman-trace[bedrock]", AWS credentials (aws login / a profile),
and access to the model in your Region. Set BEDROCK_MODEL_ID to change the model.

    python examples/01_bedrock.py
    lindeman-trace traces bedrock-example
"""

import json
import os

import boto3

from lindeman_trace import record
from lindeman_trace.wrappers import wrap_bedrock

MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

# Wrap the client once; use it exactly as you would the plain boto3 client.
bedrock = wrap_bedrock(boto3.client("bedrock-runtime"))


@record(project="bedrock-example")
def ask(question: str) -> str:
    response = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": "Answer in one sentence."}],
        messages=[{"role": "user", "content": [{"text": question}]}],
        inferenceConfig={"maxTokens": 200, "temperature": 0.2},
    )
    return response["output"]["message"]["content"][0]["text"]


@record(project="bedrock-example")
def ask_streaming(question: str) -> str:
    response = bedrock.converse_stream(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": question}]}],
    )
    parts = []
    for event in response["stream"]:  # the stream is recorded as you read it
        delta = event.get("contentBlockDelta", {}).get("delta", {})
        if "text" in delta:
            parts.append(delta["text"])
    return "".join(parts)


@record(project="bedrock-example")
def ask_invoke_model(question: str) -> str:
    """invoke_model uses each model family's own body format (Nova shown here)."""
    response = bedrock.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps({"messages": [{"role": "user", "content": [{"text": question}]}],
                         "inferenceConfig": {"maxTokens": 200}}),
    )
    body = json.loads(response["body"].read())  # still readable after lindeman-trace recorded it
    return body["output"]["message"]["content"][0]["text"]


if __name__ == "__main__":
    print(ask("What is a ledger?"))
    print(ask_streaming("Name three kinds of trees."))
    print(ask_invoke_model("What is 2 + 2?"))
