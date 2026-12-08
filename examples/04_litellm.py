# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record LiteLLM calls, two ways: wrapping the module, or LiteLLM's callback hook.

Needs: pip install "lindeman-trace[litellm]" and whatever LiteLLM routes to. The
defaults use a local Ollama model; any LiteLLM model string works, e.g.
"bedrock/amazon.nova-lite-v1:0" or "hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct".

    python examples/04_litellm.py
    lindeman-trace traces litellm-example
"""

import os

import lindeman_trace  # import before litellm: keeps LiteLLM from downloading its price list

import litellm

from lindeman_trace import record
from lindeman_trace.integrations.litellm import LindemanTraceCallback
from lindeman_trace.wrappers import wrap_litellm

MODEL = os.environ.get("LITELLM_MODEL", "ollama/llama3.2")


# Option 1: wrap the module (or a litellm.Router) and call it as usual.
llm = wrap_litellm(litellm)


@record(project="litellm-example")
def ask_wrapped(question: str) -> str:
    response = llm.completion(model=MODEL, messages=[{"role": "user", "content": question}])
    return response.choices[0].message.content


# Option 2: register the callback. It records every LiteLLM call, including
# calls made by libraries you don't control and the LiteLLM proxy.
# (Use one option per call; calls already recorded by the wrapper are skipped.)
litellm.callbacks = [LindemanTraceCallback()]


@record(project="litellm-example")
def ask_with_callback(question: str) -> str:
    response = litellm.completion(model=MODEL, messages=[{"role": "user", "content": question}])
    return response.choices[0].message.content


if __name__ == "__main__":
    print(ask_wrapped("What is a ledger? One sentence."))
    print(ask_with_callback("Name three rivers."))
    lindeman_trace.default_ledger().flush()
