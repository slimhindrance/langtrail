# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record LiteLLM calls, two ways: wrapping the module, or LiteLLM's callback hook.

Needs: pip install "runledger[litellm]" and whatever LiteLLM routes to. The
defaults use a local Ollama model; any LiteLLM model string works, e.g.
"bedrock/amazon.nova-lite-v1:0" or "hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct".

    python examples/04_litellm.py
    runledger traces litellm-example
"""

import os

import runledger  # import before litellm: keeps LiteLLM from downloading its price list

import litellm

from runledger import record
from runledger.integrations.litellm import RunledgerCallback
from runledger.wrappers import wrap_litellm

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
litellm.callbacks = [RunledgerCallback()]


@record(project="litellm-example")
def ask_with_callback(question: str) -> str:
    response = litellm.completion(model=MODEL, messages=[{"role": "user", "content": question}])
    return response.choices[0].message.content


if __name__ == "__main__":
    print(ask_wrapped("What is a ledger? One sentence."))
    print(ask_with_callback("Name three rivers."))
    runledger.default_ledger().flush()
