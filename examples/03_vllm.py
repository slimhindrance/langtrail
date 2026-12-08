# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record vLLM, either as a server (OpenAI-compatible API) or offline (vllm.LLM).

Server mode needs: pip install "lindeman-trace[openai]" and a vLLM server, e.g.
    vllm serve Qwen/Qwen2.5-1.5B-Instruct          # listens on http://localhost:8000/v1
Offline mode needs: pip install "lindeman-trace[vllm]" and a GPU vLLM supports.

    python examples/03_vllm.py server      # or: offline
    lindeman-trace traces vllm-example
"""

import os
import sys

from lindeman_trace import record

MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")


def server_mode() -> None:
    from openai import OpenAI

    from lindeman_trace.wrappers import wrap_openai_compatible

    # provider="vllm" files these calls under vLLM in the viewer's per-model totals.
    client = wrap_openai_compatible(OpenAI(base_url=BASE_URL, api_key="unused"), provider="vllm")

    @record(project="vllm-example")
    def ask(question: str) -> str:
        response = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": question}], max_tokens=128
        )
        return response.choices[0].message.content

    @record(project="vllm-example")
    def ask_streaming(question: str) -> str:
        stream = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": question}], stream=True
        )
        return "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)

    print(ask("What is a ledger? One sentence."))
    print(ask_streaming("Name three planets."))


def offline_mode() -> None:
    from vllm import LLM, SamplingParams

    from lindeman_trace.wrappers import wrap_vllm

    llm = wrap_vllm(LLM(model=MODEL))

    @record(project="vllm-example")
    def batch(prompts: list[str]) -> list[str]:
        # A batch is recorded as one vllm.batch run with an llm child per prompt.
        outputs = llm.generate(prompts, SamplingParams(temperature=0.2, max_tokens=64))
        return [o.outputs[0].text for o in outputs]

    print(batch(["The capital of France is", "A ledger is", "Two plus two is"]))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "server"
    offline_mode() if mode == "offline" else server_mode()
