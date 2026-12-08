# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record calls to a local Ollama model, with timings and tokens per second.

Needs: pip install "lindeman-trace[ollama]", Ollama running (`ollama serve`) and a
model pulled, e.g. `ollama pull llama3.2`. Set OLLAMA_MODEL to change it.

    python examples/02_ollama.py
    lindeman-trace traces ollama-example
"""

import os

import ollama

from lindeman_trace import record
from lindeman_trace.wrappers import wrap_ollama

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

client = wrap_ollama(ollama.Client())  # ollama.AsyncClient() and the ollama module work too


@record(project="ollama-example")
def chat(question: str) -> str:
    response = client.chat(model=MODEL, messages=[{"role": "user", "content": question}])
    return response["message"]["content"]


@record(project="ollama-example")
def chat_streaming(question: str) -> str:
    parts = []
    for chunk in client.chat(model=MODEL, messages=[{"role": "user", "content": question}], stream=True):
        parts.append(chunk["message"]["content"])
    return "".join(parts)


@record(project="ollama-example")
def embed(texts: list[str]) -> int:
    response = client.embed(model=MODEL, input=texts)
    return len(response["embeddings"])


if __name__ == "__main__":
    print(chat("What is a ledger? One sentence."))
    print(chat_streaming("Name three colours."))
    print(embed(["first text", "second text"]), "embeddings")
