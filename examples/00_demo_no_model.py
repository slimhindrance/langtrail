# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Try langtrail in one minute, with no model, no AWS account and no extras.

A small question-answering pipeline is recorded: a retriever, a tool, a
"local draft" model call and a "Bedrock polish" model call. The two model
calls are simulated so this runs anywhere, but they are recorded the same way
real ones are (provider, model, tokens, latency), so the viewer looks the
way it will for your own app. One request fails on purpose, so you can see
how errors are recorded.

    python examples/00_demo_no_model.py
    langtrail --db examples/demo.db serve      # then open http://127.0.0.1:8765
"""

import random
import time
from pathlib import Path

from langtrail import Ledger, ledger_context, record, step

DB = Path(__file__).with_name("demo.db")

DOCS = {
    "ledger": "A ledger is a book or file in which transactions are recorded in order.",
    "trace": "A trace is the full tree of steps that handled one request.",
    "token": "A token is the unit of text a language model reads and writes.",
}


@record("retriever")
def retrieve(question: str) -> list[str]:
    time.sleep(0.02)
    return [text for key, text in DOCS.items() if key in question.lower()]


@record("tool")
def word_count(text: str) -> int:
    return len(text.split())


@record("llm", name="ollama.chat", metadata={"provider": "ollama", "model": "llama3.1:8b"})
def local_draft(question: str, context: list[str]) -> dict:
    """Stands in for a local model call (wrap_ollama records these automatically)."""
    time.sleep(random.uniform(0.15, 0.3))
    answer = context[0] if context else "I don't know yet."
    return {
        "content": f"Draft: {answer}",
        "usage": {"input_tokens": 180 + 20 * len(context), "output_tokens": 42, "total_tokens": 222 + 20 * len(context)},
    }


@record(
    "llm",
    name="bedrock.converse",
    metadata={"provider": "amazon_bedrock", "model": "amazon.nova-pro-v1:0", "region": "us-east-2"},
)
def bedrock_polish(draft: str) -> dict:
    """Stands in for a Bedrock call (wrap_bedrock records these automatically)."""
    time.sleep(random.uniform(0.3, 0.5))
    if "don't know" in draft:
        raise RuntimeError("polish refused: the draft has no grounded answer")
    return {
        "content": draft.replace("Draft: ", ""),
        "usage": {
            "input_tokens": 260,
            "output_tokens": 38,
            "total_tokens": 298,
            "input_token_details": {"cache_read": 200},
        },
    }


@record(tags=["demo"])
def answer(question: str) -> str:
    context = retrieve(question)
    with step("draft", metadata={"stage": 1}):
        draft = local_draft(question, context)["content"]
    word_count(draft)
    return bedrock_polish(draft)["content"]


def main() -> None:
    ledger = Ledger(db_path=DB)
    with ledger_context(project="demo", ledger=ledger):
        for question in ["What is a ledger?", "What is a trace?", "Explain a token.", "Who won the 1987 cup?"]:
            try:
                print("→", answer(question))
            except RuntimeError as exc:
                print("✗", exc)
    ledger.flush()
    print(
        f"\nRecorded to {DB}. Now run:\n  langtrail --db {DB} projects\n  langtrail --db {DB} map demo\n"
        f"  langtrail --db {DB} serve     # then open http://127.0.0.1:8765/projects/demo/map"
    )


if __name__ == "__main__":
    main()
