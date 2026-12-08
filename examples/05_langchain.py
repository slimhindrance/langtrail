# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Record a LangChain chain: prompt, model and parser steps, with token usage.

Needs: pip install "runledger[langchain]" langchain-openai, and a local
OpenAI-compatible server. The default is Ollama's (http://localhost:11434/v1);
for vLLM use http://localhost:8000/v1. ChatBedrockConverse, ChatOllama and
ChatLiteLLM are recorded the same way.

Leave LANGSMITH_TRACING unset, or LangChain will also send every step to
LangSmith's servers. runledger warns you if it is set.

    python examples/05_langchain.py
    runledger traces langchain-example
"""

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from runledger import record
from runledger.integrations.langchain import tracing

model = ChatOpenAI(
    base_url=os.environ.get("LOCAL_BASE_URL", "http://localhost:11434/v1"),
    api_key="unused",
    model=os.environ.get("LOCAL_MODEL", "llama3.2"),
)
chain = (
    ChatPromptTemplate.from_messages([("system", "Answer in one sentence."), ("user", "{question}")])
    | model
    | StrOutputParser()
)


@record
def answer(question: str) -> str:
    # LangChain steps inside a @record function nest under it.
    return chain.invoke({"question": question})


if __name__ == "__main__":
    # Everything LangChain runs inside this block is recorded.
    with tracing(project="langchain-example"):
        print(answer("What is a ledger?"))
        print(chain.invoke({"question": "Name three oceans."}))
