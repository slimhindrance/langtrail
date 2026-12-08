# lindeman-trace examples

Run each script from the repository root. Every script records into a lindeman-trace database and prints the command to view it. The two that need no model write to `examples/*.db` (git ignores these). The others use the default database, `~/.lindeman-trace/traces.db`.

```bash
pip install -e .                 # from the repository root; add extras as listed below
python examples/00_demo_no_model.py
lindeman-trace --db examples/demo.db serve      # http://127.0.0.1:8765
```

| Script | What it shows | Install | Also needs | View with |
|---|---|---|---|---|
| `00_demo_no_model.py` | Nested steps (`@record`, `step()`), a retriever and a tool, simulated local and Bedrock model calls with tokens, and one failed request | nothing | nothing | `lindeman-trace --db examples/demo.db serve` |
| `01_bedrock.py` | `converse`, `converse_stream` and `invoke_model` through `wrap_bedrock` | `pip install -e ".[bedrock]"` | AWS credentials and model access in your Region; `BEDROCK_MODEL_ID` (default `amazon.nova-lite-v1:0`) | `lindeman-trace traces bedrock-example` |
| `02_ollama.py` | Chat, streaming chat and embeddings through `wrap_ollama`, with Ollama's timings and tokens per second | `pip install -e ".[ollama]"` | `ollama serve` and `ollama pull llama3.2` (or set `OLLAMA_MODEL`) | `lindeman-trace traces ollama-example` |
| `03_vllm.py server` | A vLLM server through `wrap_openai_compatible(..., provider="vllm")` | `pip install -e ".[openai]"` | `vllm serve Qwen/Qwen2.5-1.5B-Instruct`; `VLLM_MODEL`, `VLLM_BASE_URL` | `lindeman-trace traces vllm-example` |
| `03_vllm.py offline` | A `vllm.LLM` batch through `wrap_vllm`: one batch run with a child per prompt | `pip install -e ".[vllm]"` | a GPU vLLM supports | `lindeman-trace traces vllm-example` |
| `04_litellm.py` | LiteLLM recorded two ways: `wrap_litellm` and the `LindemanTraceCallback` hook | `pip install -e ".[litellm]"` | any model LiteLLM can reach; `LITELLM_MODEL` (default `ollama/llama3.2`) | `lindeman-trace traces litellm-example` |
| `05_langchain.py` | A prompt, model and parser chain, nested under a `@record` function and recorded with `tracing()` | `pip install -e ".[langchain]" langchain-openai` | a local OpenAI-compatible server; `LOCAL_BASE_URL`, `LOCAL_MODEL` | `lindeman-trace traces langchain-example` |
| `06_assess.py` | Scoring a function against a dataset with `assess()`, using built-in and custom scorers | nothing | nothing | `lindeman-trace --db examples/assess.db serve` |

Notes:

- **LiteLLM** downloads its model price list from the internet when it is imported, unless `LITELLM_LOCAL_MODEL_COST_MAP=True` is set. `import lindeman_trace` sets it for you, but only if lindeman-trace is imported before litellm, as in `04_litellm.py`.
- **LangChain** also sends every step to LangSmith's servers if `LANGSMITH_TRACING=true` is set. Leave it unset; lindeman-trace warns you if it finds it set.
- Every example is run by `tests/test_examples.py` against fake SDK modules, so the code shown here stays in step with the library.
