# runledger

A local-only record of what your LLM code did. runledger records function calls, model calls and LangChain runs into a SQLite file on your machine, and shows them in a viewer served on `127.0.0.1`.

Created by Chris Lindeman.

The main pieces:

- `@record` records each call of a function as a run; `step(...)` records a block of code as a run.
- `ledger_context(...)` sets the project, tags, metadata, parent or `Ledger` for a block; `current_run()` returns the run currently executing.
- `RunNode` is a run being built in memory; `Ledger` is the handle on the SQLite store (`default_ledger()` returns the shared one).
- The wrappers record calls to Bedrock, Ollama, OpenAI-compatible servers, vLLM, LiteLLM and the Anthropic SDK.
- `assess(...)` runs a function over a dataset and scores the results.

Each run is stored with its `kind` (`chain`, `llm`, `tool`, `retriever`, `embedding`, `prompt` or `parser`), its `parent_id`, its `trace_id` and an `order_key` that sorts the runs of a trace in execution order. Token counts are kept under `usage`, and model calls record `provider`, `model`, `model_type`, `temperature`, `max_tokens` and `stop` in their metadata.

**Nothing leaves the machine.** runledger makes no network calls. It sends no telemetry, makes no `/info` call, loads no CDN assets in its HTML and has no default hosted model. Anything that needs a model, such as an LLM-as-judge scorer or an embedding encoder, is a callable you supply. There is an optional helper for a Bedrock client that you create yourself.

## Install

```bash
uv venv && uv pip install -e .            # no runtime dependencies
uv pip install -e '.[bedrock]'            # boto3, for your own Bedrock client
uv pip install -e '.[dev]'                # pytest, pytest-asyncio, langchain-core
```

Optional extras install the SDKs you wrap: `bedrock`, `anthropic`, `ollama`, `openai`, `litellm`, `vllm`, `langchain`. runledger never imports them at `import runledger`.

## Quick start

### Amazon Bedrock

```python
import boto3
from runledger import record
from runledger.wrappers import wrap_bedrock

bedrock = wrap_bedrock(boto3.client("bedrock-runtime", region_name="eu-west-1"))

@record
def answer(question: str) -> str:
    resp = bedrock.converse(
        modelId="eu.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": question}]}],
    )
    return resp["output"]["message"]["content"][0]["text"]

answer("What is a ledger?")
```

`wrap_bedrock` traces `converse`, `converse_stream`, `invoke_model` and `invoke_model_with_response_stream`. Each call is recorded as an `llm` (or `embedding`) run with `provider="amazon_bedrock"`. A run records:

- the model id, the base model, and the inference profile or ARN
- the region
- tokens, including `cacheReadInputTokens` and `cacheWriteInputTokens`
- `metrics.latencyMs`, the stop reason, `toolUse` blocks, reasoning content and the guardrail trace

`invoke_model` request and response bodies are parsed for these families:

- Anthropic
- Amazon Nova, Titan text and Titan embeddings
- Meta Llama
- Mistral
- Cohere Command and Embed
- OpenAI-style models (DeepSeek, gpt-oss, Qwen)

Other models are stored as raw JSON. For `converse_stream`, only the inner `resp["stream"]` is replaced; the response dict is otherwise the one boto3 returned. After `invoke_model`, the response `body` can still be read, and `seek(0)` makes it readable again.

### Ollama

```python
import ollama
from runledger.wrappers import wrap_ollama

client = wrap_ollama(ollama.Client())          # or ollama.AsyncClient(), or the ollama module
client.chat(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
for chunk in client.chat(model="qwen3:8b", messages=[...], stream=True):
    ...
```

`wrap_ollama` traces `chat`, `generate`, `embed` and `embeddings`, with or without streaming. `prompt_eval_count` and `eval_count` are recorded as input and output tokens.

A run's metadata also records:

- the timing fields in nanoseconds (`ollama_total_duration_ns`, `ollama_load_duration_ns`, `ollama_prompt_eval_duration_ns`, `ollama_eval_duration_ns`)
- derived `tokens_per_second` and `prompt_tokens_per_second`
- `model`, `options`, `keep_alive`, `done_reason`, tool calls, `thinking` and the host

### Local OpenAI-compatible servers (vLLM, llama.cpp, LM Studio, ...)

```python
from openai import OpenAI
from runledger.wrappers import wrap_openai_compatible

client = wrap_openai_compatible(OpenAI(base_url="http://localhost:8000/v1", api_key="unused"), provider="vllm")
client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[...])
```

`chat.completions.create` is traced, sync and async, with and without streaming. The `provider` argument is stored as the run's `provider`: use `"vllm"` for a vLLM server, and anything else for other servers (the default is `"local"`). The run also records:

- the server host (`server_host`)
- `reasoning_content`, tool calls, and cached prompt tokens
- llama.cpp `timings`, as tokens per second

### vLLM offline (`vllm.LLM`)

```python
from vllm import LLM, SamplingParams
from runledger.wrappers import wrap_vllm

llm = wrap_vllm(LLM(model="meta-llama/Llama-3.1-8B-Instruct"))
llm.generate(["a", "b", "c"], SamplingParams(temperature=0.2, max_tokens=64))
```

Run layout:

- **A single prompt** (or a single conversation for `chat()`) becomes one `llm` run named `vllm.generate` (or `vllm.chat`).
- **A batch** becomes one `chain` run named `vllm.batch`, with one `llm` child per prompt. The children's start and end times come from `RequestOutput.metrics`, so the timeline shows when each request was actually served.

Each `llm` run records:

- the model and the `SamplingParams` (temperature, top_p, top_k, max_tokens, n, stop, seed)
- prompt tokens (`len(prompt_token_ids)`) and output tokens, summed over the `n` completions
- `finish_reason`
- time to first token, tokens per second and latency, from `RequestOutput.metrics`

`provider` is `"vllm"`. For a vLLM *server*, use `wrap_openai_compatible(client, provider="vllm")`.

### LiteLLM

```python
import litellm
from runledger.wrappers import wrap_litellm

wrap_litellm(litellm)              # or a litellm.Router instance
litellm.completion(model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0", messages=[...])
```

There are two ways to trace LiteLLM; use one, not both, for the same calls:

- **`wrap_litellm`** traces `completion`, `acompletion`, `text_completion`, `embedding` and `aembedding` on the module or a Router. Streams, sync or async, are reduced to one final message.
- **`RunledgerCallback`** is a LiteLLM `CustomLogger`. It works for SDK calls and for the LiteLLM proxy. A call made inside `@record` code becomes a child of that run, even though LiteLLM runs callbacks on other threads. It skips calls already traced by `wrap_litellm`.

  ```python
  from runledger.integrations.litellm import RunledgerCallback
  litellm.callbacks = [RunledgerCallback()]
  # proxy config.yaml:  litellm_settings: { callbacks: runledger.integrations.litellm.runledger_callback }
  ```

Both record:

- the requested model
- the provider and model resolved from the `provider/model` prefix, stored as `provider` (`bedrock` → `amazon_bedrock`, `hosted_vllm` → `vllm`, `ollama_chat` → `ollama`)
- the `api_base` host
- usage, including `cached_tokens` and `cache_creation_input_tokens`
- latency, `finish_reason`, tool calls and `reasoning_content`
- any Router retry and fallback fields that LiteLLM exposes

runledger records no cost: these models are local or flat-rate.

> **LiteLLM's price-list download:** LiteLLM downloads its model price list from the internet when it is imported. `import runledger` sets `LITELLM_LOCAL_MODEL_COST_MAP=True` (unless you already set it), which makes LiteLLM use the copy bundled with the package instead. This only works if **runledger is imported before litellm**:
>
> ```python
> import runledger          # first
> import litellm
> ```
>
> If something else imports litellm first, set `LITELLM_LOCAL_MODEL_COST_MAP=True` in your shell or `.env`. *Unverified:* litellm was not installed where this was written, so the variable name was not checked against litellm's source.

### Anthropic SDK

`wrap_anthropic(client)` traces `messages.create`, including `stream=True`, on `Anthropic`, `AsyncAnthropic` and `AnthropicBedrock`. The Bedrock variants are recorded with `provider="amazon_bedrock"`. `messages.stream()` is not traced.

### LangChain

`RunledgerTracer` is a `langchain_core` tracer that writes every LangChain step to runledger's local store, including the step's ids, `trace_id`, `parent_id`, `order_key`, inputs, outputs, errors, events, tags, metadata and token usage. The steps it covers are chains, LLMs and chat models, tools, retrievers, prompts and parsers. `tracing()` attaches the tracer to every LangChain call inside the block:

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from runledger.integrations.langchain import tracing

# ChatOpenAI pointed at a local Ollama (or vLLM: http://localhost:8000/v1, or a LiteLLM proxy)
llm = ChatOpenAI(base_url="http://localhost:11434/v1", api_key="unused", model="llama3.2")
chain = ChatPromptTemplate.from_template("Summarise: {text}") | llm

with tracing(project="summaries"):
    chain.invoke({"text": "..."})
```

```python
from langchain_aws import ChatBedrockConverse
from runledger.integrations.langchain import RunledgerTracer

llm = ChatBedrockConverse(model="eu.anthropic.claude-sonnet-4-20250514-v1:0", region_name="eu-west-1")
llm.invoke("hi", config={"callbacks": [RunledgerTracer()]})
```

`ChatOllama` and `ChatLiteLLM` work the same way. Token usage comes from LangChain's `AIMessage.usage_metadata`, including cache tokens, with `llm_output` and `generation_info` as fallbacks, and is stored as `usage`. `provider`, `model` and the other model settings come from LangChain's own run metadata, whose `ls_`-prefixed keys are renamed on the way in. LangChain's `dotted_order`, `parent_run_id` and `run_type` are stored as `order_key`, `parent_id` and `kind`.

Nesting works in both directions: a chain invoked inside a `@record` function is a child of that run, and a `@record` function called inside a runnable nests under the LangChain run.

> If `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is `true`, **LangChain itself** will also send traces off the machine to its hosted tracing service. `RunledgerTracer` warns about this when it is created. Unset those variables, or set them to `false`, to keep traces local.

## Viewing the record

```bash
runledger serve [--port 8765]            # http://127.0.0.1:8765, bound to localhost only
runledger export <trace_id> -o trace.html
runledger projects
runledger traces <project> [--errors] [--name NAME] [--tag TAG] [--limit N]
runledger show <trace_id>                # text tree
runledger prune --older-than 30          # delete whole traces older than 30 days
```

All commands accept `--db PATH`. The viewer has these pages:

- **Projects:** run, error and token counts and the date range for each project, plus usage per provider and model across all projects.
- **A project's traces:** newest first, filterable by name, tag or errors. Each project page has a per-model table (calls, input, output and cache tokens, average latency, average tokens/sec), so Bedrock and local models can be compared side by side.
- **A trace:** a collapsible tree in `order_key` with a timeline bar per run. Each run shows its inputs and outputs (with chat messages rendered), error, metadata, tags, events, provider, model, tokens, cache tokens, latency, tokens/sec and feedback.
- **Datasets and assessments:** per-scorer scores.

Pages use inline CSS only, light and dark through `prefers-color-scheme`, and are print-friendly. All stored content is escaped. The server checks the `Host` header, to block DNS-rebinding attacks, and sends a strict CSP.

## Assessment

```python
from runledger import default_ledger
from runledger.assessment import assess, LLMScorer, ContinuousScoreConfig, bedrock_judge

ledger = default_ledger()
ledger.create_dataset("qa")
ledger.create_examples(inputs=[{"q": "2+2"}], outputs=[{"a": "4"}], dataset_name="qa")

judge = LLMScorer(
    prompt_template="Question: {input}\nAnswer: {output}\nExpected: {expected}\nScore 0-1.",
    score_config=ContinuousScoreConfig(key="correctness"),
    model=bedrock_judge(wrap_bedrock(boto3.client("bedrock-runtime")), "eu.anthropic.claude-3-5-haiku-20241022-v1:0"),
)
results = assess(my_app, data="qa", scorers=[judge], assessment_prefix="v1")
```

Scorers can take `(run, example)` or any of `inputs`, `outputs`, `expected_outputs`, `run` and `example` by name. Built-in scorers:

- `exact_match`
- `edit_distance_scorer`: Levenshtein, Damerau-Levenshtein, Jaro(-Winkler), Hamming and Indel
- `embedding_distance_scorer`, with an encoder you supply (`bedrock_titan_encoder` takes your Bedrock client)
- `LLMScorer`, with a model callable

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `RUNLEDGER_TRACING` | on | `false` disables recording |
| `RUNLEDGER_PROJECT` | `default` | project for root runs |
| `RUNLEDGER_DB` | `~/.runledger/runledger.db` | database file (also `Ledger(db_path=...)`) |
| `RUNLEDGER_SAMPLING_RATE` | `1.0` | fraction of traces kept (whole traces, never partial) |
| `RUNLEDGER_HIDE_INPUTS` / `RUNLEDGER_HIDE_OUTPUTS` / `RUNLEDGER_HIDE_METADATA` | off | store `{}` instead |

`Ledger(hide_inputs=..., hide_outputs=...)` also accepts callables. A callable that raises stores `{}`. Environment variables are not copied into metadata. Each run records a small runtime block instead: the Python version, the platform, the runledger version, and the git commit, read from `.git` without a subprocess.

Writes go through a background thread. Call `Ledger.flush()` before reading in the same process. Pending writes are also flushed at exit. The database uses WAL mode and is created with `0600` permissions.

## Behavior notes

**Local only.** There is no API key, no server and no network.

**Recording:**

- An error raised while consuming an async stream is recorded on the run.
- A failing `transform_inputs` or `transform_outputs` hook never leaves a run unended. The raw value is stored and the hook's error goes into metadata.
- `transform_outputs` also applies to streams combined with `combine_stream`.
- Generators closed early, and streams abandoned without being closed, still end their run.
- Anthropic cache tokens are counted as input tokens. `input_tokens` is the sum of uncached, cache-read and cache-write tokens, and the two cache counts are kept separately in `input_token_details`.
- Sampling is decided per trace, using the trace id, for both start and end records, so a trace is never stored in part.
- Environment variables are read on every use, not memoised.
- Model-call runs are named after the call: `bedrock.converse`, `bedrock.converse_stream`, `bedrock.invoke_model`, `bedrock.invoke_model_with_response_stream`, `ollama.chat`, `ollama.generate`, `ollama.embed`, `openai_compatible.chat.completions`, `litellm.completion`, `litellm.text_completion`, `litellm.embedding`, `vllm.generate`, `vllm.chat`, `vllm.batch`, `anthropic.messages` and `anthropic_bedrock.messages`.

**Assessment:**

- Summary scorers that raise produce error feedback.
- Passing a list as `data` to `assess` creates a dataset.
- Token totals per project count `llm` runs only, so parent chains are not double-counted. The per-model table also includes `embedding` runs.

**Not implemented:**

- sharing, annotation queues, a prompt hub, rules and online scorers
- OTEL export
- comparative (pairwise) assessment, re-scoring stored assessments, and async `assess`
- a pytest plugin
- replicas, an anonymizer, and dataset versioning

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/python -m pytest
```

The tests use fake clients only; no test contacts AWS, a model server or any tracing service.

## License

runledger is licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE). Redistributions must keep the [NOTICE](NOTICE) file, as section 4(d) of the license requires.

Created by Chris Lindeman.
