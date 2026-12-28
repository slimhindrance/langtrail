# langtrail

**A local-first record of what your LLM code did.** langtrail records function calls, model calls and LangChain runs into a SQLite file on your machine and shows them in a viewer served on `127.0.0.1`. It works with Amazon Bedrock, Ollama, vLLM, LiteLLM, any OpenAI-compatible local server, LangChain and the Anthropic SDK.

**Nothing leaves the machine unless you send it.** By default langtrail makes no network calls: no telemetry, no account, no API key, no CDN assets in its pages and no default hosted model. The one exception is opt-in: run a [collector](#share-one-record-across-hosts-optional), give a ledger its address, and that ledger also sends its records there and nowhere else.

![A trace in the langtrail viewer: a chain with a retriever, a local Ollama call and a Bedrock call on a timeline](https://raw.githubusercontent.com/slimhindrance/langtrail/v0.2.0/docs/images/trace.png)

![A project page: token totals per provider and model, and the traces, newest first](https://raw.githubusercontent.com/slimhindrance/langtrail/v0.2.0/docs/images/project.png)

## Try it in one minute

No model, AWS account or extras needed. The demo simulates a small pipeline with a local model call and a Bedrock call, plus one request that fails on purpose:

```bash
git clone https://github.com/slimhindrance/langtrail.git && cd langtrail
python -m venv .venv && source .venv/bin/activate     # or: uv venv && source .venv/bin/activate
pip install -e .
python examples/00_demo_no_model.py
langtrail --db examples/demo.db serve                 # open http://127.0.0.1:8765
```

## Install in your project

```bash
pip install "langtrail[bedrock,ollama] @ git+https://github.com/slimhindrance/langtrail.git@v0.2.0"
```

The `@v0.2.0` pins a release, so your app doesn't change when the repository does; see [Releases](https://github.com/slimhindrance/langtrail/releases) for the latest. Each release also has a wheel attached that pip can install directly.

langtrail has no required dependencies. Extras install the SDKs you want to record: `bedrock`, `ollama`, `openai` (for vLLM servers and other OpenAI-compatible servers), `vllm`, `litellm`, `langchain`, `anthropic`. In `requirements.txt` or `pyproject.toml`, use the same `langtrail[...] @ git+https://...` line. Python 3.11 or newer.

### On a machine without internet access

langtrail is a single pure-Python wheel with nothing else to bring along, so it can be carried to a machine that cannot reach PyPI or GitHub:

```bash
pip download langtrail --no-deps -d wheels/                  # on a connected machine; add ==X.Y.Z to pin
pip hash wheels/langtrail-*.whl                              # a SHA-256 to record, if your transfer process wants one
pip install --no-index --find-links wheels/ langtrail        # on the target machine, after moving wheels/ across
```

The extras only name the SDK you want to record. Install that SDK from your internal package index as you normally would; `wrap_bedrock`, `wrap_ollama` and the others work with whatever version is already there.

## Use it in your app

**1. Wrap your model clients once**, where your app sets them up, and use them as before:

```python
import langtrail                          # import before litellm, if you use it
import boto3, ollama
from langtrail.wrappers import wrap_bedrock, wrap_ollama

bedrock = wrap_bedrock(boto3.client("bedrock-runtime"))
local = wrap_ollama(ollama.Client())
```

**2. Mark your own functions with `@record`.** Each call becomes a run; calls inside it become its children, so one request reads as one tree:

```python
from langtrail import record, step

@record(project="my-app")
def handle(question: str) -> str:
    docs = search(question)
    with step("draft"):                   # record a block of code as its own run
        draft = local.chat(model="llama3.2", messages=[{"role": "user", "content": question}])
    reply = bedrock.converse(
        modelId="amazon.nova-lite-v1:0",
        messages=[{"role": "user", "content": [{"text": draft["message"]["content"]}]}],
    )
    return reply["output"]["message"]["content"][0]["text"]

@record("retriever")                      # kind: chain (default), llm, tool, retriever, ...
def search(question: str) -> list[str]: ...
```

Async functions, generators and streams work the same way.

**3. Read the record:**

```bash
langtrail projects                        # runs, errors and tokens per project
langtrail traces my-app                   # recent traces
langtrail map my-app                      # which component calls which, with counts, time and tokens
langtrail show <trace_id>                 # one trace as a tree in the terminal
langtrail serve                           # the viewer, at http://127.0.0.1:8765
langtrail export <trace_id> -o trace.html # one trace as a self-contained HTML file
```

The record goes to `~/.langtrail/traces.db` unless you set `LANGTRAIL_DB`. Pending writes are saved when the process exits; in a worker that may be killed, call `langtrail.default_ledger().flush()` first. See [Environment variables](#environment-variables) for the other settings.

## What gets recorded

- **Every run:** name, kind, inputs (from the function's arguments), outputs, errors with tracebacks, start and end time, tags, metadata, its place in the trace tree, and streamed chunks.
- **Model calls:** provider, model (for Bedrock also the inference profile and Region; for local servers the host), temperature, max tokens and stop sequences, input, output and total tokens, cache read and cache write tokens kept separately, latency, tokens per second (Ollama, vLLM, llama.cpp), time to first token (vLLM), tool calls, reasoning or thinking text, stop reason and Bedrock guardrail results.
- **Assessments:** datasets, which run answered which example, and each scorer's score and comment.
- **Environment:** Python version, platform, langtrail version and your app's git commit.

Not recorded: cost, environment variables, API keys, or anything you haven't wrapped or decorated. Prompts and responses are stored as plain text; set `LANGTRAIL_HIDE_INPUTS=true` and `LANGTRAIL_HIDE_OUTPUTS=true` to keep them out.

## Examples

Each script in [`examples/`](examples/) runs on its own; [`examples/README.md`](examples/README.md) lists what each needs.

| Script | Shows | Needs |
|---|---|---|
| [`00_demo_no_model.py`](examples/00_demo_no_model.py) | A pipeline with nested steps, simulated model calls and an error | nothing |
| [`01_bedrock.py`](examples/01_bedrock.py) | `converse`, `converse_stream`, `invoke_model` | AWS credentials, `[bedrock]` |
| [`02_ollama.py`](examples/02_ollama.py) | chat, streaming chat, embeddings | Ollama running, `[ollama]` |
| [`03_vllm.py`](examples/03_vllm.py) | a vLLM server, and offline `vllm.LLM` batches | a vLLM server (`[openai]`) or a GPU (`[vllm]`) |
| [`04_litellm.py`](examples/04_litellm.py) | wrapping LiteLLM, and its callback hook | `[litellm]` and a model LiteLLM can reach |
| [`05_langchain.py`](examples/05_langchain.py) | a prompt, model and parser chain nested under `@record` | `[langchain]`, `langchain-openai`, a local server |
| [`06_assess.py`](examples/06_assess.py) | scoring an app against a dataset with `assess()` | nothing |
| [`07_collector.py`](examples/07_collector.py) | two services sending to one collector, all on this machine | nothing |

## The main pieces

- `@record` records each call of a function as a run; `step(...)` records a block of code as a run.
- `ledger_context(...)` sets the project, tags, metadata, parent, `Ledger` or memory mode for a block; `current_run()` returns the run currently executing.
- `RunNode` is a run being built in memory; `Ledger` is the handle on the SQLite store (`default_ledger()` returns the shared one).
- The wrappers record calls to Bedrock, Ollama, OpenAI-compatible servers, vLLM, LiteLLM and the Anthropic SDK.
- `assess(...)` runs a function over a dataset and scores the results.

Each run is stored with its `kind` (`chain`, `llm`, `tool`, `retriever`, `embedding`, `prompt` or `parser`), its `parent_id`, its `trace_id` and an `order_key` that sorts the runs of a trace in execution order. Token counts are kept under `usage`, and model calls record `provider`, `model`, `model_type`, `temperature`, `max_tokens` and `stop` in their metadata. Anything that needs a model, such as an LLM-as-judge scorer or an embedding encoder, is a callable you supply; there are optional helpers that take a Bedrock client you create.

## Integrations

### Amazon Bedrock

```python
import boto3
from langtrail import record
from langtrail.wrappers import wrap_bedrock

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
from langtrail.wrappers import wrap_ollama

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
from langtrail.wrappers import wrap_openai_compatible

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
from langtrail.wrappers import wrap_vllm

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
from langtrail.wrappers import wrap_litellm

wrap_litellm(litellm)              # or a litellm.Router instance
litellm.completion(model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0", messages=[...])
```

There are two ways to trace LiteLLM; use one, not both, for the same calls:

- **`wrap_litellm`** traces `completion`, `acompletion`, `text_completion`, `embedding` and `aembedding` on the module or a Router. Streams, sync or async, are reduced to one final message.
- **`LangtrailCallback`** is a LiteLLM `CustomLogger`. It works for SDK calls and for the LiteLLM proxy. A call made inside `@record` code becomes a child of that run, even though LiteLLM runs callbacks on other threads. It skips calls already traced by `wrap_litellm`.

  ```python
  from langtrail.integrations.litellm import LangtrailCallback
  litellm.callbacks = [LangtrailCallback()]
  # proxy config.yaml:  litellm_settings: { callbacks: langtrail.integrations.litellm.langtrail_callback }
  ```

Both record:

- the requested model
- the provider and model resolved from the `provider/model` prefix, stored as `provider` (`bedrock` → `amazon_bedrock`, `hosted_vllm` → `vllm`, `ollama_chat` → `ollama`)
- the `api_base` host
- usage, including `cached_tokens` and `cache_creation_input_tokens`
- latency, `finish_reason`, tool calls and `reasoning_content`
- any Router retry and fallback fields that LiteLLM exposes

langtrail records no cost: these models are local or flat-rate.

> **LiteLLM's price-list download:** LiteLLM downloads its model price list from the internet when it is imported. `import langtrail` sets `LITELLM_LOCAL_MODEL_COST_MAP=True` (unless you already set it), which makes LiteLLM use the copy bundled with the package instead. This only works if **langtrail is imported before litellm**:
>
> ```python
> import langtrail          # first
> import litellm
> ```
>
> If something else imports litellm first, set `LITELLM_LOCAL_MODEL_COST_MAP=True` in your shell or `.env`. (Checked against the source of litellm 1.114.2, which reads this variable and compares it to `true` without regard to case.)

### Anthropic SDK

`wrap_anthropic(client)` traces `messages.create`, including `stream=True`, on `Anthropic`, `AsyncAnthropic` and `AnthropicBedrock`. The Bedrock variants are recorded with `provider="amazon_bedrock"`. `messages.stream()` is not traced.

### LangChain

`LangtrailTracer` is a `langchain_core` tracer that writes every LangChain step to langtrail's local store, including the step's ids, `trace_id`, `parent_id`, `order_key`, inputs, outputs, errors, events, tags, metadata and token usage. The steps it covers are chains, LLMs and chat models, tools, retrievers, prompts and parsers. `tracing()` attaches the tracer to every LangChain call inside the block:

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langtrail.integrations.langchain import tracing

# ChatOpenAI pointed at a local Ollama (or vLLM: http://localhost:8000/v1, or a LiteLLM proxy)
llm = ChatOpenAI(base_url="http://localhost:11434/v1", api_key="unused", model="llama3.2")
chain = ChatPromptTemplate.from_template("Summarise: {text}") | llm

with tracing(project="summaries"):
    chain.invoke({"text": "..."})
```

```python
from langchain_aws import ChatBedrockConverse
from langtrail.integrations.langchain import LangtrailTracer

llm = ChatBedrockConverse(model="eu.anthropic.claude-sonnet-4-20250514-v1:0", region_name="eu-west-1")
llm.invoke("hi", config={"callbacks": [LangtrailTracer()]})
```

`ChatOllama` and `ChatLiteLLM` work the same way. Token usage comes from LangChain's `AIMessage.usage_metadata`, including cache tokens, with `llm_output` and `generation_info` as fallbacks, and is stored as `usage`. `provider`, `model` and the other model settings come from LangChain's own run metadata, whose `ls_`-prefixed keys are renamed on the way in. LangChain's `dotted_order`, `parent_run_id` and `run_type` are stored as `order_key`, `parent_id` and `kind`.

Nesting works in both directions: a chain invoked inside a `@record` function is a child of that run, and a `@record` function called inside a runnable nests under the LangChain run.

> If `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is `true`, **LangChain itself** will also send traces off the machine to its hosted tracing service. `LangtrailTracer` warns about this when it is created. Unset those variables, or set them to `false`, to keep traces local.

## Viewing the record

```bash
langtrail serve [--port 8765]            # http://127.0.0.1:8765, bound to localhost only
langtrail export <trace_id> -o trace.html
langtrail projects
langtrail traces <project> [--errors] [--name NAME] [--tag TAG] [--limit N]
langtrail map <project> [--traces N]     # the call tree across recent traces
langtrail show <trace_id>                # text tree
langtrail prune --older-than 30          # delete whole traces older than 30 days
langtrail collect / push / audit         # optional: share records through a collector (see below)
```

All commands accept `--db PATH`. The viewer has these pages:

- **Projects:** run, error and token counts and the date range for each project, plus usage per provider and model across all projects.
- **A project's traces:** newest first, filterable by name, tag or errors. Each project page has a per-model table (calls, input, output and cache tokens, average latency, average tokens/sec), so Bedrock and local models can be compared side by side.
- **A project's call map:** which component calls which, drawn as a diagram and listed as a tree, with calls, failures, median time and tokens for each. See [How the parts fit together](#how-the-parts-fit-together).
- **A component:** one component's recent calls as a table of what went in and what came out, filterable by caller, by failure, and by text in the input, output or error.
- **A trace:** a collapsible tree in `order_key` with a timeline bar per run. Each run shows its inputs and outputs (with chat messages rendered), error, metadata, tags, events, provider, model, tokens, cache tokens, latency, tokens/sec and feedback.
- **Datasets and assessments:** per-scorer scores.

Pages use inline CSS only, light and dark through `prefers-color-scheme`, and are print-friendly. All stored content is escaped. The server checks the `Host` header, to block DNS-rebinding attacks, and sends a strict CSP.

### How the parts fit together

A trace shows one request. The call map shows the shape many requests have in common, which is what you want when the application is an orchestrator and several agents, or any pipeline with more than a few steps.

```bash
langtrail map my-app                      # in the terminal
langtrail serve                           # then open /projects/my-app/map
```

```
orchestrator            chain          24 calls  6 failed        50 ms      15,000 tok
  planner               chain          24 calls                   8 ms       2,730 tok
    ollama.chat         llm            24 calls                   7 ms       2,730 tok
  researcher            chain          24 calls                  13 ms       3,588 tok
    search_documents    retriever      30 calls                   3 ms
    ollama.chat         llm            24 calls                   8 ms       3,588 tok
  write and review      chain          24 calls  6 failed        27 ms       8,682 tok
    writer              chain          24 calls  6 failed        22 ms       6,378 tok
      bedrock.converse  llm            24 calls  6 failed        21 ms       6,378 tok
    reviewer            chain          18 calls                   9 ms       2,304 tok
      check_citations   tool           18 calls                   0 ms
      ollama.chat       llm            18 calls                   8 ms       2,304 tok
```

- **A component is a run name**: the function `@record` wrapped, a `step(...)`, a wrapped model client, a LangChain node. Nothing extra has to be recorded; the map follows each run's parent.
- **Time and tokens include everything a component calls**, so an agent's row is the cost of that agent, model calls and tools included.
- **Each row and each box leads to that component's page**, where every call is one line: when, who called it, how long, and what went in and what came out. From the call tree the page opens filtered to that hand-off, for example what `researcher` passed to `ollama.chat` and what came back.
- **It is built from a project's latest 500 traces** (`--traces N`, or the link on the page, for more), so it follows the application as it changes.
- **Loops are drawn, not followed forever.** Components that call each other in a cycle get a dashed arrow back; one that calls itself is marked ↻.

When the parts run in separate processes, two things keep the picture whole. Point every process at the same file (`LANGTRAIL_DB`); SQLite takes writes from several processes. And pass the caller's position along with the request, so the other side records under it instead of starting a trace of its own:

```python
from langtrail import current_run, ledger_context

headers = current_run().to_headers()          # in the caller: send these with the request

with ledger_context(parent=headers):          # in the process that receives it
    handle(request)
```

## Show the record inside your own application (optional)

`langtrail serve` is for one person on one machine: it listens on `127.0.0.1` and asks nobody who they are. To show the record to people who sign in to an application you already run, let that application serve the pages. It does the sign-in; langtrail builds each page and applies what you say that person may see.

```python
from langtrail.store import Store
from langtrail.viewer import respond

store = Store("/var/lib/myapp/traces.db")          # the file your ledgers write

@app.route("/traces/", defaults={"rest": ""})      # Flask, as an example
@app.route("/traces/<path:rest>")
@login_required                                    # your application's own sign-in
def traces(rest):
    page = respond(
        store, "/" + rest, request.query_string.decode(),
        can_read=True,                             # or: lambda project: project in current_user.projects
        prefix="/traces",                          # where these routes live
    )
    return page.body, page.status, page.headers
```

`respond` returns the status, the headers and the body, so it fits any framework: in FastAPI, `Response(page.body, page.status, dict(page.headers))`; in Django, `HttpResponse(page.body, status=page.status, headers=dict(page.headers))`. Pass the headers on. They are what keeps a page from being framed, cached or loading anything.

`can_read` has no default. `True` shows everything. A function that takes a project name limits the person to the projects it accepts: the project list shows only those, a trace is shown only if every project it has runs in is allowed, datasets are not shown, and a page the person may not see gets the same answer as one that does not exist.

Where the sign-in happens in front of the application (a server or middleware that sets `REMOTE_USER`, for instance), mount the viewer as a WSGI application instead:

```python
from langtrail.viewer import wsgi_app

viewer = wsgi_app("/var/lib/myapp/traces.db", access=lambda environ: environ.get("REMOTE_USER") in ADMINS)
```

`access` is called with the WSGI environment of every request. It returns `True`, or a function that takes a project name as above, and anything else refuses the request with 403. Links follow the mount point (`SCRIPT_NAME`) unless you pass `prefix=`.

What this leaves to the application: signing people in, sessions, and a log of who looked at what. langtrail does none of that here, and the pages are read-only. The record is as private as its file, so give the application's account access to the database and nobody else. Over WSGI the server hands over the path already decoded, so a project whose name contains `/` cannot be opened there (a component whose name does can).

## Share one record across hosts (optional)

By default each process records to a file on its own machine. To see several hosts' or services' traces in one place, run a **collector** and give each ledger its address. Nothing else changes: `@record`, the wrappers and the local file work as before, and a ledger without an endpoint never even imports the code that can open a connection.

**Try it on one machine** (plain HTTP is accepted on loopback only):

```bash
langtrail --db collector.db collect                          # the viewer plus a write endpoint, on http://127.0.0.1:8765
LANGTRAIL_ENDPOINT=http://127.0.0.1:8765 python your_app.py  # in another terminal
```

Or run `python examples/07_collector.py`, which does both with two simulated services.

**On a network** the collector refuses to start without TLS and without a CA for client certificates. Every caller, application or browser, must present a certificate that CA issued:

```bash
langtrail --db /var/lib/langtrail/collector.db collect --host 0.0.0.0 \
    --tls-cert collector.pem --tls-key collector.key --client-ca clients-ca.pem
```

```bash
export LANGTRAIL_ENDPOINT=https://collector.example.internal:8765
export LANGTRAIL_CA_FILE=collector-ca.pem          # who issued the collector's certificate
export LANGTRAIL_CLIENT_CERT=this-app.pem LANGTRAIL_CLIENT_KEY=this-app.key
langtrail push --check                             # test the connection and the certificate
```

How it behaves:

- **The local record comes first.** Each record is written to the local file as before and, in the same transaction, queued for the collector. A background thread sends the queue in order.
- **An outage loses nothing.** While the collector is unreachable, records wait in the local file and sending is retried. The application is not slowed down and sees no error. At exit langtrail keeps sending for up to `LANGTRAIL_FLUSH_TIMEOUT` seconds; anything left goes out on the next run or with `langtrail push`.
- **`langtrail push`** sends what is waiting in a database. `push --all` sends every record in it, which is how a file recorded without an endpoint gets to a collector.
- **One host, no detours.** A ledger connects only to the host in its endpoint: no redirects, no proxy variables, and no plain HTTP except to loopback.
- **Hidden data stays hidden.** `LANGTRAIL_HIDE_INPUTS` and the other hide settings apply before a record is stored, so what they remove is not sent either.
- **The collector notes where each run came from**: the sender's host name and address, and the certificate name verified during the TLS handshake. It appears under each run in the viewer.

**Who may do what.** By default everyone the collector admits can read and add everything. `--access FILE` changes that: a TOML file lists, per certificate, the projects it may read and write, and nothing else is allowed.

```toml
[clients."checkout-service"]
write = ["checkout"]

[clients."DOE.JANE.Q.1234567890"]
read = ["checkout", "search-*"]

[clients."collector-admin"]
admin = true
```

With a policy the collector also keeps an **audit log**: who viewed or sent what, from where, and whether it was allowed, including refused requests and failed handshakes, and never the content of a record. Its entries are chained by SHA-256, and `langtrail audit verify` reports the first one that was changed, removed or reordered.

Limits of this version: permissions stop at the project (no groups, nothing finer); the audit log shows tampering but cannot prevent it; datasets, examples and assessment summaries stay local (assessment runs arrive as ordinary traces with their scores); deletions are not propagated; and it is one process on one unencrypted SQLite file. [docs/collector.md](docs/collector.md) has every option, the policy rules, what the audit log records and proves, what is checked on each request, and a service unit.

## Assessment

```python
import boto3
from langtrail import default_ledger
from langtrail.assessment import assess, LLMScorer, ContinuousScoreConfig, bedrock_judge
from langtrail.wrappers import wrap_bedrock

def my_app(inputs: dict) -> dict:          # the thing being tested
    return {"a": "4"}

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
| `LANGTRAIL_TRACING` | on | `false` disables recording |
| `LANGTRAIL_PROJECT` | `default` | project for root runs |
| `LANGTRAIL_DB` | `~/.langtrail/traces.db` | database file (also `Ledger(db_path=...)`) |
| `LANGTRAIL_SAMPLING_RATE` | `1.0` | fraction of traces kept (whole traces, never partial) |
| `LANGTRAIL_HIDE_INPUTS` / `LANGTRAIL_HIDE_OUTPUTS` / `LANGTRAIL_HIDE_METADATA` | off | store `{}` instead |
| `LANGTRAIL_MEMORY_MODE` | `tree` | `bounded` releases finished child runs once written; see [Long traces](#long-traces-bounded-memory) |
| `LANGTRAIL_ENDPOINT` | unset | a collector to also send records to; unset means local only. See [Share one record across hosts](#share-one-record-across-hosts-optional) |
| `LANGTRAIL_CA_FILE` | system trust store | CA used to verify the collector |
| `LANGTRAIL_CLIENT_CERT` / `LANGTRAIL_CLIENT_KEY` | none | this client's certificate and key, for a collector that requires one |
| `LANGTRAIL_TIMEOUT` / `LANGTRAIL_FLUSH_TIMEOUT` | `10` / `5` | seconds to wait for the collector per request, and to keep sending at exit |

`Ledger(hide_inputs=..., hide_outputs=...)` also accepts callables. A callable that raises stores `{}`. Environment variables are not copied into metadata. Each run records a small runtime block instead: the Python version, the platform, the langtrail version, and the git commit, read from `.git` without a subprocess.

Writes go through a background thread. Call `Ledger.flush()` before reading in the same process. Pending writes are also flushed at exit. The database uses WAL mode and is created with `0600` permissions, as are its `-wal` and `-shm` side files and any file `langtrail export` writes.

## Long traces: bounded memory

By default every run of a trace stays in memory under its root until the root is dropped, so `run.children` shows the whole tree. For a long-running root, such as an agent loop or a batch job with thousands of model calls, that grows with every call. Bounded mode keeps only the runs that haven't finished:

```python
from langtrail import ledger_context

with ledger_context(memory_mode="bounded"):   # or LANGTRAIL_MEMORY_MODE=bounded
    run_batch_job()
```

- Each child run is released from its parent once its finished record has been serialized for the database. Its `parent_id`, `trace_id` and `order_key` are stored with it, so the viewer and `Ledger.read_run(..., load_children=True)` rebuild the same tree, with the same token totals, as in the default mode.
- `run.children` then lists only children still running.
- The mode is fixed per trace when its root run starts, and every run in the trace follows it.
- With `enabled="local"`, nothing is written, so nothing is released.
- A failed write is logged and the run is released anyway, since nothing retries it.
- `memory_mode="tree"` restores the default for a block even when the environment variable says `bounded`.

## Behavior notes

**Local by default.** There is no API key and no account. Without `LANGTRAIL_ENDPOINT` there is no server and no network; with it, records go to the collector you named and nowhere else.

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

- groups, or permissions finer than a project, on the collector
- sending datasets, examples and assessment summaries to the collector
- annotation queues, a prompt hub, rules and online scorers
- OTEL export
- comparative (pairwise) assessment, re-scoring stored assessments, and async `assess`
- a pytest plugin
- replicas, an anonymizer, and dataset versioning

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/python -m pytest
```

The example scripts are tested too (`tests/test_examples.py`), against fake SDK modules.

The tests use fake clients only; no test contacts AWS, a model server or any tracing service.

## License

langtrail is licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE). Redistributions must keep the [NOTICE](NOTICE) file, as section 4(d) of the license requires.

Created by Chris Lindeman.
