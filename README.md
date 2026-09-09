# local-llm-runners

**Four ways to run LLMs locally, one interface.**

A zero-dependency Python client library and CLI that talks to the four most
common local LLM runtimes through a single `Runner` interface, auto-detects
which ones are running, and benchmarks them against each other:

| Runtime | Talks to | Default address |
|---|---|---|
| [Ollama](https://github.com/ollama/ollama) | native REST API (`/api/tags`, `/api/generate`, `/api/chat`, NDJSON streaming) | `http://localhost:11434` |
| [LM Studio](https://lmstudio.ai) | OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) | `http://localhost:1234/v1` |
| [vLLM](https://github.com/vllm-project/vllm) | OpenAI-compatible API | `http://localhost:8000/v1` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `llama-server` OpenAI-compatible API, plus optional in-process [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) | `http://localhost:8080/v1` |

The library uses only the Python standard library (`urllib`, `json`), so it
drops into any project without adding a dependency. Streaming works for both
SSE (`data: {...}` events terminated by `data: [DONE]`) and Ollama's NDJSON,
and every call reports time-to-first-token and tokens/s.

```python
from llm_runners import detect

runner = detect()[0]                                   # whichever runtime answers first
print(runner.chat("Say hi in five words").text)

stream = runner.chat("Explain tokens in one sentence", stream=True)
for piece in stream:
    print(piece, end="", flush=True)
print(stream.result.summary())    # ollama/llama3.2:latest | 27 tokens | TTFT 0.081s | 41.3 tok/s | 0.75s total
```

## Why

* **Privacy** - prompts and documents never leave the machine.
* **Offline testing** - develop and run test-suites against a model on a laptop, in CI, or on a plane.
* **Cost** - no per-token bill while iterating; a small model on a local GPU or even a CPU is free to hammer.
* **One interface** - each runtime has its own API, ports, quirks and streaming format. Swap `--runner ollama` for `--runner vllm` (or `OllamaRunner()` for `VLLMRunner()`) and nothing else changes.
* **Pick the right tool** - `python -m llm_runners bench` runs the same prompt on every running runtime so the choice is based on numbers from your own hardware.

### Which runtime should I use?

| | Ollama | LM Studio | vLLM | llama.cpp |
|---|---|---|---|---|
| Install effort | one-line installer, `ollama pull <model>` | download the desktop app | `pip install vllm` (Linux + supported GPU) | build or download `llama-server`; `pip install llama-cpp-python` for in-process |
| Interface | CLI + REST daemon | GUI (chat, model browser, server switch) + `lms` CLI | CLI server / Python API | CLI server / C++ library / Python bindings |
| API | native REST (also serves an OpenAI-compatible `/v1`) | OpenAI-compatible | OpenAI-compatible | OpenAI-compatible |
| Focus | easiest local dev loop | trying models visually, non-developers | high-throughput serving (continuous batching, paged attention) | portability and control, runs on almost anything |
| Model format | GGUF from its own library (`ollama.com/search`) | GGUF (and MLX on Apple silicon) from Hugging Face | Hugging Face safetensors, quantised variants (AWQ, GPTQ, FP8...) | GGUF (quantised) |
| GPU / CPU | CPU, NVIDIA, AMD, Apple Metal | CPU, NVIDIA, AMD, Apple Metal | GPU first (NVIDIA, AMD, ...); CPU support is limited | CPU first, optional GPU offload (CUDA, Metal, Vulkan, ROCm, SYCL) |
| Licence / price | MIT, free | free for personal use | Apache-2.0, free | MIT, free |
| Best for | quick start and scripts | exploring models with a GUI | serving many concurrent requests | small machines, edge devices, tight resource control |

Rule of thumb: start with **Ollama** (or **LM Studio** if you prefer a GUI),
move to **vLLM** when you need throughput on a real GPU, and use **llama.cpp**
directly when you need fine control or the smallest footprint.

## Run it

```bash
git clone <this repository> && cd local-llm-runners
python -m pytest -q                         # offline: 49 tests against the built-in fake servers, ~4 s

python -m llm_runners detect                # which runtimes are up, and their models
python -m llm_runners setup ollama          # install/serve commands (also: lmstudio, vllm, llamacpp, all)
python -m llm_runners models --runner ollama
python -m llm_runners ask "Why is the sky blue?" --runner ollama --model deepseek-r1 --stream
python -m llm_runners ask "Summarise this" --system "Be terse" --json
python -m llm_runners bench --prompt "Write a limerick about tokens" --runs 3
python -m llm_runners bench --runner ollama --runner lmstudio --json

pip install -e .                            # optional: installs the `llm-runners` console script
pip install -e ".[llamacpp]"                # optional: in-process llama.cpp backend
```

No runtime installed yet? The examples can run against the built-in fakes:
`DEMO_FAKES=1 python examples/quickstart.py`.

What `detect` and `bench` look like (here against the fake servers from the
test-suite, so the numbers are meaningless):

```
$ python -m llm_runners detect
runner    base url                   status  models
--------  -------------------------  ------  --------------------------------
ollama    http://127.0.0.1:41699     up      fake-llama:latest, fake-coder:7b
lmstudio  http://127.0.0.1:33777/v1  up      fake-model-a, fake-model-b
vllm      http://localhost:8000/v1   down    -
llamacpp  http://localhost:8080/v1   down    -

$ python -m llm_runners bench --prompt "Say hi" --runs 3 --max-tokens 32
runner    model              ok/runs  ttft s  tok/s  best tok/s  total s  tokens  note
--------  -----------------  -------  ------  -----  ----------  -------  ------  ----
ollama    fake-llama:latest      3/3   0.003  428.1       433.5     0.01       3
lmstudio  fake-model-a           3/3   0.003  424.2       431.0     0.01       3
```

## Setting up the four runtimes

`python -m llm_runners setup <runner>` prints the same commands from the terminal.

### 1. Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh      # Linux; macOS/Windows installers at https://ollama.com/download
ollama pull deepseek-r1                            # any model from https://ollama.com/search
ollama run deepseek-r1                             # interactive chat; the API server listens on http://localhost:11434
```

Python, with the official client:

```bash
pip install ollama
```

```python
import ollama

reply = ollama.chat(model="deepseek-r1", messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(reply["message"]["content"])

for part in ollama.chat(model="deepseek-r1", messages=[{"role": "user", "content": "Tell me a joke"}], stream=True):
    print(part["message"]["content"], end="", flush=True)

print(ollama.generate(model="deepseek-r1", prompt="Q: 2+2? A:")["response"])
```

Integrations that plug straight into a running Ollama:

```python
# LlamaIndex:  pip install llama-index-llms-ollama
from llama_index.llms.ollama import Ollama
llm = Ollama(model="deepseek-r1", request_timeout=120.0)
print(llm.complete("Why is the sky blue?"))

# CrewAI:  pip install crewai
from crewai import LLM
llm = LLM(model="ollama/deepseek-r1", base_url="http://localhost:11434")
```

With this package: `python -m llm_runners ask "Why is the sky blue?" --runner ollama --model deepseek-r1 --stream`
or `OllamaRunner().chat("...")`. Override the address with `OLLAMA_HOST=127.0.0.1:11434` (scheme optional, like Ollama itself).

### 2. LM Studio

1. Download and install the desktop app from https://lmstudio.ai (free for personal use).
2. In the *Discover* tab search a model, for example a GGUF build of a DeepSeek R1 distill, and download it (https://lmstudio.ai/models lists them).
3. Load the model, then open the *Developer* tab and start the server. It exposes an OpenAI-compatible API at `http://localhost:1234/v1` (`/models`, `/chat/completions`, `/completions`). Models can be loaded and ejected from the GUI while the server runs; `lms server start` does the same from a terminal.

Python, with any OpenAI client (the key is ignored):

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
model = client.models.list().data[0].id
resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(resp.choices[0].message.content)
```

With this package: `python -m llm_runners ask "..." --runner lmstudio --stream` or `LMStudioRunner().chat("...")`.
Override the address with `LMSTUDIO_BASE_URL`.

### 3. vLLM

```bash
pip install vllm                                                        # Linux + supported GPU recommended
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B                    # OpenAI-compatible API at http://localhost:8000/v1
# equivalent long form:
python -m vllm.entrypoints.openai.api_server --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

Python against the server (same `openai` client as above, `base_url="http://localhost:8000/v1"`, `api_key="EMPTY"` unless you
started the server with `--api-key`), or in-process for batch jobs:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
outputs = llm.generate(["Why is the sky blue?", "Write a haiku about caching."],
                       SamplingParams(max_tokens=64, temperature=0.7))
for out in outputs:
    print(out.outputs[0].text)
```

With this package: `python -m llm_runners ask "..." --runner vllm --stream` or `VLLMRunner().chat("...")`.
Override with `VLLM_BASE_URL` and, if needed, `VLLM_API_KEY`.

### 4. llama.cpp

```bash
# get llama-server: build from source, download a release binary, or `brew install llama.cpp` on macOS
llama-server -m model.gguf --port 8080          # OpenAI-compatible API at http://localhost:8080/v1
```

Python against the server (`openai` client with `base_url="http://localhost:8080/v1"`), or in-process through the bindings:

```bash
pip install llama-cpp-python
```

```python
from llama_cpp import Llama

llm = Llama(model_path="./model.gguf", n_ctx=4096)                          # local GGUF file
# or download from the Hugging Face Hub (glob patterns pick the quantisation):
llm = Llama.from_pretrained(repo_id="unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", filename="*Q4_K_M.gguf")

out = llm("Q: Why is the sky blue? A:", max_tokens=64)
print(out["choices"][0]["text"])
chat = llm.create_chat_completion(messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(chat["choices"][0]["message"]["content"])
```

With this package: `python -m llm_runners ask "..." --runner llamacpp --stream` (server) or, in-process,

```python
from llm_runners import LlamaCppInProcessRunner

runner = LlamaCppInProcessRunner(model_path="./model.gguf", n_ctx=4096, n_gpu_layers=-1)
# runner = LlamaCppInProcessRunner(repo_id="unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", filename="*Q4_K_M.gguf")
print(runner.chat("Why is the sky blue?").text)
```

`llama_cpp` is imported lazily, so the package works without it installed; `runner.is_available()` simply returns `False`.
Override the server address with `LLAMACPP_BASE_URL`.

## Using the library

```python
from llm_runners import OllamaRunner, LMStudioRunner, VLLMRunner, LlamaCppServerRunner, get_runner, detect

ollama = OllamaRunner()                                   # http://localhost:11434
vllm = VLLMRunner(base_url="http://gpu-box:8000", api_key="...")   # "/v1" is added when missing
same = get_runner("vllm")                                 # honours VLLM_BASE_URL / VLLM_API_KEY

ollama.is_available(timeout=0.5)     # True/False, never raises, answers within the timeout
ollama.list_models()                 # ['deepseek-r1:latest', 'llama3.2:latest', ...]

result = ollama.generate("Q: 2+2? A:", model="deepseek-r1", max_tokens=16, temperature=0.0)
result.text, result.prompt_tokens, result.completion_tokens, result.total_s, result.tokens_per_s
result.extra                          # runtime specifics, e.g. Ollama's eval_duration and server_tokens_per_s

result = ollama.chat([{"role": "system", "content": "Be terse."},
                      {"role": "user", "content": "Why is the sky blue?"}])

stream = vllm.chat("Write a haiku", stream=True)     # request is sent here; errors surface here
for piece in stream:                                 # text deltas as they arrive
    ...
stream.result.ttft_s, stream.result.tokens_per_s     # timings captured while you iterated

# extra keyword arguments go to the server: top_p, stop, seed ... (Ollama: num_ctx etc. land in "options")
ollama.chat("hi", num_ctx=8192, keep_alive="10m", top_p=0.9)
```

`GenerationResult` fields: `text`, `model`, `runner`, `prompt_tokens`, `completion_tokens`, `ttft_s`, `total_s`,
`tokens_per_s`, `chunks`, `tokens_estimated` (True when the server did not report token counts and the streamed chunks
were counted instead), `extra`, `raw`. `tokens_per_s` is the decode rate `(tokens - 1) / (total - ttft)` when streaming,
`tokens / total` otherwise.

Errors are all subclasses of `RunnerError`: `ConnectionFailed` (with `RunnerTimeout` for timeouts), `HTTPFailed`
(`.status`, `.body`), `BadResponse` (not the JSON we expected) and `ServerError` (in-band `{"error": ...}`).
Messages name the URL and end with a hint such as `is vllm running at http://localhost:8000/v1? see: python -m llm_runners setup vllm`.

### Registry and environment overrides

| Runner | Base URL variable | API key variable | Default |
|---|---|---|---|
| `ollama` | `OLLAMA_HOST` (scheme optional; `0.0.0.0` becomes `127.0.0.1`) | - | `http://localhost:11434` |
| `lmstudio` | `LMSTUDIO_BASE_URL` | `LMSTUDIO_API_KEY` | `http://localhost:1234/v1` |
| `vllm` | `VLLM_BASE_URL` | `VLLM_API_KEY` | `http://localhost:8000/v1` |
| `llamacpp` | `LLAMACPP_BASE_URL` | `LLAMACPP_API_KEY` | `http://localhost:8080/v1` |

`detect(timeout=0.5)` probes all four concurrently and returns the ones that answer (worst case about one timeout, not
four). `probe_all()` returns `(runner, available)` pairs. `register("mine", MyRunner)` adds your own class to the registry
(subclass `OpenAICompatibleRunner` for any other OpenAI-style server, or `Runner` for something exotic).

### Benchmark

```python
from llm_runners import detect, run_benchmark, format_bench_table

summaries = run_benchmark(detect(), prompt="Explain caching in two sentences.", runs=3, max_tokens=128)
print(format_bench_table(summaries))
summaries[0].mean_ttft_s, summaries[0].mean_tokens_per_s, summaries[0].to_dict()
```

Every run streams the answer so TTFT comes from the first streamed chunk; token counts are the server's when it reports
them (`usage` for OpenAI-style servers, `eval_count` for Ollama) and the chunk count otherwise. An unrecorded warmup run
loads the model first (`warmup=False` / `--no-warmup` to skip). Runs are sequential on purpose.

## Code map

| File | Responsibility |
|---|---|
| `llm_runners/__init__.py` | Public API re-exports and `__version__` |
| `llm_runners/base.py` | `Runner` ABC (`is_available`, `list_models`, `generate`, `chat`), `GenerationResult`, `StreamChunk`, `TokenStream` (the shared streaming iterator that measures TTFT and throughput), `compute_tokens_per_s`, message normalisation |
| `llm_runners/http.py` | stdlib HTTP: JSON GET/POST with timeouts, SSE and NDJSON line streaming (`parse_sse`, `parse_ndjson`), the exception hierarchy, proxy bypass for local servers |
| `llm_runners/openai_compat.py` | `OpenAICompatibleRunner`: `/v1/models`, `/v1/chat/completions` (SSE streaming with a usage trailer), `/v1/completions`, optional bearer token |
| `llm_runners/ollama.py` | `OllamaRunner`: native `/api/tags`, `/api/generate`, `/api/chat`, NDJSON streaming, `eval_count`/`prompt_eval_count` to token counts, durations in `extra` |
| `llm_runners/lmstudio.py` | `LMStudioRunner` - OpenAI-compatible defaults for LM Studio (port 1234, `LMSTUDIO_BASE_URL`) |
| `llm_runners/vllm.py` | `VLLMRunner` - OpenAI-compatible defaults for vLLM (port 8000, `VLLM_BASE_URL`, `VLLM_API_KEY`) |
| `llm_runners/llamacpp.py` | `LlamaCppServerRunner` (llama-server, port 8080) and `LlamaCppInProcessRunner` (lazy `llama_cpp` import, `Llama(model_path=...)` / `Llama.from_pretrained(...)`) |
| `llm_runners/registry.py` | `RUNNERS` registry, `get_runner`, `base_url_for`, `probe`/`probe_all`/`detect` (concurrent probing), environment-variable overrides, `register` |
| `llm_runners/bench.py` | `run_benchmark`/`benchmark_runner`, `BenchRun`/`BenchSummary` aggregates, `format_table` (generic ASCII table) and `format_bench_table`, JSON export |
| `llm_runners/cli.py` | argparse CLI: `detect`, `models`, `ask`, `bench`, `setup`; the setup snippets live here as `SETUP_SNIPPETS` |
| `llm_runners/__main__.py` | `python -m llm_runners` entry point |
| `tests/fake_servers.py` | `FakeOpenAIServer` and `FakeOllamaServer` built on `http.server`: random free ports, background thread, request log, SSE/NDJSON streaming, error and timeout knobs |
| `tests/test_runners.py` | end-to-end tests against the fakes: parsing, both runners in both modes, timing fields, error handling and timeouts, registry overrides, benchmark, in-process llama.cpp (stubbed), CLI in-process and via subprocess |
| `tests/__init__.py` | makes `tests.fake_servers` importable |
| `conftest.py` | pytest fixtures: fake servers, a dead port, environment isolation |
| `examples/quickstart.py` | detect a runtime, ask once, stream once (`DEMO_FAKES=1` uses the fakes) |
| `examples/same_prompt_everywhere.py` | the same prompt through every running runtime, then a comparison table |
| `pyproject.toml` | packaging metadata (no dependencies), the `llm-runners` console script, pytest config |
| `requirements.txt` | pytest for the tests; optional extras listed as comments |
| `.gitignore` | Python build artefacts, virtualenvs, local model files |

## How the pieces fit together

```mermaid
flowchart LR
    subgraph callers["Callers"]
        CLI["cli.py / __main__.py<br/>detect · models · ask · bench · setup"]
        APP["your code<br/>examples/quickstart.py"]
    end

    subgraph lib["llm_runners (stdlib only)"]
        REG["registry.py<br/>RUNNERS · detect() · get_runner()<br/>env overrides"]
        BENCH["bench.py<br/>run_benchmark() · format_table()"]
        BASE["base.py<br/>Runner ABC · GenerationResult · TokenStream"]
        OAI["openai_compat.py<br/>OpenAICompatibleRunner"]
        OLL["ollama.py<br/>OllamaRunner"]
        LMS["lmstudio.py"]
        VLL["vllm.py"]
        LCP["llamacpp.py<br/>server + in-process"]
        HTTP["http.py<br/>JSON · SSE · NDJSON · errors"]
    end

    subgraph servers["Local runtimes"]
        S1["Ollama<br/>:11434 /api/*"]
        S2["LM Studio<br/>:1234/v1"]
        S3["vLLM<br/>:8000/v1"]
        S4["llama-server<br/>:8080/v1"]
        S5["llama_cpp<br/>(in-process, optional)"]
    end

    subgraph tests["tests/"]
        T["test_runners.py"]
        F["fake_servers.py<br/>FakeOpenAIServer · FakeOllamaServer"]
    end

    CLI --> REG
    CLI --> BENCH
    APP --> REG
    BENCH --> BASE
    REG --> OLL
    REG --> LMS
    REG --> VLL
    REG --> LCP
    LMS --> OAI
    VLL --> OAI
    LCP --> OAI
    OAI --> BASE
    OLL --> BASE
    BASE --> HTTP
    OLL -- "NDJSON" --> S1
    LMS -- "SSE" --> S2
    VLL -- "SSE" --> S3
    LCP -- "SSE" --> S4
    LCP -. "lazy import" .-> S5
    T --> F
    T --> REG
    F -. "random localhost ports" .-> OAI
    F -. "random localhost ports" .-> OLL
```

Request flow for `python -m llm_runners ask "hi" --stream`: the CLI asks the registry for a runner (explicit `--runner`,
else the first one `detect()` finds), the runner resolves a model (`--model`, then `default_model`, then the first
listed one), builds the runtime-specific payload and opens the request through `http.py`. `TokenStream` wraps the
runtime's chunk iterator, hands text pieces to the caller and stamps TTFT/total time, then exposes a
`GenerationResult`. The benchmark is the same loop run N times per runtime.

## Testing

```bash
python -m pytest -q                 # or: python -m pytest -q -p no:cacheprovider
```

The suite is fully offline: `conftest.py` starts a fake OpenAI-compatible server and a fake Ollama server on random
`127.0.0.1` ports for each test, points the registry at them through the environment variables, and uses a closed
port for the "server is down" cases. Covered: SSE/NDJSON parsing (comments, multi-line data, `[DONE]`), listing
models, `generate`/`chat` streaming and non-streaming on both API dialects, token and timing fields, HTTP errors
(unknown model, missing API key), connection refused and timeouts (before the first byte and mid-stream), environment
overrides, `detect()` finding only running servers, the benchmark table and JSON, the in-process llama.cpp runner with
a stubbed `llama_cpp` module, and the CLI both in-process (`main(argv)`) and as `python -m llm_runners` subprocesses.

`python tests/fake_servers.py` starts both fakes and prints their URLs if you want to poke at the CLI without a real
runtime (`OLLAMA_HOST=... python -m llm_runners detect`).

## Notes and caveats

* `is_available()` uses a 0.5 s probe by default; a runtime that is loading a large model may take longer to answer and
  show as down until it is ready.
* Streaming requests ask OpenAI-style servers for a final `usage` chunk (`stream_options.include_usage`). vLLM,
  llama-server and current LM Studio versions support it; for a server that rejects unknown fields set
  `runner.stream_usage = False` (token counts then come from counting chunks and are flagged `tokens_estimated`).
* `generate()` uses `/v1/completions` (raw prompt, no chat template); `chat()` uses `/v1/chat/completions`. For instruct
  models `chat()` is almost always what you want, and it is what `bench` uses by default (`--completion` switches).
* `HTTP_PROXY`/`HTTPS_PROXY` are ignored on purpose so local addresses are never routed through a proxy.
* The in-process vLLM API (`from vllm import LLM`) is documented above but not wrapped as a runner: it needs a GPU
  and a multi-gigabyte install, and the server path gives the same models through the common interface.
* Benchmark numbers depend on the model, quantisation, context length and hardware far more than on the runtime;
  compare runtimes with the same model and settings.

## Links

* Ollama: https://github.com/ollama/ollama - model library: https://ollama.com/search
* LM Studio: https://lmstudio.ai - models: https://lmstudio.ai/models
* vLLM: https://github.com/vllm-project/vllm
* llama.cpp: https://github.com/ggml-org/llama.cpp - Python bindings: https://github.com/abetlen/llama-cpp-python
