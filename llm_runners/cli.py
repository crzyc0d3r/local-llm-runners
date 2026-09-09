"""Command-line interface: ``python -m llm_runners <command>``.

Commands:

* ``detect``  - which of the four local runtimes are running (and their models)
* ``models``  - list models of one runner (or of every running one)
* ``ask``     - send a prompt (chat by default, ``--completion`` for raw), optionally streamed
* ``bench``   - run the same prompt on every running runtime and compare TTFT / tokens/s
* ``setup``   - print the install/serve commands for a runtime
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from .base import Runner, TokenStream
from .bench import format_bench_table, format_table, run_benchmark, summaries_to_json
from .http import RunnerError
from .registry import RUNNERS, detect, get_runner, probe

PROG = "python -m llm_runners"

SETUP_SNIPPETS = {
    "ollama": """\
# Ollama -- https://github.com/ollama/ollama   (model library: https://ollama.com/search)
# 1. install (Linux one-liner; macOS/Windows installers: https://ollama.com/download)
curl -fsSL https://ollama.com/install.sh | sh
# 2. pull a model and chat with it; the server listens on http://localhost:11434
ollama pull deepseek-r1
ollama run deepseek-r1
# 3. Python: the official client
pip install ollama
python - <<'EOF'
import ollama
reply = ollama.chat(model="deepseek-r1", messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(reply["message"]["content"])
EOF
# 4. or this package (no extra dependency)
python -m llm_runners ask "Why is the sky blue?" --runner ollama --model deepseek-r1 --stream
# override the address with OLLAMA_HOST=127.0.0.1:11434 (scheme optional)
""",
    "lmstudio": """\
# LM Studio -- https://lmstudio.ai   (free for personal use; models: https://lmstudio.ai/models)
# 1. download and install the desktop app
# 2. Discover tab: search a model (GGUF, e.g. a DeepSeek R1 distill) and download it
# 3. load it (top bar), then Developer tab -> Start Server
#    -> OpenAI-compatible API at http://localhost:1234/v1  (/models, /chat/completions, /completions)
#    (headless alternative once the app is installed:  lms server start)
# 4. Python: any OpenAI client works, the key is ignored
pip install openai
python - <<'EOF'
from openai import OpenAI
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
print(client.models.list().data[0].id)
EOF
# 5. or this package
python -m llm_runners ask "Why is the sky blue?" --runner lmstudio --stream
# override the address with LMSTUDIO_BASE_URL=http://host:1234/v1
""",
    "vllm": """\
# vLLM -- https://github.com/vllm-project/vllm   (Linux + a supported GPU recommended)
pip install vllm
# serve a model; OpenAI-compatible API at http://localhost:8000/v1
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
# equivalent long form:
python -m vllm.entrypoints.openai.api_server --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
# in-process (no server), for batch jobs:
python - <<'EOF'
from vllm import LLM, SamplingParams
llm = LLM(model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
outputs = llm.generate(["Why is the sky blue?"], SamplingParams(max_tokens=64, temperature=0.7))
print(outputs[0].outputs[0].text)
EOF
# with this package
python -m llm_runners ask "Why is the sky blue?" --runner vllm --stream
# override the address with VLLM_BASE_URL=http://host:8000/v1  (VLLM_API_KEY if you started it with --api-key)
""",
    "llamacpp": """\
# llama.cpp -- https://github.com/ggml-org/llama.cpp
# 1. get llama-server: build from source, download a release binary, or `brew install llama.cpp`
# 2. serve a GGUF model; OpenAI-compatible API at http://localhost:8080/v1
llama-server -m model.gguf --port 8080
# 3. optional in-process Python bindings -- https://github.com/abetlen/llama-cpp-python
pip install llama-cpp-python
python - <<'EOF'
from llama_cpp import Llama
llm = Llama(model_path="./model.gguf", n_ctx=4096)                       # local file
# llm = Llama.from_pretrained(repo_id="unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", filename="*Q4_K_M.gguf")
out = llm("Q: Why is the sky blue? A:", max_tokens=64)
print(out["choices"][0]["text"])
EOF
# with this package (server)  /  (in-process: LlamaCppInProcessRunner(model_path="./model.gguf"))
python -m llm_runners ask "Why is the sky blue?" --runner llamacpp --stream
# override the address with LLAMACPP_BASE_URL=http://host:8080/v1
""",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _err(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _runner(args: argparse.Namespace, name: str) -> Runner:
    return get_runner(name, base_url=args.base_url, timeout=args.timeout)


def _pick_runners(args: argparse.Namespace, names: Optional[Sequence[str]]) -> List[Runner]:
    """Runners named on the command line, or every runner that is currently up."""
    if names:
        if args.base_url and len(names) > 1:
            raise RunnerError("--base-url can only be combined with a single --runner")
        return [_runner(args, name) for name in names]
    if args.base_url:
        raise RunnerError("--base-url needs --runner to say which runtime lives there")
    found = detect(timeout=args.detect_timeout, request_timeout=args.timeout)
    if not found:
        raise RunnerError(
            "no local LLM server detected (tried: " + ", ".join(RUNNERS) + "). "
            f"Start one first, see: {PROG} setup <runner>"
        )
    return found


def _models_cell(models: List[str], error: Optional[str]) -> str:
    if error:
        return f"? ({error})"
    if not models:
        return "(none loaded)"
    shown = ", ".join(models[:3])
    return shown + (f" (+{len(models) - 3})" if len(models) > 3 else "")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_detect(args: argparse.Namespace) -> int:
    if args.base_url and not args.runner:
        raise RunnerError("--base-url needs --runner")
    if args.runner:
        runners = [_runner(args, args.runner)]
    else:
        runners = [get_runner(name, timeout=args.timeout) for name in RUNNERS]
    entries = []
    for runner, up in probe(runners, timeout=args.detect_timeout):
        entry = {"runner": runner.name, "base_url": runner.base_url, "available": up, "models": [], "error": None}
        if up:
            try:
                entry["models"] = runner.list_models()
            except RunnerError as exc:
                entry["error"] = str(exc)
        entries.append(entry)
    found = [e for e in entries if e["available"]]
    if args.json:
        print(json.dumps(entries, indent=2))
    else:
        rows = [
            [
                e["runner"],
                e["base_url"],
                "up" if e["available"] else "down",
                _models_cell(e["models"], e["error"]) if e["available"] else "-",
            ]
            for e in entries
        ]
        print(format_table(["runner", "base url", "status", "models"], rows))
        if not found:
            print(f"\nNo local LLM server is running. Start one, see: {PROG} setup <runner>", file=sys.stderr)
    return 0 if found else 1


def cmd_models(args: argparse.Namespace) -> int:
    runners = _pick_runners(args, [args.runner] if args.runner else None)
    listing = {runner.name: runner.list_models() for runner in runners}
    if args.json:
        print(json.dumps(listing, indent=2))
        return 0
    rows = []
    for name, models in listing.items():
        rows.extend([[name, model] for model in models] or [[name, "(none loaded)"]])
    print(format_table(["runner", "model"], rows))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    runner = _pick_runners(args, [args.runner] if args.runner else None)[0]
    if not args.runner:
        print(f"[using {runner.name} at {runner.base_url}]", file=sys.stderr)
    prompt = " ".join(args.prompt)
    options = dict(model=args.model, max_tokens=args.max_tokens, temperature=args.temperature)

    def call(stream: bool):
        if args.completion:
            return runner.generate(prompt, stream=stream, **options)
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": prompt})
        return runner.chat(messages, stream=stream, **options)

    if args.stream and not args.json:
        stream = call(True)
        assert isinstance(stream, TokenStream)
        for piece in stream:
            sys.stdout.write(piece)
            sys.stdout.flush()
        sys.stdout.write("\n")
        result = stream.result
    else:
        outcome = call(args.stream)
        result = outcome.result if isinstance(outcome, TokenStream) else outcome
        if not args.json:
            print(result.text)
    sys.stdout.flush()  # keep the answer ahead of the stats line when piped
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.summary(), file=sys.stderr)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    runners = _pick_runners(args, args.runner)
    if not args.quiet and not args.json:
        print(
            f"benchmarking {len(runners)} runner(s): " + ", ".join(r.name for r in runners)
            + f" | prompt={args.prompt!r} runs={args.runs} max_tokens={args.max_tokens}",
            file=sys.stderr,
        )
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr))
    summaries = run_benchmark(
        runners,
        prompt=args.prompt,
        runs=args.runs,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        model=args.model,
        mode="generate" if args.completion else "chat",
        warmup=not args.no_warmup,
        on_progress=progress,
    )
    if args.json:
        print(summaries_to_json(summaries))
    else:
        print(format_bench_table(summaries))
    return 0 if any(summary.ok_runs for summary in summaries) else 1


def cmd_setup(args: argparse.Namespace) -> int:
    names = list(SETUP_SNIPPETS) if args.runner in (None, "all") else [args.runner]
    for i, name in enumerate(names):
        if i:
            print()
        print(SETUP_SNIPPETS[name].rstrip("\n"))
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def _add_common(parser: argparse.ArgumentParser, multiple_runners: bool = False) -> None:
    runner_help = "runner to use (default: the first one detected)"
    if multiple_runners:
        parser.add_argument("--runner", action="append", choices=list(RUNNERS), metavar="NAME",
                            help=runner_help + "; may be repeated. One of: " + ", ".join(RUNNERS))
    else:
        parser.add_argument("--runner", choices=list(RUNNERS), metavar="NAME",
                            help=runner_help + ". One of: " + ", ".join(RUNNERS))
    parser.add_argument("--base-url", help="override the runner's base URL (needs --runner)")
    parser.add_argument("--timeout", type=float, default=120.0, help="request timeout in seconds (default 120)")
    parser.add_argument("--detect-timeout", type=float, default=0.5,
                        help="seconds to wait when probing a runtime (default 0.5)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(prog=PROG, description="Four ways to run LLMs locally, one interface.")
    parser.add_argument("--version", action="version", version=f"local-llm-runners {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    p = sub.add_parser("detect", help="show which local runtimes are running")
    _add_common(p)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("models", help="list the models a runtime can serve")
    _add_common(p)
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("ask", help="send a prompt to a runtime")
    p.add_argument("prompt", nargs="+", help="the prompt (quotes optional)")
    p.add_argument("--model", help="model name/id (default: the runner's first listed model)")
    p.add_argument("--stream", action="store_true", help="print tokens as they arrive")
    p.add_argument("--system", help="system message (chat mode only)")
    p.add_argument("--completion", action="store_true", help="raw completion instead of chat")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    _add_common(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("bench", help="run one prompt on every running runtime and compare")
    p.add_argument("--prompt", default="Explain in three sentences why the sky is blue.")
    p.add_argument("--runs", type=int, default=3, help="measured runs per runtime (default 3)")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--model", help="use this model on every runtime (default: each runner's first model)")
    p.add_argument("--completion", action="store_true", help="raw completion instead of chat")
    p.add_argument("--no-warmup", action="store_true", help="skip the unrecorded warmup run")
    p.add_argument("--quiet", action="store_true", help="no per-run progress on stderr")
    _add_common(p, multiple_runners=True)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("setup", help="print install/serve commands for a runtime")
    p.add_argument("runner", nargs="?", default="all", choices=list(SETUP_SNIPPETS) + ["all"])
    p.set_defaults(func=cmd_setup)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RunnerError as exc:
        _err(str(exc))
        return 1
    except ValueError as exc:
        _err(str(exc))
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:  # e.g. piped into `head`
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
