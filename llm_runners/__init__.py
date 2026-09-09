"""Four ways to run LLMs locally, one interface.

Ollama, LM Studio, vLLM and llama.cpp behind a single :class:`Runner` API,
with auto-detection (:func:`detect`) and a benchmark (:func:`run_benchmark`).
Only the Python standard library is used.

Quick start::

    from llm_runners import detect

    runner = detect()[0]                       # first runtime that answers
    print(runner.chat("Say hi in five words").text)

    stream = runner.chat("Tell me a joke", stream=True)
    for piece in stream:
        print(piece, end="", flush=True)
    print(stream.result.summary())             # tokens, TTFT, tokens/s
"""
from .base import GenerationResult, Runner, StreamChunk, TokenStream, compute_tokens_per_s
from .bench import BenchRun, BenchSummary, format_bench_table, format_table, run_benchmark
from .http import BadResponse, ConnectionFailed, HTTPFailed, RunnerError, RunnerTimeout, ServerError
from .llamacpp import LlamaCppInProcessRunner, LlamaCppServerRunner
from .lmstudio import LMStudioRunner
from .ollama import OllamaRunner
from .openai_compat import OpenAICompatibleRunner
from .registry import RUNNERS, base_url_for, detect, get_runner, probe, probe_all, register
from .vllm import VLLMRunner

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # core
    "Runner",
    "GenerationResult",
    "StreamChunk",
    "TokenStream",
    "compute_tokens_per_s",
    # runners
    "OpenAICompatibleRunner",
    "OllamaRunner",
    "LMStudioRunner",
    "VLLMRunner",
    "LlamaCppServerRunner",
    "LlamaCppInProcessRunner",
    # registry
    "RUNNERS",
    "register",
    "detect",
    "probe",
    "probe_all",
    "get_runner",
    "base_url_for",
    # benchmark
    "BenchRun",
    "BenchSummary",
    "run_benchmark",
    "format_bench_table",
    "format_table",
    # errors
    "RunnerError",
    "ConnectionFailed",
    "RunnerTimeout",
    "HTTPFailed",
    "BadResponse",
    "ServerError",
]
