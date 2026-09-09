"""Quick start: find whatever local LLM runtime is running and ask it one question.

Run from the project root (no installation needed):

    python examples/quickstart.py

Point a runner elsewhere with OLLAMA_HOST / LMSTUDIO_BASE_URL / VLLM_BASE_URL /
LLAMACPP_BASE_URL; set DEMO_FAKES=1 to run against the built-in fake servers
when no real runtime is installed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `llm_runners` importable

from llm_runners import detect  # noqa: E402


def main() -> int:
    fakes = []
    if os.environ.get("DEMO_FAKES"):
        from tests.fake_servers import FakeOllamaServer, FakeOpenAIServer

        fakes = [FakeOllamaServer().start(), FakeOpenAIServer().start()]
        os.environ["OLLAMA_HOST"] = fakes[0].base_url
        os.environ["LMSTUDIO_BASE_URL"] = fakes[1].base_url

    try:
        runners = detect(timeout=0.5)
        if not runners:
            print("No local LLM server found. Start one first:  python -m llm_runners setup <runner>")
            return 1

        runner = runners[0]  # first one that answered: ollama > lmstudio > vllm > llamacpp
        print(f"Using {runner.name} at {runner.base_url}")
        print(f"Models: {', '.join(runner.list_models()[:5]) or '(none loaded)'}")

        # 1) plain call: returns a GenerationResult
        result = runner.chat("Reply with exactly three words.", max_tokens=32)
        print(f"\n> {result.text.strip()}")
        print(f"  [{result.summary()}]")

        # 2) streaming: iterate text pieces, then read timings from .result
        print("\nStreaming:")
        stream = runner.chat("Explain what a token is, in one sentence.", max_tokens=80, stream=True)
        for piece in stream:
            print(piece, end="", flush=True)
        print(f"\n  [{stream.result.summary()}]")
        return 0
    finally:
        for fake in fakes:
            fake.stop()


if __name__ == "__main__":
    sys.exit(main())
