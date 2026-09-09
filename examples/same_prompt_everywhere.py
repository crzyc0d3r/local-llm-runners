"""Send the same prompt through every runtime that is running and compare.

    python examples/same_prompt_everywhere.py "Write a haiku about caching"

Set DEMO_FAKES=1 to run it against the built-in fake servers.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_runners import RunnerError, detect, format_table  # noqa: E402

PROMPT = "Write a haiku about caching."


def main(argv: list) -> int:
    prompt = " ".join(argv) if argv else PROMPT
    fakes = []
    if os.environ.get("DEMO_FAKES"):
        from tests.fake_servers import FakeOllamaServer, FakeOpenAIServer

        fakes = [FakeOllamaServer().start(), FakeOpenAIServer().start()]
        os.environ["OLLAMA_HOST"] = fakes[0].base_url
        os.environ["VLLM_BASE_URL"] = fakes[1].base_url

    try:
        runners = detect(timeout=0.5)
        if not runners:
            print("Nothing is running. See: python -m llm_runners setup <runner>")
            return 1
        rows = []
        for runner in runners:
            print(f"\n=== {runner.name} ({runner.base_url}) ===")
            try:
                stream = runner.chat(prompt, max_tokens=96, temperature=0.7, stream=True)
                for piece in stream:
                    print(piece, end="", flush=True)
                print()
                r = stream.result
                rows.append([runner.name, r.model, r.completion_tokens, f"{r.ttft_s:.3f}", f"{r.tokens_per_s:.1f}"])
            except RunnerError as exc:
                print(f"failed: {exc}")
                rows.append([runner.name, "-", "-", "-", "-"])
        print()
        print(format_table(["runner", "model", "tokens", "ttft s", "tok/s"], rows, align=["<", "<", ">", ">", ">"]))
        return 0
    finally:
        for fake in fakes:
            fake.stop()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
