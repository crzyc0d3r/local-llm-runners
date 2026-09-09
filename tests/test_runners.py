"""End-to-end tests against the fake servers (no network, no real runtimes)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from llm_runners import (
    RUNNERS,
    BadResponse,
    ConnectionFailed,
    GenerationResult,
    HTTPFailed,
    LlamaCppInProcessRunner,
    LlamaCppServerRunner,
    LMStudioRunner,
    OllamaRunner,
    OpenAICompatibleRunner,
    RunnerError,
    RunnerTimeout,
    TokenStream,
    VLLMRunner,
    base_url_for,
    compute_tokens_per_s,
    detect,
    format_bench_table,
    get_runner,
    probe_all,
    run_benchmark,
)
from llm_runners.bench import format_table, summaries_to_json
from llm_runners.cli import SETUP_SNIPPETS, main
from llm_runners.http import parse_ndjson, parse_sse
from tests.fake_servers import FakeOllamaServer, FakeOpenAIServer, split_pieces

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# pure parsing helpers
# --------------------------------------------------------------------------- #
def test_parse_sse_handles_comments_multiline_data_and_done():
    lines = [
        ": keep-alive",
        "event: message",
        'data: {"a": 1}',
        "",
        "data: {\"b\":",
        "data:  2}",  # multi-line data joined with \n; leading space stripped once
        "",
        "data: [DONE]",
        "",
        'data: {"never": "reached"}',
        "",
    ]
    assert list(parse_sse(lines)) == [{"a": 1}, {"b": 2}]


def test_parse_sse_without_trailing_blank_line():
    assert list(parse_sse(['data: {"x": 1}'])) == [{"x": 1}]
    assert list(parse_sse(['data: {"x": 1}', "", "data: [DONE]"])) == [{"x": 1}]


def test_parse_sse_rejects_garbage():
    with pytest.raises(BadResponse):
        list(parse_sse(["data: not json", ""]))


def test_parse_ndjson_skips_blank_lines_and_rejects_garbage():
    assert list(parse_ndjson(['{"a": 1}', "", "  ", '{"b": 2}'])) == [{"a": 1}, {"b": 2}]
    with pytest.raises(BadResponse):
        list(parse_ndjson(["{oops"]))


def test_compute_tokens_per_s():
    assert compute_tokens_per_s(None, 0.1, 1.0) is None
    assert compute_tokens_per_s(0, 0.1, 1.0) is None
    assert compute_tokens_per_s(10, None, 2.0) == pytest.approx(5.0)
    # 11 tokens, first after 0.5 s, last at 1.5 s -> 10 tokens in 1 s of decoding
    assert compute_tokens_per_s(11, 0.5, 1.5) == pytest.approx(10.0)
    # a single token cannot have a decode rate -> fall back to total
    assert compute_tokens_per_s(1, 0.5, 1.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# OpenAI-compatible runner (LM Studio / vLLM / llama-server)
# --------------------------------------------------------------------------- #
def test_openai_list_models(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    assert runner.list_models() == ["fake-model-a", "fake-model-b"]
    assert openai_server.last_request("/v1/models")["method"] == "GET"


def test_openai_chat_non_streaming(openai_server):
    runner = VLLMRunner(base_url=openai_server.base_url)
    result = runner.chat([{"role": "user", "content": "hello there"}], model="fake-model-b", max_tokens=32)
    assert isinstance(result, GenerationResult)
    assert result.text == "Echo: hello there"
    assert result.runner == "vllm"
    assert result.model == "fake-model-b"
    assert result.prompt_tokens == 2
    assert result.completion_tokens == len(split_pieces("Echo: hello there"))
    assert result.ttft_s is None  # not measurable without streaming
    assert result.total_s is not None and result.total_s > 0
    assert result.tokens_per_s is not None and result.tokens_per_s > 0
    assert result.tokens_estimated is False
    sent = openai_server.last_request("/v1/chat/completions")["json"]
    assert sent["stream"] is False
    assert sent["max_tokens"] == 32
    assert sent["messages"] == [{"role": "user", "content": "hello there"}]
    assert "stream_options" not in sent
    assert "total_s" in result.to_dict() and "raw" not in result.to_dict()
    assert "vllm/fake-model-b" in result.summary()


def test_openai_chat_streaming(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    stream = runner.chat("stream me", model="fake-model-a", stream=True, temperature=0.1)
    assert isinstance(stream, TokenStream)
    pieces = list(stream)
    assert pieces == split_pieces("Echo: stream me")
    result = stream.result
    assert result.text == "Echo: stream me"
    assert result.chunks == len(pieces)
    assert result.completion_tokens == len(pieces)  # from the usage trailer
    assert result.prompt_tokens == 2
    assert result.tokens_estimated is False
    assert result.ttft_s is not None and 0 < result.ttft_s <= result.total_s
    assert result.tokens_per_s is not None and result.tokens_per_s > 0
    sent = openai_server.last_request("/v1/chat/completions")["json"]
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["temperature"] == 0.1


def test_openai_streaming_without_usage_counts_chunks(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    runner.stream_usage = False
    result = runner.chat("count me", stream=True).result
    assert result.tokens_estimated is True
    assert result.completion_tokens == result.chunks == len(split_pieces("Echo: count me"))
    assert "~" in result.summary()
    assert "stream_options" not in openai_server.last_request("/v1/chat/completions")["json"]


def test_openai_generate_uses_completions_endpoint(openai_server):
    runner = LlamaCppServerRunner(base_url=openai_server.base_url)
    result = runner.generate("raw prompt", model="fake-model-a", max_tokens=8)
    assert result.text == "Echo: raw prompt"
    assert result.completion_tokens == 3
    sent = openai_server.last_request("/v1/completions")["json"]
    assert sent["prompt"] == "raw prompt" and sent["stream"] is False

    stream = runner.generate("raw stream", model="fake-model-a", stream=True)
    assert "".join(stream) == "Echo: raw stream"
    assert stream.result.completion_tokens == 3
    assert stream.result.ttft_s is not None
    assert openai_server.last_request("/v1/completions")["json"]["stream"] is True


def test_openai_default_model_resolution(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    assert runner.resolve_model() == "fake-model-a"
    result = runner.chat("x")
    assert result.model == "fake-model-a"
    assert openai_server.last_request("/v1/chat/completions")["json"]["model"] == "fake-model-a"

    runner = LMStudioRunner(base_url=openai_server.base_url, default_model="fake-model-b")
    assert runner.chat("x").model == "fake-model-b"
    assert runner.chat("x", model="fake-model-a").model == "fake-model-a"


def test_openai_unknown_model_raises_http_error(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    with pytest.raises(HTTPFailed) as info:
        runner.chat("x", model="nope")
    assert info.value.status == 404
    assert "model 'nope' not found" in str(info.value)
    # streaming surfaces the error at call time, not on the first next()
    with pytest.raises(HTTPFailed):
        runner.chat("x", model="nope", stream=True)


def test_openai_no_models_loaded_is_a_clear_error(openai_server):
    openai_server.models = []
    runner = LMStudioRunner(base_url=openai_server.base_url)
    with pytest.raises(RunnerError) as info:
        runner.chat("x")
    assert "no models" in str(info.value)


def test_openai_extra_options_are_forwarded(openai_server):
    runner = VLLMRunner(base_url=openai_server.base_url)
    runner.chat("x", model="fake-model-a", top_p=0.5, stop=["\n"], seed=7)
    sent = openai_server.last_request("/v1/chat/completions")["json"]
    assert sent["top_p"] == 0.5 and sent["stop"] == ["\n"] and sent["seed"] == 7


def test_openai_api_key_header(openai_server):
    openai_server.api_key = "secret-test-key"
    anonymous = VLLMRunner(base_url=openai_server.base_url)
    assert anonymous.is_available() is True  # 401 still means "a server is there"
    with pytest.raises(HTTPFailed) as info:
        anonymous.list_models()
    assert info.value.status == 401
    with_key = VLLMRunner(base_url=openai_server.base_url, api_key="secret-test-key")
    assert with_key.list_models() == ["fake-model-a", "fake-model-b"]
    assert openai_server.last_request("/v1/models")["headers"]["Authorization"] == "Bearer secret-test-key"
    assert with_key.chat("hi").text == "Echo: hi"


def test_openai_base_url_gets_v1_suffix_when_missing():
    assert OpenAICompatibleRunner(base_url="http://gpu-box:8000").base_url == "http://gpu-box:8000/v1"
    assert OpenAICompatibleRunner(base_url="http://gpu-box:8000/").base_url == "http://gpu-box:8000/v1"
    assert OpenAICompatibleRunner(base_url="http://gpu-box:8000/v1/").base_url == "http://gpu-box:8000/v1"
    assert OpenAICompatibleRunner(base_url="http://proxy/api/v1").base_url == "http://proxy/api/v1"


def test_subclass_defaults():
    assert LMStudioRunner().base_url == "http://localhost:1234/v1"
    assert VLLMRunner().base_url == "http://localhost:8000/v1"
    assert LlamaCppServerRunner().base_url == "http://localhost:8080/v1"
    assert OllamaRunner().base_url == "http://localhost:11434"
    assert [cls.name for cls in RUNNERS.values()] == ["ollama", "lmstudio", "vllm", "llamacpp"]
    assert "setup lmstudio" in LMStudioRunner().hint


# --------------------------------------------------------------------------- #
# Ollama runner
# --------------------------------------------------------------------------- #
def test_ollama_list_models(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    assert runner.is_available() is True
    assert runner.list_models() == ["fake-llama:latest", "fake-coder:7b"]


def test_ollama_generate_non_streaming(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    result = runner.generate("why is the sky blue", max_tokens=16, temperature=0.2)
    assert result.text == "Echo: why is the sky blue"
    assert result.model == "fake-llama:latest"
    assert result.runner == "ollama"
    assert result.prompt_tokens == 5  # prompt_eval_count
    assert result.completion_tokens == 6  # eval_count
    assert result.extra["eval_duration"] == 60_000_000
    assert result.extra["server_tokens_per_s"] == pytest.approx(100.0)
    assert result.extra["done_reason"] == "stop"
    assert result.total_s > 0 and result.tokens_per_s > 0
    sent = ollama_server.last_request("/api/generate")["json"]
    assert sent["stream"] is False
    assert sent["prompt"] == "why is the sky blue"
    assert sent["options"] == {"num_predict": 16, "temperature": 0.2}


def test_ollama_generate_streaming(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    stream = runner.generate("stream", model="fake-coder:7b", stream=True)
    pieces = list(stream)
    assert pieces == split_pieces("Echo: stream")
    result = stream.result
    assert result.model == "fake-coder:7b"
    assert result.completion_tokens == 2 and result.prompt_tokens == 1
    assert result.tokens_estimated is False
    assert result.ttft_s is not None and result.ttft_s > 0
    assert result.total_s >= result.ttft_s
    assert result.extra["server_tokens_per_s"] == pytest.approx(100.0)
    assert result.raw["done"] is True
    assert ollama_server.last_request("/api/generate")["json"]["stream"] is True


def test_ollama_chat_both_modes(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi ollama"}]
    result = runner.chat(messages)
    assert result.text == "Echo: hi ollama"
    assert result.completion_tokens == 3 and result.prompt_tokens == 2
    assert ollama_server.last_request("/api/chat")["json"]["messages"] == messages

    stream = runner.chat("hi again", stream=True)
    assert "".join(stream) == "Echo: hi again"
    assert stream.result.completion_tokens == 3
    assert stream.result.ttft_s is not None


def test_ollama_option_mapping(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    runner.generate("x", num_ctx=2048, top_p=0.9, system="You are terse", keep_alive="5m", options={"seed": 1})
    sent = ollama_server.last_request("/api/generate")["json"]
    assert sent["system"] == "You are terse"
    assert sent["keep_alive"] == "5m"
    assert sent["options"]["num_ctx"] == 2048
    assert sent["options"]["top_p"] == 0.9
    assert sent["options"]["seed"] == 1
    assert sent["options"]["num_predict"] == 256


def test_ollama_unknown_model(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    with pytest.raises(HTTPFailed) as info:
        runner.generate("x", model="missing:latest")
    assert info.value.status == 404 and "missing:latest" in str(info.value)


def test_ollama_via_openai_dialect_is_not_confused(ollama_server):
    # An OpenAI-style runner pointed at the Ollama fake must say "not available"
    # instead of crashing (the fake has no /v1/models).
    assert LMStudioRunner(base_url=ollama_server.base_url).is_available() is False


# --------------------------------------------------------------------------- #
# errors, availability, timeouts
# --------------------------------------------------------------------------- #
def test_server_down_is_available_false_and_fast(dead_url):
    for runner in (OllamaRunner(base_url=dead_url), LMStudioRunner(base_url=dead_url)):
        start = time.perf_counter()
        assert runner.is_available(timeout=0.5) is False
        assert time.perf_counter() - start < 1.5


def test_server_down_generate_raises_helpful_error(dead_url):
    runner = VLLMRunner(base_url=dead_url)
    with pytest.raises(ConnectionFailed) as info:
        runner.generate("x", model="m")
    message = str(info.value)
    assert dead_url in message
    assert "is vllm running" in message and "setup vllm" in message
    assert isinstance(info.value, RunnerError)

    ollama = OllamaRunner(base_url=dead_url)
    with pytest.raises(ConnectionFailed) as info:
        ollama.list_models()
    assert "setup ollama" in str(info.value)


def test_timeout_before_first_byte():
    with FakeOpenAIServer(response_delay=1.0) as server:
        runner = LMStudioRunner(base_url=server.base_url, timeout=0.3)
        assert runner.is_available(timeout=0.2) is False
        start = time.perf_counter()
        with pytest.raises(RunnerTimeout) as info:
            runner.chat("x", model="fake-model-a")
        assert time.perf_counter() - start < 1.0
        assert "timed out after 0.3s" in str(info.value)
        assert isinstance(info.value, ConnectionFailed)


def test_timeout_mid_stream():
    with FakeOllamaServer(chunk_delay=1.0) as server:
        runner = OllamaRunner(base_url=server.base_url, timeout=0.3)
        stream = runner.generate("x", model="fake-llama:latest", stream=True)
        with pytest.raises(RunnerTimeout):
            list(stream)


def test_bad_url_is_a_connection_error():
    with pytest.raises(ConnectionFailed):
        OllamaRunner(base_url="notaurl").list_models()


def test_invalid_messages_rejected(openai_server):
    runner = LMStudioRunner(base_url=openai_server.base_url)
    with pytest.raises(ValueError):
        runner.chat([{"role": "user"}])
    with pytest.raises(ValueError):
        runner.chat([])


# --------------------------------------------------------------------------- #
# registry and environment overrides
# --------------------------------------------------------------------------- #
def test_registry_env_overrides(monkeypatch):
    assert get_runner("vllm").base_url == "http://localhost:8000/v1"
    monkeypatch.setenv("VLLM_BASE_URL", "http://gpu-box:9000/v1/")
    assert get_runner("vllm").base_url == "http://gpu-box:9000/v1"
    assert get_runner("vllm", base_url="http://explicit:1/v1").base_url == "http://explicit:1/v1"

    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11435")  # Ollama-style, no scheme
    assert get_runner("ollama").base_url == "http://127.0.0.1:11435"
    assert base_url_for("ollama", env={"OLLAMA_HOST": "https://ollama.internal"}) == "https://ollama.internal"
    assert base_url_for("ollama", env={}) == "http://localhost:11434"

    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://studio:1234")
    assert get_runner("lmstudio").base_url == "http://studio:1234/v1"
    monkeypatch.setenv("LLAMACPP_BASE_URL", "http://cpp:8081")
    monkeypatch.setenv("LLAMACPP_API_KEY", "k-test")
    runner = get_runner("llamacpp", timeout=5)
    assert runner.base_url == "http://cpp:8081/v1" and runner.api_key == "k-test" and runner.timeout == 5


def test_get_runner_unknown_name():
    with pytest.raises(ValueError) as info:
        get_runner("gpt-in-a-box")
    assert "ollama" in str(info.value) and "llamacpp" in str(info.value)


def test_detect_finds_only_running_fakes(fakes_env):
    start = time.perf_counter()
    found = detect(timeout=0.5)
    elapsed = time.perf_counter() - start
    assert [r.name for r in found] == ["ollama", "lmstudio"]
    assert found[0].base_url == fakes_env["ollama"].base_url
    assert found[1].base_url == fakes_env["openai"].base_url
    assert elapsed < 2.0
    assert [r.name for r in detect(timeout=0.5, parallel=False)] == ["ollama", "lmstudio"]
    assert [r.name for r in detect(names_filter=["vllm", "lmstudio"])] == ["lmstudio"]
    status = {r.name: up for r, up in probe_all(timeout=0.5)}
    assert status == {"ollama": True, "lmstudio": True, "vllm": False, "llamacpp": False}


def test_detect_returns_nothing_when_all_down(monkeypatch, dead_url):
    for var in ("OLLAMA_HOST", "LMSTUDIO_BASE_URL", "VLLM_BASE_URL", "LLAMACPP_BASE_URL"):
        monkeypatch.setenv(var, dead_url)
    assert detect(timeout=0.5) == []


# --------------------------------------------------------------------------- #
# benchmark
# --------------------------------------------------------------------------- #
def test_bench_runs_and_formats_table(openai_server, ollama_server):
    runners = [LMStudioRunner(base_url=openai_server.base_url), OllamaRunner(base_url=ollama_server.base_url)]
    progress = []
    summaries = run_benchmark(runners, prompt="bench me please", runs=2, max_tokens=16, on_progress=progress.append)
    assert [s.runner for s in summaries] == ["lmstudio", "ollama"]
    for summary in summaries:
        assert len(summary.runs) == 2 and len(summary.ok_runs) == 2
        assert summary.mean_ttft_s is not None and summary.mean_ttft_s > 0
        assert summary.mean_tokens_per_s is not None and summary.mean_tokens_per_s > 0
        assert summary.best_tokens_per_s >= summary.mean_tokens_per_s - 1e-9
        assert summary.mean_completion_tokens == len(split_pieces("Echo: bench me please"))
        assert summary.first_error is None
    # warmup + 2 runs = 3 chat requests per runner
    assert len(openai_server.requests_to("/v1/chat/completions")) == 3
    assert len(ollama_server.requests_to("/api/chat")) == 3
    assert any("warmup" in line for line in progress) and any("run 2/2" in line for line in progress)

    table = format_bench_table(summaries)
    lines = table.splitlines()
    assert lines[0].split()[:3] == ["runner", "model", "ok/runs"]
    assert lines[1].startswith("---")
    assert "lmstudio" in lines[2] and "fake-model-a" in lines[2] and "2/2" in lines[2]
    assert "ollama" in lines[3] and "fake-llama:latest" in lines[3]

    data = json.loads(summaries_to_json(summaries))
    assert data[0]["runner"] == "lmstudio" and data[0]["ok_runs"] == 2 and len(data[0]["runs"]) == 2


def test_bench_generate_mode_and_no_warmup(ollama_server):
    runner = OllamaRunner(base_url=ollama_server.base_url)
    [summary] = run_benchmark([runner], prompt="p", runs=1, mode="generate", warmup=False, model="fake-coder:7b")
    assert summary.model == "fake-coder:7b" and len(summary.ok_runs) == 1
    assert len(ollama_server.requests_to("/api/generate")) == 1
    with pytest.raises(ValueError):
        run_benchmark([runner], prompt="p", mode="nope")


def test_bench_records_errors_for_dead_runner(dead_url, openai_server):
    runners = [VLLMRunner(base_url=dead_url), LMStudioRunner(base_url=openai_server.base_url)]
    summaries = run_benchmark(runners, prompt="x", runs=2, warmup=False)
    dead, alive = summaries
    assert dead.ok_runs == [] and len(dead.errors) == 2
    assert "could not connect" in dead.first_error
    assert dead.mean_ttft_s is None
    assert len(alive.ok_runs) == 2
    table = format_bench_table(summaries)
    assert "0/2" in table and "error: could not connect" in table and "2/2" in table


def test_format_table_alignment():
    table = format_table(["name", "n"], [["a", 1], ["longer", 22]], align=["<", ">"])
    # right-aligned columns align their header too
    assert table.splitlines() == ["name     n", "------  --", "a        1", "longer  22"]


# --------------------------------------------------------------------------- #
# in-process llama.cpp (optional dependency, stubbed)
# --------------------------------------------------------------------------- #
def test_llamacpp_inprocess_without_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)  # makes `import llama_cpp` fail
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    runner = LlamaCppInProcessRunner(model_path=str(model))
    assert runner.is_available() is False
    with pytest.raises(RunnerError) as info:
        runner.generate("x")
    assert "pip install llama-cpp-python" in str(info.value)
    with pytest.raises(ValueError):
        LlamaCppInProcessRunner()


class _StubLlama:
    """Minimal stand-in for ``llama_cpp.Llama``."""

    instances = []

    def __init__(self, model_path=None, **kwargs):
        self.model_path = model_path
        self.kwargs = kwargs
        self.repo_id = None
        _StubLlama.instances.append(self)

    @classmethod
    def from_pretrained(cls, repo_id, filename=None, **kwargs):
        inst = cls(model_path=f"{repo_id}/{filename}", **kwargs)
        inst.repo_id = repo_id
        return inst

    def __call__(self, prompt, max_tokens=16, temperature=0.8, stream=False, **kwargs):
        text = f"Echo: {prompt}"
        if stream:
            return iter([{"choices": [{"text": p, "finish_reason": None}]} for p in split_pieces(text)])
        return {
            "choices": [{"text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": len(split_pieces(text))},
        }

    def create_chat_completion(self, messages, max_tokens=16, temperature=0.8, stream=False, **kwargs):
        text = f"Echo: {messages[-1]['content']}"
        if stream:
            chunks = [{"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}]
            chunks += [{"choices": [{"delta": {"content": p}, "finish_reason": None}]} for p in split_pieces(text)]
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            return iter(chunks)
        return {
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": len(split_pieces(text))},
        }


def test_llamacpp_inprocess_with_stub_module(monkeypatch, tmp_path):
    module = types.ModuleType("llama_cpp")
    module.Llama = _StubLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    _StubLlama.instances.clear()

    runner = LlamaCppInProcessRunner(model_path=str(tmp_path / "missing.gguf"))
    assert runner.is_available() is False  # file does not exist

    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    runner = LlamaCppInProcessRunner(model_path=str(model), n_ctx=512, n_gpu_layers=-1)
    assert runner.is_available() is True
    assert runner.list_models() == [str(model)]
    assert _StubLlama.instances == []  # nothing loaded yet (lazy)

    result = runner.generate("in process")
    assert result.text == "Echo: in process" and result.completion_tokens == 3
    assert result.runner == "llamacpp-inprocess" and result.model == str(model)
    assert len(_StubLlama.instances) == 1
    assert _StubLlama.instances[0].kwargs == {"n_ctx": 512, "n_gpu_layers": -1, "verbose": False}

    stream = runner.chat("chat please", stream=True)
    assert "".join(stream) == "Echo: chat please"
    assert stream.result.tokens_estimated is True and stream.result.completion_tokens == 3
    assert runner.chat("plain").text == "Echo: plain"
    assert "".join(runner.generate("g", stream=True)) == "Echo: g"
    assert len(_StubLlama.instances) == 1  # model loaded once

    hub = LlamaCppInProcessRunner(repo_id="org/model-GGUF", filename="*Q4_K_M.gguf")
    assert hub.is_available() is True
    assert hub.chat("hub").text == "Echo: hub"
    assert _StubLlama.instances[-1].repo_id == "org/model-GGUF"


# --------------------------------------------------------------------------- #
# CLI (in-process via main(argv))
# --------------------------------------------------------------------------- #
def test_cli_detect_table_and_json(fakes_env, capsys):
    assert main(["detect"]) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0].split()[:2] == ["runner", "base"]
    row = {line.split()[0]: line for line in lines[2:]}
    assert " up " in row["ollama"] and "fake-llama:latest" in row["ollama"]
    assert " up " in row["lmstudio"] and "fake-model-a, fake-model-b" in row["lmstudio"]
    assert " down " in row["vllm"] and " down " in row["llamacpp"]

    assert main(["detect", "--json"]) == 0
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert {d["runner"]: d["available"] for d in data} == {
        "ollama": True, "lmstudio": True, "vllm": False, "llamacpp": False,
    }
    assert data[0]["models"] == ["fake-llama:latest", "fake-coder:7b"]

    assert main(["detect", "--runner", "vllm"]) == 1
    out, err = capsys.readouterr()
    assert "down" in out and "No local LLM server" in err


def test_cli_detect_nothing_running(monkeypatch, dead_url, capsys):
    for var in ("OLLAMA_HOST", "LMSTUDIO_BASE_URL", "VLLM_BASE_URL", "LLAMACPP_BASE_URL"):
        monkeypatch.setenv(var, dead_url)
    assert main(["detect"]) == 1
    out, err = capsys.readouterr()
    assert out.count("down") == 4 and "setup <runner>" in err


def test_cli_models(fakes_env, capsys):
    assert main(["models", "--runner", "lmstudio"]) == 0
    out, _ = capsys.readouterr()
    assert "fake-model-a" in out and "fake-model-b" in out and "fake-llama" not in out

    assert main(["models"]) == 0  # every running runtime
    out, _ = capsys.readouterr()
    assert "fake-llama:latest" in out and "fake-model-a" in out

    assert main(["models", "--json"]) == 0
    out, _ = capsys.readouterr()
    assert json.loads(out) == {
        "ollama": ["fake-llama:latest", "fake-coder:7b"],
        "lmstudio": ["fake-model-a", "fake-model-b"],
    }

    assert main(["models", "--runner", "vllm"]) == 1  # dead port -> helpful error, exit 1
    _, err = capsys.readouterr()
    assert "error: could not connect" in err and "setup vllm" in err


def test_cli_ask_plain_stream_and_json(fakes_env, capsys):
    assert main(["ask", "hello", "world", "--runner", "lmstudio", "--model", "fake-model-b"]) == 0
    out, err = capsys.readouterr()
    assert out == "Echo: hello world\n"
    assert "lmstudio/fake-model-b" in err and "tokens" in err and "tok/s" in err
    sent = fakes_env["openai"].last_request("/v1/chat/completions")["json"]
    assert sent["messages"] == [{"role": "user", "content": "hello world"}] and sent["stream"] is False

    assert main(["ask", "stream it", "--runner", "ollama", "--stream", "--system", "be brief"]) == 0
    out, err = capsys.readouterr()
    assert out == "Echo: stream it\n"
    assert "TTFT" in err
    sent = fakes_env["ollama"].last_request("/api/chat")["json"]
    assert sent["messages"][0] == {"role": "system", "content": "be brief"} and sent["stream"] is True

    assert main(["ask", "raw", "--runner", "ollama", "--completion", "--json", "--max-tokens", "9"]) == 0
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert data["text"] == "Echo: raw" and data["runner"] == "ollama" and data["completion_tokens"] == 2
    assert fakes_env["ollama"].last_request("/api/generate")["json"]["options"]["num_predict"] == 9

    # no --runner: the first detected runtime is used (ollama comes first)
    assert main(["ask", "auto"]) == 0
    out, err = capsys.readouterr()
    assert out == "Echo: auto\n" and "[using ollama at" in err

    # --base-url with an explicit runner
    assert main(["ask", "direct", "--runner", "vllm", "--base-url", fakes_env["openai"].base_url]) == 0
    out, _ = capsys.readouterr()
    assert out == "Echo: direct\n"


def test_cli_ask_errors(fakes_env, capsys):
    assert main(["ask", "x", "--runner", "vllm"]) == 1
    _, err = capsys.readouterr()
    assert "error: could not connect" in err
    assert main(["ask", "x", "--base-url", "http://localhost:1"]) == 1
    _, err = capsys.readouterr()
    assert "--base-url needs --runner" in err
    assert main(["ask", "x", "--runner", "lmstudio", "--model", "nope"]) == 1
    _, err = capsys.readouterr()
    assert "HTTP 404" in err


def test_cli_bench(fakes_env, capsys):
    assert main(["bench", "--prompt", "hi", "--runs", "2", "--max-tokens", "8"]) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0].split()[:3] == ["runner", "model", "ok/runs"]
    assert any(line.startswith("ollama") and "2/2" in line for line in lines)
    assert any(line.startswith("lmstudio") and "2/2" in line for line in lines)
    assert "benchmarking 2 runner(s)" in err and "run 2/2" in err

    assert main(["bench", "--prompt", "hi", "--runs", "1", "--runner", "lmstudio", "--json", "--quiet"]) == 0
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert len(data) == 1 and data[0]["runner"] == "lmstudio" and data[0]["ok_runs"] == 1
    assert err == ""

    assert main(["bench", "--runs", "1", "--runner", "vllm", "--quiet", "--no-warmup"]) == 1
    out, _ = capsys.readouterr()
    assert "0/1" in out and "error: could not connect" in out


def test_cli_setup_prints_commands(capsys):
    assert main(["setup", "ollama"]) == 0
    out, _ = capsys.readouterr()
    assert "curl -fsSL https://ollama.com/install.sh | sh" in out
    assert "ollama pull deepseek-r1" in out and "ollama run deepseek-r1" in out
    assert "pip install ollama" in out and "vllm serve" not in out

    assert main(["setup", "vllm"]) == 0
    out, _ = capsys.readouterr()
    assert "pip install vllm" in out
    assert "vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" in out
    assert "python -m vllm.entrypoints.openai.api_server --model" in out
    assert "from vllm import LLM, SamplingParams" in out

    assert main(["setup", "llamacpp"]) == 0
    out, _ = capsys.readouterr()
    assert "llama-server -m model.gguf --port 8080" in out
    assert "pip install llama-cpp-python" in out and "Llama.from_pretrained(repo_id=" in out

    assert main(["setup", "lmstudio"]) == 0
    out, _ = capsys.readouterr()
    assert "http://localhost:1234/v1" in out and "https://lmstudio.ai/models" in out

    assert main(["setup"]) == 0  # everything
    out, _ = capsys.readouterr()
    for name in SETUP_SNIPPETS:
        assert f"--runner {name}" in out

    with pytest.raises(SystemExit) as info:  # argparse rejects unknown runtimes
        main(["setup", "nope"])
    assert info.value.code == 2


# --------------------------------------------------------------------------- #
# CLI (real subprocess: `python -m llm_runners ...`)
# --------------------------------------------------------------------------- #
def _run_cli(args, env_extra=None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "llm_runners", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
    )


def test_cli_subprocess_setup_and_version():
    proc = _run_cli(["setup", "vllm"])
    assert proc.returncode == 0, proc.stderr
    assert "vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" in proc.stdout
    proc = _run_cli(["--version"])
    assert proc.returncode == 0 and "local-llm-runners" in proc.stdout


def test_cli_subprocess_detect_and_ask_against_fakes(fakes_env):
    env = {
        "OLLAMA_HOST": fakes_env["ollama"].base_url,
        "LMSTUDIO_BASE_URL": fakes_env["openai"].base_url,
        "VLLM_BASE_URL": fakes_env["dead"],
        "LLAMACPP_BASE_URL": fakes_env["dead"],
    }
    proc = _run_cli(["detect"], env)
    assert proc.returncode == 0, proc.stderr
    assert "ollama" in proc.stdout and "up" in proc.stdout and "down" in proc.stdout

    proc = _run_cli(["ask", "ping from a subprocess", "--runner", "lmstudio", "--stream"], env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "Echo: ping from a subprocess\n"
    assert "lmstudio/fake-model-a" in proc.stderr
