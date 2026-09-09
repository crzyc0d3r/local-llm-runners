"""pytest fixtures: fake servers on random ports, a dead port, clean environment.

Everything runs offline; no real LLM runtime is contacted.  The environment
variables the registry honours are removed for every test so a developer's
real ``OLLAMA_HOST`` or a locally running Ollama never leaks into the suite.
"""
from __future__ import annotations

import socket

import pytest

from tests.fake_servers import FakeOllamaServer, FakeOpenAIServer

ENV_VARS = (
    "OLLAMA_HOST",
    "LMSTUDIO_BASE_URL",
    "VLLM_BASE_URL",
    "LLAMACPP_BASE_URL",
    "LMSTUDIO_API_KEY",
    "VLLM_API_KEY",
    "LLAMACPP_API_KEY",
)


def free_port() -> int:
    """A TCP port nothing is listening on (bind to 0, read the number, close)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # local servers must not be routed through a proxy, and the library
    # ignores these anyway - but keep subprocess tests clean too
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def openai_server():
    """Fake OpenAI-compatible server (LM Studio / vLLM / llama-server look-alike)."""
    with FakeOpenAIServer() as server:
        yield server


@pytest.fixture
def ollama_server():
    """Fake Ollama server."""
    with FakeOllamaServer() as server:
        yield server


@pytest.fixture
def dead_url() -> str:
    """Base URL of a port where nothing listens (connection refused)."""
    return f"http://127.0.0.1:{free_port()}"


@pytest.fixture
def fakes_env(monkeypatch, openai_server, ollama_server, dead_url):
    """Point every registry runner somewhere: two fakes up, two dead ports."""
    monkeypatch.setenv("OLLAMA_HOST", ollama_server.base_url)
    monkeypatch.setenv("LMSTUDIO_BASE_URL", openai_server.base_url)
    monkeypatch.setenv("VLLM_BASE_URL", dead_url + "/v1")
    monkeypatch.setenv("LLAMACPP_BASE_URL", dead_url + "/v1")
    return {"openai": openai_server, "ollama": ollama_server, "dead": dead_url}
