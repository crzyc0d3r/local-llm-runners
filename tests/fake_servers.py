"""Stdlib-only fake LLM servers used by the test-suite (and handy for demos).

* :class:`FakeOpenAIServer` mimics LM Studio / vLLM / llama-server:
  ``GET /v1/models``, ``POST /v1/chat/completions`` and ``POST /v1/completions``,
  with and without ``stream: true`` (SSE, ``data: [DONE]`` terminated, optional
  usage trailer when ``stream_options.include_usage`` is set).
* :class:`FakeOllamaServer` mimics Ollama's native API: ``GET /api/tags``,
  ``POST /api/generate`` and ``POST /api/chat`` with NDJSON streaming and the
  ``prompt_eval_count`` / ``eval_count`` / ``*_duration`` counters.

Both bind ``127.0.0.1`` on a random free port, run in a daemon thread and log
every request in ``server.requests`` so tests can assert on the exact payload
a runner sent.  Replies are deterministic: ``"Echo: <prompt>"`` unless a
custom ``reply`` (string or callable) is given.  ``chunk_delay`` (seconds
between streamed pieces) and ``response_delay`` (before the first byte) make
timing and timeout behaviour testable.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def split_pieces(text: str) -> List[str]:
    """Split a reply into word-sized streaming pieces (whitespace attached)."""
    return re.findall(r"\S+\s*", text) or [text]


def count_tokens(text: str) -> int:
    return len(text.split())


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    fake: "FakeServer"

    def handle_error(self, request, client_address):  # noqa: D401 - socketserver hook
        exc = sys.exc_info()[1]
        if isinstance(exc, _CLIENT_GONE):
            return  # the client gave up (timeout tests) - not interesting
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FakeLLM/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # silence the default stderr log
        pass

    @property
    def fake(self) -> "FakeServer":
        return self.server.fake  # type: ignore[attr-defined]

    # -- request helpers -----------------------------------------------------
    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _record(self, payload: Optional[Dict[str, Any]]) -> None:
        self.fake.requests.append(
            {"method": self.command, "path": self.path, "headers": dict(self.headers.items()), "json": payload}
        )

    def _before(self) -> None:
        if self.fake.response_delay:
            time.sleep(self.fake.response_delay)

    def _pause(self) -> None:
        if self.fake.chunk_delay:
            time.sleep(self.fake.chunk_delay)

    # -- response helpers ----------------------------------------------------
    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, text: str, status: int = 200) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _begin_stream(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _end_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _sse(self, obj: Any) -> None:
        self._chunk(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")

    def _ndjson(self, obj: Any) -> None:
        self._chunk(json.dumps(obj).encode("utf-8") + b"\n")

    # -- dispatch ------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self._before()
        self._record(None)
        try:
            self.handle_get()
        except _CLIENT_GONE:
            pass

    def do_POST(self) -> None:  # noqa: N802
        self._before()
        payload = self._read_body()
        self._record(payload)
        try:
            self.handle_post(payload)
        except _CLIENT_GONE:
            pass

    def handle_get(self) -> None:
        raise NotImplementedError

    def handle_post(self, payload: Dict[str, Any]) -> None:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# OpenAI-compatible fake (LM Studio / vLLM / llama-server)
# --------------------------------------------------------------------------- #
class _OpenAIHandler(_Handler):
    def _error(self, message: str, status: int, code: str = "invalid_request_error") -> None:
        self._send_json({"error": {"message": message, "type": code, "code": code}}, status)

    def handle_get(self) -> None:
        if self.fake.api_key and not self._authorized():
            return self._error("invalid API key", 401, "authentication_error")
        if self.path == "/v1/models":
            data = [{"id": m, "object": "model", "created": 0, "owned_by": "fake"} for m in self.fake.models]
            return self._send_json({"object": "list", "data": data})
        self._error(f"unknown path {self.path}", 404, "not_found")

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.fake.api_key}"

    def handle_post(self, payload: Dict[str, Any]) -> None:
        if self.fake.api_key and not self._authorized():
            return self._error("invalid API key", 401, "authentication_error")
        if self.path == "/v1/chat/completions":
            return self._chat(payload)
        if self.path == "/v1/completions":
            return self._completion(payload)
        self._error(f"unknown path {self.path}", 404, "not_found")

    def _check_model(self, payload: Dict[str, Any]) -> Optional[str]:
        model = payload.get("model")
        if model not in self.fake.models:
            self._error(f"model '{model}' not found", 404, "model_not_found")
            return None
        return model

    def _chat(self, payload: Dict[str, Any]) -> None:
        model = self._check_model(payload)
        if model is None:
            return
        messages = payload.get("messages") or []
        prompt = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        reply = self.fake.reply_for(prompt)
        pieces = split_pieces(reply)
        usage = {
            "prompt_tokens": count_tokens(prompt),
            "completion_tokens": len(pieces),
            "total_tokens": count_tokens(prompt) + len(pieces),
        }
        created = int(time.time())
        cid = "chatcmpl-fake"
        if not payload.get("stream"):
            return self._send_json(
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                    ],
                    "usage": usage,
                }
            )
        include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))

        def event(delta: Dict[str, Any], finish: Optional[str] = None) -> Dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        self._begin_stream("text/event-stream")
        self._chunk(b": keep-alive\n\n")  # comment line, as some proxies send
        self._sse(event({"role": "assistant", "content": ""}))
        for piece in pieces:
            self._pause()
            self._sse(event({"content": piece}))
        self._sse(event({}, "stop"))
        if include_usage:
            self._sse(
                {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [], "usage": usage}
            )
        self._chunk(b"data: [DONE]\n\n")
        self._end_stream()

    def _completion(self, payload: Dict[str, Any]) -> None:
        model = self._check_model(payload)
        if model is None:
            return
        prompt = payload.get("prompt") or ""
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        reply = self.fake.reply_for(prompt)
        pieces = split_pieces(reply)
        usage = {
            "prompt_tokens": count_tokens(prompt),
            "completion_tokens": len(pieces),
            "total_tokens": count_tokens(prompt) + len(pieces),
        }
        created = int(time.time())
        cid = "cmpl-fake"
        if not payload.get("stream"):
            return self._send_json(
                {
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "text": reply, "finish_reason": "stop", "logprobs": None}],
                    "usage": usage,
                }
            )
        include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))

        def event(text: str, finish: Optional[str] = None) -> Dict[str, Any]:
            return {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}],
            }

        self._begin_stream("text/event-stream")
        for piece in pieces:
            self._pause()
            self._sse(event(piece))
        self._sse(event("", "stop"))
        if include_usage:
            self._sse({"id": cid, "object": "text_completion", "created": created, "model": model,
                       "choices": [], "usage": usage})
        self._chunk(b"data: [DONE]\n\n")
        self._end_stream()


# --------------------------------------------------------------------------- #
# Ollama fake
# --------------------------------------------------------------------------- #
class _OllamaHandler(_Handler):
    def handle_get(self) -> None:
        if self.path == "/api/tags":
            models = [
                {
                    "name": m,
                    "model": m,
                    "modified_at": "2025-01-01T00:00:00Z",
                    "size": 1234,
                    "digest": "fake",
                    "details": {"family": "fake", "parameter_size": "1B", "quantization_level": "Q4_0"},
                }
                for m in self.fake.models
            ]
            return self._send_json({"models": models})
        if self.path == "/":
            return self._send_text("Ollama is running")
        self._send_json({"error": "404 page not found"}, 404)

    def handle_post(self, payload: Dict[str, Any]) -> None:
        if self.path == "/api/generate":
            return self._generate(payload)
        if self.path == "/api/chat":
            return self._chat(payload)
        self._send_json({"error": "404 page not found"}, 404)

    def _check_model(self, payload: Dict[str, Any]) -> Optional[str]:
        model = payload.get("model")
        if model not in self.fake.models:
            self._send_json({"error": f"model '{model}' not found"}, 404)
            return None
        return model

    @staticmethod
    def _counters(prompt: str, pieces: Sequence[str]) -> Dict[str, Any]:
        per_token_ns = 10_000_000  # 10 ms per token -> 100 tok/s server-side
        return {
            "done_reason": "stop",
            "total_duration": 50_000_000 + len(pieces) * per_token_ns,
            "load_duration": 5_000_000,
            "prompt_eval_count": count_tokens(prompt),
            "prompt_eval_duration": 20_000_000,
            "eval_count": len(pieces),
            "eval_duration": len(pieces) * per_token_ns,
        }

    def _generate(self, payload: Dict[str, Any]) -> None:
        model = self._check_model(payload)
        if model is None:
            return
        prompt = payload.get("prompt") or ""
        reply = self.fake.reply_for(prompt)
        pieces = split_pieces(reply)
        stamp = "2025-01-01T00:00:00Z"
        counters = self._counters(prompt, pieces)
        if not payload.get("stream", True):  # Ollama streams unless told otherwise
            return self._send_json(
                {"model": model, "created_at": stamp, "response": reply, "done": True, "context": [1, 2, 3], **counters}
            )
        self._begin_stream("application/x-ndjson")
        for piece in pieces:
            self._pause()
            self._ndjson({"model": model, "created_at": stamp, "response": piece, "done": False})
        self._ndjson({"model": model, "created_at": stamp, "response": "", "done": True, "context": [1, 2, 3], **counters})
        self._end_stream()

    def _chat(self, payload: Dict[str, Any]) -> None:
        model = self._check_model(payload)
        if model is None:
            return
        messages = payload.get("messages") or []
        prompt = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        reply = self.fake.reply_for(prompt)
        pieces = split_pieces(reply)
        stamp = "2025-01-01T00:00:00Z"
        counters = self._counters(prompt, pieces)
        if not payload.get("stream", True):
            return self._send_json(
                {"model": model, "created_at": stamp, "message": {"role": "assistant", "content": reply},
                 "done": True, **counters}
            )
        self._begin_stream("application/x-ndjson")
        for piece in pieces:
            self._pause()
            self._ndjson(
                {"model": model, "created_at": stamp, "message": {"role": "assistant", "content": piece}, "done": False}
            )
        self._ndjson(
            {"model": model, "created_at": stamp, "message": {"role": "assistant", "content": ""}, "done": True, **counters}
        )
        self._end_stream()


# --------------------------------------------------------------------------- #
# Server wrappers
# --------------------------------------------------------------------------- #
Reply = Union[None, str, Callable[[str], str]]


class FakeServer:
    """Base wrapper: random port, background thread, request log."""

    handler_cls = _Handler
    default_models: Sequence[str] = ()
    base_path = ""

    def __init__(
        self,
        models: Optional[Sequence[str]] = None,
        reply: Reply = None,
        chunk_delay: float = 0.002,
        response_delay: float = 0.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.models = list(models) if models is not None else list(self.default_models)
        self._reply = reply
        self.chunk_delay = chunk_delay
        self.response_delay = response_delay
        self.api_key = api_key
        self.requests: List[Dict[str, Any]] = []
        self.httpd = _Server(("127.0.0.1", 0), self.handler_cls)
        self.httpd.fake = self
        self._thread: Optional[threading.Thread] = None

    def reply_for(self, prompt: str) -> str:
        if callable(self._reply):
            return self._reply(prompt)
        if isinstance(self._reply, str):
            return self._reply
        return f"Echo: {prompt}"

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def base_url(self) -> str:
        """What a runner should be pointed at (includes ``/v1`` for the OpenAI fake)."""
        return self.url + self.base_path

    def start(self) -> "FakeServer":
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True, name=type(self).__name__
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def __enter__(self) -> "FakeServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def requests_to(self, path: str) -> List[Dict[str, Any]]:
        return [r for r in self.requests if r["path"] == path]

    def last_request(self, path: Optional[str] = None) -> Dict[str, Any]:
        matching = self.requests_to(path) if path else self.requests
        if not matching:
            raise AssertionError(f"no request recorded for {path or 'any path'}")
        return matching[-1]


class FakeOpenAIServer(FakeServer):
    handler_cls = _OpenAIHandler
    default_models = ("fake-model-a", "fake-model-b")
    base_path = "/v1"


class FakeOllamaServer(FakeServer):
    handler_cls = _OllamaHandler
    default_models = ("fake-llama:latest", "fake-coder:7b")
    base_path = ""


if __name__ == "__main__":  # pragma: no cover - manual demo
    with FakeOpenAIServer() as oai, FakeOllamaServer() as oll:
        print(f"fake OpenAI-compatible server: {oai.base_url}")
        print(f"fake Ollama server:            {oll.base_url}")
        print("press Ctrl+C to stop")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
