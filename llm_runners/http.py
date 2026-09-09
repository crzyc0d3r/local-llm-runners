"""Tiny stdlib-only HTTP helper shared by every runner.

Only :mod:`urllib`, :mod:`http.client` and :mod:`json` are used, which is what
keeps the package free of third-party runtime dependencies.  It offers:

* :func:`get_json` / :func:`post_json` - one-shot JSON requests with a timeout
* :func:`stream_sse` - POST, then iterate ``data: {...}`` server-sent events
  until ``data: [DONE]`` (OpenAI-style streaming)
* :func:`stream_ndjson` - POST, then iterate newline-delimited JSON objects
  (Ollama-style streaming)
* :func:`parse_sse` / :func:`parse_ndjson` - the pure parsers behind the two
  streaming helpers (handy for unit tests)
* a small exception hierarchy (:class:`RunnerError` and friends) that turns
  urllib's nested errors into messages a human can act on

Proxies configured through ``HTTP_PROXY``/``HTTPS_PROXY`` are deliberately
ignored: every request here targets a local server, and routing that through a
corporate proxy is a classic source of "connection refused" confusion.
"""
from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Iterator, Optional

DEFAULT_TIMEOUT = 120.0
USER_AGENT = "local-llm-runners/0.1"

# Never route local servers through a proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class RunnerError(Exception):
    """Base class for every error raised by this package."""


class ConnectionFailed(RunnerError):
    """The server could not be reached (refused, unreachable, reset, bad URL)."""

    def __init__(self, url: str, reason: object, hint: str = "") -> None:
        self.url = url
        self.reason = reason
        self.hint = hint
        message = f"could not connect to {url}: {reason}"
        if hint:
            message += f" -- {hint}"
        super().__init__(message)


class RunnerTimeout(ConnectionFailed):
    """The server did not answer (or stopped answering) within the timeout."""

    def __init__(self, url: str, timeout: Optional[float], hint: str = "") -> None:
        self.timeout = timeout
        reason = f"timed out after {timeout:g}s" if timeout is not None else "timed out"
        super().__init__(url, reason, hint)


class HTTPFailed(RunnerError):
    """The server answered with a non-2xx status."""

    def __init__(self, status: int, url: str, body: str) -> None:
        self.status = status
        self.url = url
        self.body = body
        super().__init__(f"HTTP {status} from {url}: {_short(body) or '(empty body)'}")


class BadResponse(RunnerError):
    """The server answered, but not with the JSON we expected."""


class ServerError(RunnerError):
    """The server returned an in-band error object (for example ``{"error": ...}``)."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _short(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _loads(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        raise BadResponse(f"non-JSON {what}: {_short(text) or '(empty)'}") from None


def extract_error(data: Any) -> Optional[str]:
    """Return the error message embedded in a response body, if any.

    Understands the OpenAI shape ``{"error": {"message": "..."}}`` and the
    Ollama shape ``{"error": "..."}``.
    """
    if not isinstance(data, dict) or "error" not in data:
        return None
    err = data["error"]
    if isinstance(err, dict):
        return str(err.get("message") or err.get("msg") or err)
    return str(err)


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
def open_request(
    method: str,
    url: str,
    payload: Optional[Any] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = DEFAULT_TIMEOUT,
    hint: str = "",
) -> http.client.HTTPResponse:
    """Send a request and return the (still open) response object.

    All the failure modes of urllib are mapped onto :class:`ConnectionFailed`,
    :class:`RunnerTimeout` or :class:`HTTPFailed`.
    """
    data = None
    request_headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    if headers:
        request_headers.update(headers)
    try:
        request = urllib.request.Request(url, data=data, headers=request_headers, method=method)
        return _OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - body already gone
            body = ""
        raise HTTPFailed(exc.code, url, body) from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise RunnerTimeout(url, timeout, hint) from None
        raise ConnectionFailed(url, exc.reason, hint) from None
    except (socket.timeout, TimeoutError):
        raise RunnerTimeout(url, timeout, hint) from None
    except (http.client.HTTPException, OSError) as exc:
        raise ConnectionFailed(url, exc, hint) from None
    except ValueError as exc:  # e.g. "unknown url type"
        raise ConnectionFailed(url, exc, hint) from None


def _read_json(resp: http.client.HTTPResponse, url: str, timeout: Optional[float], hint: str) -> Any:
    try:
        with resp:
            raw = resp.read()
    except (socket.timeout, TimeoutError):
        raise RunnerTimeout(url, timeout, hint) from None
    except (http.client.HTTPException, OSError) as exc:
        raise ConnectionFailed(url, exc, hint) from None
    text = raw.decode("utf-8", errors="replace")
    if not text.strip():
        raise BadResponse(f"empty response from {url}")
    return _loads(text, f"response from {url}")


def get_json(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
    hint: str = "",
) -> Any:
    """GET ``url`` and return the decoded JSON body."""
    resp = open_request("GET", url, None, headers, timeout, hint)
    return _read_json(resp, url, timeout, hint)


def post_json(
    url: str,
    payload: Any,
    timeout: float = DEFAULT_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
    hint: str = "",
) -> Any:
    """POST ``payload`` as JSON to ``url`` and return the decoded JSON body."""
    resp = open_request("POST", url, payload, headers, timeout, hint)
    return _read_json(resp, url, timeout, hint)


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
def iter_lines(
    resp: http.client.HTTPResponse,
    url: str,
    timeout: Optional[float] = None,
    hint: str = "",
) -> Iterator[str]:
    """Yield the response body line by line (decoded, without line endings).

    Works with chunked transfer encoding, which is what every streaming LLM
    server uses.  A stall longer than the socket timeout raises
    :class:`RunnerTimeout`; a dropped connection raises :class:`ConnectionFailed`.
    """
    try:
        with resp:
            for raw in resp:
                yield raw.decode("utf-8", errors="replace").rstrip("\r\n")
    except (socket.timeout, TimeoutError):
        raise RunnerTimeout(url, timeout, hint) from None
    except (http.client.HTTPException, OSError) as exc:
        raise ConnectionFailed(url, exc, hint) from None


def parse_sse(lines: Iterable[str]) -> Iterator[Any]:
    """Turn ``text/event-stream`` lines into parsed JSON payloads.

    Implements the parts of the SSE format LLM servers actually use: ``data:``
    fields (several per event are joined with newlines), blank-line event
    separators, ``:`` comment lines (keep-alives) and the OpenAI ``[DONE]``
    sentinel, which ends the iteration.  ``event:``, ``id:`` and ``retry:``
    fields are ignored.
    """
    buffer: list = []
    for line in lines:
        if line == "":
            if buffer:
                payload = "\n".join(buffer)
                buffer = []
                if payload.strip() == "[DONE]":
                    return
                yield _loads(payload, "SSE event")
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if not sep:
            field, value = line, ""
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            buffer.append(value)
    if buffer:
        payload = "\n".join(buffer)
        if payload.strip() != "[DONE]":
            yield _loads(payload, "SSE event")


def parse_ndjson(lines: Iterable[str]) -> Iterator[Any]:
    """Turn newline-delimited JSON lines into parsed objects (blank lines skipped)."""
    for line in lines:
        if not line.strip():
            continue
        yield _loads(line, "NDJSON line")


def stream_sse(
    url: str,
    payload: Any,
    timeout: float = DEFAULT_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
    hint: str = "",
) -> Iterator[Any]:
    """POST ``payload`` and iterate the JSON payload of every SSE ``data:`` event.

    The request is sent immediately (so connection errors surface here, not
    on the first ``next()``); the body is consumed lazily.
    """
    request_headers = {"Accept": "text/event-stream"}
    if headers:
        request_headers.update(headers)
    resp = open_request("POST", url, payload, request_headers, timeout, hint)
    return parse_sse(iter_lines(resp, url, timeout, hint))


def stream_ndjson(
    url: str,
    payload: Any,
    timeout: float = DEFAULT_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
    hint: str = "",
) -> Iterator[Any]:
    """POST ``payload`` and iterate every JSON object of an NDJSON response."""
    request_headers = {"Accept": "application/x-ndjson"}
    if headers:
        request_headers.update(headers)
    resp = open_request("POST", url, payload, request_headers, timeout, hint)
    return parse_ndjson(iter_lines(resp, url, timeout, hint))
