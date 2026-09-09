"""Runner for any server that speaks the OpenAI REST dialect.

LM Studio, vLLM and llama.cpp's ``llama-server`` all expose the same three
endpoints under a ``/v1`` prefix:

* ``GET  /v1/models``            - list loadable/loaded models
* ``POST /v1/chat/completions``  - chat, streaming via SSE (``data: {...}``)
* ``POST /v1/completions``       - raw prompt completion

The three concrete runners in :mod:`llm_runners.lmstudio`,
:mod:`llm_runners.vllm` and :mod:`llm_runners.llamacpp` only change the
defaults (port, name, environment variable).  Ollama also serves this dialect
at ``http://localhost:11434/v1`` if you ever want to talk to it this way.
"""
from __future__ import annotations

import urllib.parse
from typing import Any, Dict, Iterator, List, Optional

from .base import GenerationResult, Message, Runner, StreamChunk
from .http import (
    DEFAULT_TIMEOUT,
    BadResponse,
    HTTPFailed,
    RunnerError,
    ServerError,
    extract_error,
    get_json,
    post_json,
    stream_sse,
)


class OpenAICompatibleRunner(Runner):
    """Base class for every OpenAI-compatible local server."""

    name = "openai"
    default_base_url = "http://localhost:8000/v1"
    api_prefix = "/v1"
    #: ask for a final ``usage`` chunk while streaming (``stream_options``);
    #: vLLM, llama-server and recent LM Studio versions support it.  Set to
    #: ``False`` for a server that rejects unknown parameters.
    stream_usage = True

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        api_key: Optional[str] = None,
    ) -> None:
        super().__init__(base_url, default_model, timeout)
        self.base_url = self._ensure_prefix(self.base_url)
        self.api_key = api_key

    @classmethod
    def _ensure_prefix(cls, url: str) -> str:
        """``http://host:port`` -> ``http://host:port/v1`` (only when no path is given)."""
        if cls.api_prefix and urllib.parse.urlsplit(url).path in ("", "/"):
            return url.rstrip("/") + cls.api_prefix
        return url

    # -- plumbing ------------------------------------------------------------
    def _url(self, path: str) -> str:
        return self.base_url + path

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    @staticmethod
    def _raise_if_error(data: Any) -> None:
        message = extract_error(data)
        if message is not None:
            raise ServerError(message)

    def _payload(self, model: str, max_tokens: int, temperature: float, stream: bool, **options: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stream and self.stream_usage:
            payload["stream_options"] = {"include_usage": True}
        payload.update(options)
        return payload

    @staticmethod
    def _usage(data: Dict[str, Any]) -> Dict[str, Optional[int]]:
        usage = data.get("usage") or {}
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }

    # -- Runner API ----------------------------------------------------------
    def is_available(self, timeout: float = 0.5) -> bool:
        try:
            get_json(self._url("/models"), timeout=timeout, headers=self._headers())
            return True
        except HTTPFailed as exc:
            # 401/403: the server is up but wants an API key
            return exc.status in (401, 403)
        except RunnerError:
            return False

    def list_models(self) -> List[str]:
        data = get_json(self._url("/models"), timeout=self.timeout, headers=self._headers(), hint=self.hint)
        self._raise_if_error(data)
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise BadResponse(f"unexpected /models payload from {self.base_url}: {str(data)[:200]}")
        return [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]

    def _chat_once(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        payload = self._payload(model, max_tokens, temperature, False, **options)
        payload["messages"] = messages
        data = post_json(self._url("/chat/completions"), payload, timeout=self.timeout, headers=self._headers(), hint=self.hint)
        self._raise_if_error(data)
        choices = data.get("choices") or []
        if not choices:
            raise BadResponse(f"no choices in chat response from {self.base_url}")
        message = choices[0].get("message") or {}
        return GenerationResult(text=message.get("content") or "", model=model, runner=self.name, raw=data, **self._usage(data))

    def _chat_stream(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        payload = self._payload(model, max_tokens, temperature, True, **options)
        payload["messages"] = messages
        events = stream_sse(self._url("/chat/completions"), payload, timeout=self.timeout, headers=self._headers(), hint=self.hint)
        return self._chunks(events, chat=True)

    def _generate_once(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        payload = self._payload(model, max_tokens, temperature, False, **options)
        payload["prompt"] = prompt
        data = post_json(self._url("/completions"), payload, timeout=self.timeout, headers=self._headers(), hint=self.hint)
        self._raise_if_error(data)
        choices = data.get("choices") or []
        if not choices:
            raise BadResponse(f"no choices in completion response from {self.base_url}")
        return GenerationResult(text=choices[0].get("text") or "", model=model, runner=self.name, raw=data, **self._usage(data))

    def _generate_stream(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        payload = self._payload(model, max_tokens, temperature, True, **options)
        payload["prompt"] = prompt
        events = stream_sse(self._url("/completions"), payload, timeout=self.timeout, headers=self._headers(), hint=self.hint)
        return self._chunks(events, chat=False)

    def _chunks(self, events: Iterator[Any], chat: bool) -> Iterator[StreamChunk]:
        for event in events:
            if not isinstance(event, dict):
                raise BadResponse(f"unexpected stream event from {self.base_url}: {str(event)[:200]}")
            self._raise_if_error(event)
            text = ""
            done = False
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                if chat:
                    text = (choice.get("delta") or {}).get("content") or ""
                else:
                    text = choice.get("text") or ""
                done = choice.get("finish_reason") is not None
            usage = self._usage(event)
            yield StreamChunk(text=text, done=done, raw=event, **usage)
