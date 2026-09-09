"""Runner for Ollama's native REST API (https://github.com/ollama/ollama).

* ``GET  /api/tags``      - installed models
* ``POST /api/generate``  - raw prompt completion
* ``POST /api/chat``      - chat completion

Streaming responses are newline-delimited JSON; the final object carries
``done: true`` plus the counters ``prompt_eval_count`` / ``eval_count`` (which
become ``prompt_tokens`` / ``completion_tokens``) and the durations in
nanoseconds (kept in ``GenerationResult.extra``, together with the
server-side ``server_tokens_per_s``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

from .base import GenerationResult, Message, Runner, StreamChunk
from .http import (
    DEFAULT_TIMEOUT,
    BadResponse,
    RunnerError,
    ServerError,
    extract_error,
    get_json,
    post_json,
    stream_ndjson,
)

#: request keys Ollama expects at the top level; everything else passed as an
#: extra keyword argument goes into ``options`` (``num_ctx``, ``top_p``, ...)
_TOP_LEVEL_KEYS = frozenset(
    {"system", "template", "format", "keep_alive", "raw", "images", "suffix", "think", "tools", "context"}
)
_DURATION_KEYS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")


class OllamaRunner(Runner):
    name = "ollama"
    default_base_url = "http://localhost:11434"
    env_var = "OLLAMA_HOST"

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__(base_url, default_model, timeout)

    # -- plumbing ------------------------------------------------------------
    def _url(self, path: str) -> str:
        return self.base_url + path

    @staticmethod
    def _raise_if_error(data: Any) -> None:
        message = extract_error(data)
        if message is not None:
            raise ServerError(message)

    def _payload(self, model: str, max_tokens: int, temperature: float, stream: bool, **options: Any) -> Dict[str, Any]:
        opts: Dict[str, Any] = {"num_predict": max_tokens, "temperature": temperature}
        payload: Dict[str, Any] = {"model": model, "stream": stream}
        user_opts = options.pop("options", None)
        if isinstance(user_opts, dict):
            opts.update(user_opts)
        for key, value in options.items():
            if key in _TOP_LEVEL_KEYS:
                payload[key] = value
            else:
                opts[key] = value
        payload["options"] = opts
        return payload

    @staticmethod
    def _counts(data: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], Dict[str, Any]]:
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        extra: Dict[str, Any] = {k: data[k] for k in _DURATION_KEYS if k in data}
        if "done_reason" in data:
            extra["done_reason"] = data["done_reason"]
        if completion_tokens and data.get("eval_duration"):
            extra["server_tokens_per_s"] = completion_tokens / data["eval_duration"] * 1e9
        return prompt_tokens, completion_tokens, extra

    def _result(self, data: Dict[str, Any], text: str, model: str) -> GenerationResult:
        prompt_tokens, completion_tokens, extra = self._counts(data)
        return GenerationResult(
            text=text,
            model=model,
            runner=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            extra=extra,
            raw=data,
        )

    def _chunks(self, objects: Iterator[Any], chat: bool) -> Iterator[StreamChunk]:
        for obj in objects:
            if not isinstance(obj, dict):
                raise BadResponse(f"unexpected stream object from {self.base_url}: {str(obj)[:200]}")
            self._raise_if_error(obj)
            if chat:
                text = (obj.get("message") or {}).get("content") or ""
            else:
                text = obj.get("response") or ""
            done = bool(obj.get("done"))
            prompt_tokens, completion_tokens, extra = self._counts(obj) if done else (None, None, {})
            yield StreamChunk(
                text=text,
                done=done,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                extra=extra,
                raw=obj,
            )

    # -- Runner API ----------------------------------------------------------
    def is_available(self, timeout: float = 0.5) -> bool:
        try:
            data = get_json(self._url("/api/tags"), timeout=timeout)
            return isinstance(data, dict) and "models" in data
        except RunnerError:
            return False

    def list_models(self) -> List[str]:
        data = get_json(self._url("/api/tags"), timeout=self.timeout, hint=self.hint)
        self._raise_if_error(data)
        items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise BadResponse(f"unexpected /api/tags payload from {self.base_url}: {str(data)[:200]}")
        return [str(item.get("name") or item.get("model")) for item in items if isinstance(item, dict)]

    def _generate_once(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        payload = self._payload(model, max_tokens, temperature, False, **options)
        payload["prompt"] = prompt
        data = post_json(self._url("/api/generate"), payload, timeout=self.timeout, hint=self.hint)
        self._raise_if_error(data)
        return self._result(data, data.get("response") or "", model)

    def _generate_stream(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        payload = self._payload(model, max_tokens, temperature, True, **options)
        payload["prompt"] = prompt
        objects = stream_ndjson(self._url("/api/generate"), payload, timeout=self.timeout, hint=self.hint)
        return self._chunks(objects, chat=False)

    def _chat_once(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        payload = self._payload(model, max_tokens, temperature, False, **options)
        payload["messages"] = messages
        data = post_json(self._url("/api/chat"), payload, timeout=self.timeout, hint=self.hint)
        self._raise_if_error(data)
        text = (data.get("message") or {}).get("content") or ""
        return self._result(data, text, model)

    def _chat_stream(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        payload = self._payload(model, max_tokens, temperature, True, **options)
        payload["messages"] = messages
        objects = stream_ndjson(self._url("/api/chat"), payload, timeout=self.timeout, hint=self.hint)
        return self._chunks(objects, chat=True)
