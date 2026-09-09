"""Core abstractions shared by all runners.

* :class:`Runner` - the abstract interface every backend implements
* :class:`GenerationResult` - text plus token counts and timings
* :class:`StreamChunk` - what a backend yields while streaming
* :class:`TokenStream` - the shared streaming iterator: yields text pieces to
  the caller and measures time-to-first-token and throughput along the way
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

from .http import DEFAULT_TIMEOUT, RunnerError

Message = Dict[str, Any]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class GenerationResult:
    """Outcome of one ``generate()``/``chat()`` call.

    Attributes:
        text: the generated text.
        model: the model that was used.
        runner: name of the runner (``ollama``, ``lmstudio``, ...).
        prompt_tokens / completion_tokens: server-reported counts when the
            server provides them.  While streaming, a server that does not
            report counts falls back to the number of streamed text chunks
            (``tokens_estimated`` is then ``True``).
        ttft_s: time to first token in seconds (streaming only).
        total_s: wall-clock time of the whole request.
        tokens_per_s: decode throughput, see :func:`compute_tokens_per_s`.
        chunks: number of text chunks received while streaming (0 otherwise).
        extra: runtime-specific numbers, e.g. Ollama's ``eval_duration``.
        raw: the last raw payload the server sent (for debugging).
    """

    text: str
    model: str
    runner: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    ttft_s: Optional[float] = None
    total_s: Optional[float] = None
    tokens_per_s: Optional[float] = None
    chunks: int = 0
    tokens_estimated: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)
    raw: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly view (``raw`` is left out on purpose)."""
        return {
            "text": self.text,
            "model": self.model,
            "runner": self.runner,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_s": self.ttft_s,
            "total_s": self.total_s,
            "tokens_per_s": self.tokens_per_s,
            "chunks": self.chunks,
            "tokens_estimated": self.tokens_estimated,
            "extra": dict(self.extra),
        }

    def summary(self) -> str:
        """One-line human readable summary of the numbers."""
        parts = [f"{self.runner}/{self.model}" if self.runner else self.model]
        if self.completion_tokens is not None:
            approx = "~" if self.tokens_estimated else ""
            parts.append(f"{approx}{self.completion_tokens} tokens")
        if self.ttft_s is not None:
            parts.append(f"TTFT {self.ttft_s:.3f}s")
        if self.tokens_per_s is not None:
            parts.append(f"{self.tokens_per_s:.1f} tok/s")
        if self.total_s is not None:
            parts.append(f"{self.total_s:.2f}s total")
        return " | ".join(parts)


@dataclass
class StreamChunk:
    """One unit yielded by a backend's streaming implementation.

    ``text`` may be empty (role-only deltas, usage-only trailers, done
    markers); such chunks still carry token counts or ``extra`` data.
    """

    text: str = ""
    done: bool = False
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    raw: Any = field(default=None, repr=False, compare=False)


def compute_tokens_per_s(
    completion_tokens: Optional[int],
    ttft_s: Optional[float],
    total_s: Optional[float],
) -> Optional[float]:
    """Decode throughput in tokens per second.

    When the time to first token is known and more than one token was
    produced, the rate is ``(tokens - 1) / (total - ttft)``: the first token
    marks the start of decoding and prompt processing is excluded.  Otherwise
    the plain ``tokens / total`` is returned.
    """
    if not completion_tokens or not total_s or total_s <= 0:
        return None
    if ttft_s is not None and completion_tokens > 1:
        decode_s = total_s - ttft_s
        if decode_s > 0:
            return (completion_tokens - 1) / decode_s
    return completion_tokens / total_s


def normalize_messages(messages: Union[str, Sequence[Message]]) -> List[Message]:
    """Accept a plain string or a list of ``{"role": ..., "content": ...}`` dicts."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    result: List[Message] = []
    for item in messages:
        if not isinstance(item, dict) or "role" not in item or "content" not in item:
            raise ValueError(
                "each message must be a dict with 'role' and 'content' keys, got %r" % (item,)
            )
        result.append(dict(item))
    if not result:
        raise ValueError("messages must not be empty")
    return result


# --------------------------------------------------------------------------- #
# Shared streaming iterator
# --------------------------------------------------------------------------- #
class TokenStream:
    """Iterator over text pieces that also collects timing and token counts.

    Usage::

        stream = runner.chat("hello", stream=True)
        for piece in stream:
            print(piece, end="", flush=True)
        print(stream.result.summary())      # ttft, tokens/s, ...

    The clock starts when the object is created (which is also when the
    request is sent), the first text chunk stamps the time to first token and
    exhaustion stamps the total time.  ``result`` drains the stream if it has
    not been consumed yet.
    """

    def __init__(
        self,
        factory: Callable[[], Iterator[StreamChunk]],
        runner: str,
        model: str,
    ) -> None:
        self.runner = runner
        self.model = model
        self._start = time.perf_counter()
        self._chunks = factory()
        self._first_at: Optional[float] = None
        self._parts: List[str] = []
        self._n_chunks = 0
        self._prompt_tokens: Optional[int] = None
        self._completion_tokens: Optional[int] = None
        self._extra: Dict[str, Any] = {}
        self._last_raw: Any = None
        self._result: Optional[GenerationResult] = None

    def __iter__(self) -> "TokenStream":
        return self

    def __next__(self) -> str:
        if self._result is not None:
            raise StopIteration
        while True:
            try:
                chunk = next(self._chunks)
            except StopIteration:
                self._finish()
                raise
            self._absorb(chunk)
            if chunk.text:
                return chunk.text
            # empty chunk (role delta, usage trailer, done marker): keep reading

    def _absorb(self, chunk: StreamChunk) -> None:
        if chunk.text:
            if self._first_at is None:
                self._first_at = time.perf_counter()
            self._parts.append(chunk.text)
            self._n_chunks += 1
        if chunk.prompt_tokens is not None:
            self._prompt_tokens = chunk.prompt_tokens
        if chunk.completion_tokens is not None:
            self._completion_tokens = chunk.completion_tokens
        if chunk.extra:
            self._extra.update(chunk.extra)
        if chunk.raw is not None:
            self._last_raw = chunk.raw

    def _finish(self) -> None:
        end = time.perf_counter()
        total_s = end - self._start
        ttft_s = (self._first_at - self._start) if self._first_at is not None else None
        estimated = self._completion_tokens is None
        completion = self._n_chunks if estimated else self._completion_tokens
        self._result = GenerationResult(
            text="".join(self._parts),
            model=self.model,
            runner=self.runner,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=completion,
            ttft_s=ttft_s,
            total_s=total_s,
            tokens_per_s=compute_tokens_per_s(completion, ttft_s, total_s),
            chunks=self._n_chunks,
            tokens_estimated=estimated,
            extra=dict(self._extra),
            raw=self._last_raw,
        )

    @property
    def result(self) -> GenerationResult:
        """The :class:`GenerationResult`; drains the stream if needed."""
        if self._result is None:
            for _ in self:
                pass
        assert self._result is not None
        return self._result

    @property
    def text(self) -> str:
        return self.result.text

    def close(self) -> None:
        """Abandon the stream early (closes the underlying connection)."""
        close = getattr(self._chunks, "close", None)
        if close is not None:
            close()
        if self._result is None:
            self._finish()


# --------------------------------------------------------------------------- #
# Runner interface
# --------------------------------------------------------------------------- #
class Runner(ABC):
    """One interface over every local LLM runtime.

    Subclasses set ``name``/``default_base_url`` and implement the six
    ``_..._once``/``_..._stream`` primitives; ``generate()`` and ``chat()``
    add model resolution, timing and the shared :class:`TokenStream`.
    """

    name: str = "runner"
    default_base_url: str = ""
    env_var: str = ""  # environment variable the registry honours for base_url
    api_key_env: str = ""  # environment variable the registry honours for an API key

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self._resolved_model: Optional[str] = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self.base_url!r})"

    @property
    def hint(self) -> str:
        """Short advice appended to connection errors."""
        return f"is {self.name} running at {self.base_url}? see: python -m llm_runners setup {self.name}"

    # -- primitives every backend implements ---------------------------------
    @abstractmethod
    def is_available(self, timeout: float = 0.5) -> bool:
        """True when the runtime answers quickly; never raises."""

    @abstractmethod
    def list_models(self) -> List[str]:
        """Names/ids of the models the runtime can serve right now."""

    @abstractmethod
    def _generate_once(
        self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any
    ) -> GenerationResult:
        """Non-streaming completion of a raw prompt."""

    @abstractmethod
    def _generate_stream(
        self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any
    ) -> Iterator[StreamChunk]:
        """Streaming completion of a raw prompt (request sent eagerly)."""

    @abstractmethod
    def _chat_once(
        self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any
    ) -> GenerationResult:
        """Non-streaming chat completion."""

    @abstractmethod
    def _chat_stream(
        self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any
    ) -> Iterator[StreamChunk]:
        """Streaming chat completion (request sent eagerly)."""

    # -- public API ----------------------------------------------------------
    def resolve_model(self, model: Optional[str] = None) -> str:
        """Pick a model: the argument, then ``default_model``, then the first listed."""
        if model:
            return model
        if self.default_model:
            return self.default_model
        if self._resolved_model is None:
            models = self.list_models()
            if not models:
                raise RunnerError(
                    f"{self.name} at {self.base_url} reports no models; load or pull one first ({self.hint})"
                )
            self._resolved_model = models[0]
        return self._resolved_model

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stream: bool = False,
        **options: Any,
    ) -> Union[GenerationResult, TokenStream]:
        """Complete a raw prompt.

        Returns a :class:`GenerationResult`, or a :class:`TokenStream` when
        ``stream=True``.  Extra keyword arguments are passed to the server
        (``top_p``, ``stop``, ``seed``, ...).
        """
        model = self.resolve_model(model)
        if stream:
            return TokenStream(
                lambda: self._generate_stream(prompt, model, max_tokens, temperature, **options),
                runner=self.name,
                model=model,
            )
        return self._timed(
            lambda: self._generate_once(prompt, model, max_tokens, temperature, **options), model
        )

    def chat(
        self,
        messages: Union[str, Sequence[Message]],
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stream: bool = False,
        **options: Any,
    ) -> Union[GenerationResult, TokenStream]:
        """Chat completion; ``messages`` may be a plain string (one user turn)."""
        normalized = normalize_messages(messages)
        model = self.resolve_model(model)
        if stream:
            return TokenStream(
                lambda: self._chat_stream(normalized, model, max_tokens, temperature, **options),
                runner=self.name,
                model=model,
            )
        return self._timed(
            lambda: self._chat_once(normalized, model, max_tokens, temperature, **options), model
        )

    def _timed(self, call: Callable[[], GenerationResult], model: str) -> GenerationResult:
        start = time.perf_counter()
        result = call()
        result.total_s = time.perf_counter() - start
        result.runner = self.name
        result.model = result.model or model
        result.tokens_per_s = compute_tokens_per_s(result.completion_tokens, None, result.total_s)
        return result
