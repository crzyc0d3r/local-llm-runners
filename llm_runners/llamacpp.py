"""llama.cpp (https://github.com/ggml-org/llama.cpp) - two ways in.

* :class:`LlamaCppServerRunner` talks to ``llama-server -m model.gguf --port 8080``
  over its OpenAI-compatible API at ``http://localhost:8080/v1``.
* :class:`LlamaCppInProcessRunner` loads a GGUF model inside the current
  process through the optional ``llama-cpp-python`` bindings
  (https://github.com/abetlen/llama-cpp-python).  The import is lazy, so the
  package works without the bindings installed.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List, Optional

from .base import GenerationResult, Message, Runner, StreamChunk
from .http import RunnerError
from .openai_compat import OpenAICompatibleRunner

INSTALL_HINT = "pip install llama-cpp-python  (https://github.com/abetlen/llama-cpp-python)"


class LlamaCppServerRunner(OpenAICompatibleRunner):
    name = "llamacpp"
    default_base_url = "http://localhost:8080/v1"
    env_var = "LLAMACPP_BASE_URL"
    api_key_env = "LLAMACPP_API_KEY"


class LlamaCppInProcessRunner(Runner):
    """Run a GGUF model in-process with ``llama_cpp.Llama``.

    Either ``model_path`` (a local ``.gguf`` file) or ``repo_id`` + ``filename``
    (downloaded from the Hugging Face Hub via ``Llama.from_pretrained``) must be
    given.  Remaining keyword arguments (``n_ctx``, ``n_gpu_layers``,
    ``n_threads``, ``verbose``, ...) are forwarded to ``Llama``.  The model is
    loaded on first use and kept for the lifetime of the runner.
    """

    name = "llamacpp-inprocess"
    default_base_url = "inprocess://llama_cpp"

    def __init__(
        self,
        model_path: Optional[str] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        verbose: bool = False,
        default_model: Optional[str] = None,
        **llama_kwargs: Any,
    ) -> None:
        if not model_path and not repo_id:
            raise ValueError("LlamaCppInProcessRunner needs model_path=... or repo_id=... (+ filename=...)")
        super().__init__(base_url=self.default_base_url, default_model=default_model)
        self.model_path = model_path
        self.repo_id = repo_id
        self.filename = filename
        self.llama_kwargs: Dict[str, Any] = {"n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers, "verbose": verbose}
        self.llama_kwargs.update(llama_kwargs)
        self._llama: Any = None

    @property
    def hint(self) -> str:
        return INSTALL_HINT

    @property
    def model_id(self) -> str:
        if self.model_path:
            return self.model_path
        return f"{self.repo_id}/{self.filename or '*'}"

    @staticmethod
    def _import_llama_cpp() -> Any:
        try:
            import llama_cpp  # lazy: optional dependency
        except ImportError as exc:
            raise RunnerError(f"llama-cpp-python is not installed: {INSTALL_HINT}") from exc
        return llama_cpp

    def load(self) -> Any:
        """Import ``llama_cpp`` and load the model (once)."""
        if self._llama is None:
            llama_cpp = self._import_llama_cpp()
            if self.model_path:
                self._llama = llama_cpp.Llama(model_path=self.model_path, **self.llama_kwargs)
            else:
                self._llama = llama_cpp.Llama.from_pretrained(
                    repo_id=self.repo_id, filename=self.filename, **self.llama_kwargs
                )
        return self._llama

    # -- Runner API ----------------------------------------------------------
    def is_available(self, timeout: float = 0.5) -> bool:
        try:
            self._import_llama_cpp()
        except RunnerError:
            return False
        if self.model_path:
            return os.path.exists(self.model_path)
        return bool(self.repo_id)

    def list_models(self) -> List[str]:
        return [self.model_id]

    @staticmethod
    def _usage(data: Dict[str, Any]) -> Dict[str, Optional[int]]:
        usage = data.get("usage") or {}
        return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}

    def _generate_once(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        llm = self.load()
        data = llm(prompt, max_tokens=max_tokens, temperature=temperature, stream=False, **options)
        text = (data.get("choices") or [{}])[0].get("text") or ""
        return GenerationResult(text=text, model=model, runner=self.name, raw=data, **self._usage(data))

    def _generate_stream(self, prompt: str, model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        llm = self.load()
        chunks = llm(prompt, max_tokens=max_tokens, temperature=temperature, stream=True, **options)
        return self._chunks(chunks, chat=False)

    def _chat_once(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> GenerationResult:
        llm = self.load()
        data = llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=temperature, stream=False, **options
        )
        message = (data.get("choices") or [{}])[0].get("message") or {}
        return GenerationResult(text=message.get("content") or "", model=model, runner=self.name, raw=data, **self._usage(data))

    def _chat_stream(self, messages: List[Message], model: str, max_tokens: int, temperature: float, **options: Any) -> Iterator[StreamChunk]:
        llm = self.load()
        chunks = llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True, **options
        )
        return self._chunks(chunks, chat=True)

    def _chunks(self, chunks: Iterator[Dict[str, Any]], chat: bool) -> Iterator[StreamChunk]:
        for data in chunks:
            choices = data.get("choices") or []
            text = ""
            done = False
            if choices:
                choice = choices[0]
                if chat:
                    text = (choice.get("delta") or {}).get("content") or ""
                else:
                    text = choice.get("text") or ""
                done = choice.get("finish_reason") is not None
            yield StreamChunk(text=text, done=done, raw=data, **self._usage(data))
