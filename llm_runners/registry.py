"""Registry of the four HTTP runners, auto-detection and environment overrides.

Environment variables (all optional):

=================  ==========================  ==============================
runner             base URL                    API key (OpenAI-style servers)
=================  ==========================  ==============================
``ollama``         ``OLLAMA_HOST``             --
``lmstudio``       ``LMSTUDIO_BASE_URL``       ``LMSTUDIO_API_KEY``
``vllm``           ``VLLM_BASE_URL``           ``VLLM_API_KEY``
``llamacpp``       ``LLAMACPP_BASE_URL``       ``LLAMACPP_API_KEY``
=================  ==========================  ==============================

``OLLAMA_HOST`` follows Ollama's own convention and may omit the scheme
(``127.0.0.1:11434``); ``0.0.0.0`` (a *bind* address people export for the
server) is mapped to ``127.0.0.1`` for the client.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type

from .base import Runner
from .llamacpp import LlamaCppServerRunner
from .lmstudio import LMStudioRunner
from .ollama import OllamaRunner
from .vllm import VLLMRunner

#: name -> runner class, in the order ``detect()`` reports them
RUNNERS: Dict[str, Type[Runner]] = {
    "ollama": OllamaRunner,
    "lmstudio": LMStudioRunner,
    "vllm": VLLMRunner,
    "llamacpp": LlamaCppServerRunner,
}


def register(name: str, runner_cls: Type[Runner]) -> None:
    """Add (or replace) a runner class so ``detect``/``get_runner`` know it."""
    RUNNERS[name] = runner_cls


def names() -> List[str]:
    return list(RUNNERS)


def _cls(name: str) -> Type[Runner]:
    try:
        return RUNNERS[name]
    except KeyError:
        raise ValueError(f"unknown runner {name!r}; known runners: {', '.join(RUNNERS)}") from None


def normalize_base_url(value: str) -> str:
    """Add a scheme when missing, strip trailing slashes, map 0.0.0.0 to loopback."""
    value = value.strip()
    if "://" not in value:
        value = "http://" + value
    value = value.replace("://0.0.0.0", "://127.0.0.1", 1)
    return value.rstrip("/")


def base_url_for(name: str, base_url: Optional[str] = None, env: Optional[Mapping[str, str]] = None) -> str:
    """Resolve the base URL: explicit argument > environment variable > default."""
    cls = _cls(name)
    if base_url:
        return normalize_base_url(base_url)
    environ = os.environ if env is None else env
    if cls.env_var:
        value = environ.get(cls.env_var, "").strip()
        if value:
            return normalize_base_url(value)
    return cls.default_base_url


def get_runner(
    name: str,
    base_url: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> Runner:
    """Instantiate a runner by name, honouring the environment overrides."""
    cls = _cls(name)
    environ = os.environ if env is None else env
    url = base_url_for(name, base_url, environ)
    if cls.api_key_env and "api_key" not in kwargs:
        api_key = environ.get(cls.api_key_env, "").strip()
        if api_key:
            kwargs["api_key"] = api_key
    return cls(base_url=url, **kwargs)


def all_runners(
    names_filter: Optional[Sequence[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> List[Runner]:
    """One instance of every registered runner (or of the given names)."""
    selected = list(names_filter) if names_filter else list(RUNNERS)
    return [get_runner(name, env=env, **kwargs) for name in selected]


def probe(runners: Iterable[Runner], timeout: float = 0.5, parallel: bool = True) -> List[Tuple[Runner, bool]]:
    """Check ``is_available`` for each runner, in parallel by default."""
    runners = list(runners)
    if not runners:
        return []
    if not parallel or len(runners) == 1:
        return [(runner, runner.is_available(timeout=timeout)) for runner in runners]
    with ThreadPoolExecutor(max_workers=len(runners)) as pool:
        flags = list(pool.map(lambda r: r.is_available(timeout=timeout), runners))
    return list(zip(runners, flags))


def probe_all(
    timeout: float = 0.5,
    names_filter: Optional[Sequence[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    parallel: bool = True,
    request_timeout: Optional[float] = None,
    **kwargs: Any,
) -> List[Tuple[Runner, bool]]:
    """``(runner, available)`` for every registered runner (or ``names_filter``).

    ``timeout`` is the probe timeout; ``request_timeout`` (optional) becomes
    the timeout used by the returned runners for real requests.
    """
    if request_timeout is not None:
        kwargs["timeout"] = request_timeout
    return probe(all_runners(names_filter, env, **kwargs), timeout=timeout, parallel=parallel)


def detect(
    timeout: float = 0.5,
    names_filter: Optional[Sequence[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    parallel: bool = True,
    request_timeout: Optional[float] = None,
    **kwargs: Any,
) -> List[Runner]:
    """Return the runners whose server answers within ``timeout`` seconds.

    Probing is done concurrently, so the worst case is roughly one timeout,
    not one per runtime.  Extra keyword arguments (``default_model=``,
    ``api_key=``) are forwarded to the runner constructors.
    """
    pairs = probe_all(timeout, names_filter, env, parallel, request_timeout, **kwargs)
    return [runner for runner, available in pairs if available]
