"""vLLM (https://github.com/vllm-project/vllm) - high-throughput serving engine.

``vllm serve <model>`` (or ``python -m vllm.entrypoints.openai.api_server
--model <model>``) exposes an OpenAI-compatible API on
``http://localhost:8000/v1``.  If you started it with ``--api-key``, pass the
same value as ``api_key=`` or set ``VLLM_API_KEY``.
"""
from __future__ import annotations

from .openai_compat import OpenAICompatibleRunner


class VLLMRunner(OpenAICompatibleRunner):
    name = "vllm"
    default_base_url = "http://localhost:8000/v1"
    env_var = "VLLM_BASE_URL"
    api_key_env = "VLLM_API_KEY"
