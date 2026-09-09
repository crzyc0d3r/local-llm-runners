"""LM Studio (https://lmstudio.ai) - desktop app with a local OpenAI-compatible server.

Load a model in the GUI, start the server from the Developer tab (or run
``lms server start``) and it listens on ``http://localhost:1234/v1``.
"""
from __future__ import annotations

from .openai_compat import OpenAICompatibleRunner


class LMStudioRunner(OpenAICompatibleRunner):
    name = "lmstudio"
    default_base_url = "http://localhost:1234/v1"
    env_var = "LMSTUDIO_BASE_URL"
    api_key_env = "LMSTUDIO_API_KEY"
