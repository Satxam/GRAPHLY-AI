"""Pick the language model provider from settings. All providers share one call signature.

Settings (Streamlit secrets or environment variables):
  GRAPHLY_PROVIDER  groq (default) | nvidia | deepseek | openai_compatible
  GRAPHLY_MODEL     model id (each provider has a default)
  GROQ_API_KEY / NVIDIA_API_KEY / DEEPSEEK_API_KEY / GRAPHLY_API_KEY
  GRAPHLY_BASE_URL  only for openai_compatible
"""

from __future__ import annotations

import os
from collections.abc import Callable

PROVIDERS = {
    "groq": dict(key="GROQ_API_KEY", base=None, model="openai/gpt-oss-120b"),
    "nvidia": dict(
        key="NVIDIA_API_KEY",
        base="https://integrate.api.nvidia.com/v1",
        model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
    ),
    "deepseek": dict(key="DEEPSEEK_API_KEY", base="https://api.deepseek.com", model="deepseek-chat"),
    "openai_compatible": dict(key="GRAPHLY_API_KEY", base=None, model=None),
}

Chat = Callable[..., str]


def _setting(name: str, secrets=None) -> str | None:
    if secrets is not None:
        try:
            v = secrets.get(name)
            if v:
                return str(v)
        except Exception:
            pass
    return os.getenv(name) or None


def configure(secrets=None) -> tuple[Chat | None, str]:
    """Return (chat function or None if no key, human-readable label)."""
    provider = (_setting("GRAPHLY_PROVIDER", secrets) or "groq").lower()
    if provider not in PROVIDERS:
        return None, f"unknown provider '{provider}'"
    cfg = PROVIDERS[provider]
    key = _setting(cfg["key"], secrets)
    model = _setting("GRAPHLY_MODEL", secrets) or cfg["model"]
    base = _setting("GRAPHLY_BASE_URL", secrets) or cfg["base"]
    if not key:
        return None, f"no {cfg['key']} set"
    if not model:
        return None, "GRAPHLY_MODEL is required for openai_compatible"

    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=key)
    else:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=base)

    def chat(messages: list[dict], json_mode: bool = True) -> str:
        kw = dict(model=model, messages=messages, temperature=0)
        if json_mode:
            try:
                r = client.chat.completions.create(response_format={"type": "json_object"}, **kw)
                return r.choices[0].message.content
            except Exception as e:
                if "response_format" not in str(e) and "json" not in str(e).lower():
                    raise
        r = client.chat.completions.create(**kw)
        return r.choices[0].message.content

    return chat, f"{provider} · {model}"
