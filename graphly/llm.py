"""Language model access with automatic fallback across keys, models and providers.

Settings (Streamlit secrets or environment variables):
  GRAPHLY_PROVIDER  preferred provider: groq (default) | nvidia | deepseek | openai_compatible
  GRAPHLY_MODEL     model for the preferred provider
  GROQ_API_KEY, GROQ_API_KEY_2, ...   any number of keys per provider
  NVIDIA_API_KEY, DEEPSEEK_API_KEY, GRAPHLY_API_KEY (+ _2, _3, ...)
  GRAPHLY_BASE_URL  only for openai_compatible
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

PROVIDERS = {
    "groq": dict(key="GROQ_API_KEY", base=None, models=["openai/gpt-oss-120b", "openai/gpt-oss-20b"]),
    "nvidia": dict(
        key="NVIDIA_API_KEY",
        base="https://integrate.api.nvidia.com/v1",
        models=["nvidia/llama-3.3-nemotron-super-49b-v1.5"],
    ),
    "deepseek": dict(key="DEEPSEEK_API_KEY", base="https://api.deepseek.com", models=["deepseek-chat"]),
    "openai_compatible": dict(key="GRAPHLY_API_KEY", base=None, models=[]),
}

Chat = Callable[..., str]


class AllProvidersFailed(RuntimeError):
    pass


@dataclass
class Backend:
    provider: str
    model: str
    key: str
    base: str | None
    _client: object = field(default=None, repr=False)

    def client(self):
        if self._client is None:
            if self.provider == "groq":
                from groq import Groq

                self._client = Groq(api_key=self.key, max_retries=0)
            else:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.key, base_url=self.base, max_retries=0)
        return self._client

    def complete(self, messages: list[dict], json_mode: bool) -> str:
        kw = dict(model=self.model, messages=messages, temperature=0)
        if json_mode:
            try:
                r = self.client().chat.completions.create(response_format={"type": "json_object"}, **kw)
                return r.choices[0].message.content
            except Exception as e:
                if "response_format" not in str(e) and "json" not in str(e).lower():
                    raise
        r = self.client().chat.completions.create(**kw)
        return r.choices[0].message.content


def _names(secrets) -> list[str]:
    names = set(os.environ)
    if secrets is not None:
        try:
            names |= set(secrets.keys())
        except Exception:
            pass
    return sorted(names)


def _setting(name: str, secrets=None) -> str | None:
    if secrets is not None:
        try:
            v = secrets.get(name)
            if v:
                return str(v)
        except Exception:
            pass
    return os.getenv(name) or None


def _keys(base_name: str, secrets) -> list[str]:
    pattern = re.compile(rf"^{base_name}(_\d+)?$")
    found = sorted((n for n in _names(secrets) if pattern.match(n)), key=lambda n: (n != base_name, n))
    keys = []
    for n in found:
        v = _setting(n, secrets)
        if v and v not in keys:
            keys.append(v)
    return keys


def backends(secrets=None) -> list[Backend]:
    preferred = (_setting("GRAPHLY_PROVIDER", secrets) or "groq").lower()
    order = [preferred] + [p for p in PROVIDERS if p != preferred]
    out: list[Backend] = []
    for name in order:
        cfg = PROVIDERS.get(name)
        if cfg is None:
            continue
        keys = _keys(cfg["key"], secrets)
        models = list(cfg["models"])
        override = _setting("GRAPHLY_MODEL", secrets)
        if name == preferred and override:
            models = [override] + [m for m in models if m != override]
        base = _setting("GRAPHLY_BASE_URL", secrets) if name == "openai_compatible" else cfg["base"]
        if name == "openai_compatible" and not (base and models):
            continue
        for model in models:
            for key in keys:
                out.append(Backend(name, model, key, base))
    return out


def _should_fall_back(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    if status in (401, 403, 404, 408, 409, 413, 429) or (status is not None and status >= 500):
        return True
    name = type(e).__name__
    return name in ("APIConnectionError", "APITimeoutError", "RateLimitError", "AuthenticationError")


def configure(secrets=None) -> tuple[Chat | None, str]:
    """Return (chat function or None, human-readable label). chat(messages, json_mode=True) -> str."""
    chain = backends(secrets)
    if not chain:
        preferred = (_setting("GRAPHLY_PROVIDER", secrets) or "groq").lower()
        cfg = PROVIDERS.get(preferred)
        return None, f"no {cfg['key']} set" if cfg else f"unknown provider '{preferred}'"

    state = {"start": 0}

    def chat(messages: list[dict], json_mode: bool = True) -> str:
        errors = []
        n = len(chain)
        for step in range(n):
            i = (state["start"] + step) % n
            b = chain[i]
            try:
                result = b.complete(messages, json_mode)
                state["start"] = i
                return result
            except Exception as e:
                if not _should_fall_back(e):
                    raise
                errors.append(f"{b.provider}/{b.model}: {type(e).__name__}")
        raise AllProvidersFailed("All model keys failed: " + "; ".join(errors))

    first = chain[0]
    providers = sorted({b.provider for b in chain})
    keys = len({b.key for b in chain})
    extra = f" · {keys} keys" if keys > 1 else ""
    extra += f" · fallback: {', '.join(p for p in providers if p != first.provider)}" if len(providers) > 1 else ""
    return chat, f"{first.provider} · {first.model}{extra}"
