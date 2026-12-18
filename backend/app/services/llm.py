"""LLM client supporting OpenAI-compatible APIs and local models via Ollama.

The LLM is used only to plan and to narrate. All numbers come from deterministic code
executed in the sandbox; narratives are checked against the computed results.
"""
import json
import logging
import re
from dataclasses import dataclass

import httpx

from ..config import get_settings

log = logging.getLogger("llm")
settings = get_settings()


class LLMUnavailable(Exception):
    pass


@dataclass
class LLMConfig:
    provider: str = "auto"
    openai_key: str | None = None
    openai_model: str = settings.openai_model
    openai_base_url: str = settings.openai_base_url
    ollama_base_url: str = settings.ollama_base_url
    ollama_model: str = settings.ollama_model


def config_for_user(db, user_id: int) -> LLMConfig:
    from ..models import UserSetting
    from ..security import decrypt
    s = db.query(UserSetting).filter_by(owner_id=user_id).first()
    cfg = LLMConfig(provider=settings.llm_provider, openai_key=settings.openai_api_key)
    if s:
        cfg.provider = s.llm_provider or cfg.provider
        if s.openai_key_enc:
            cfg.openai_key = decrypt(s.openai_key_enc)
        cfg.openai_model = s.openai_model or cfg.openai_model
        cfg.openai_base_url = s.openai_base_url or cfg.openai_base_url
        cfg.ollama_base_url = s.ollama_base_url or cfg.ollama_base_url
        cfg.ollama_model = s.ollama_model or cfg.ollama_model
    return cfg


class LLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.provider = self._resolve()

    def _ollama_up(self) -> bool:
        try:
            r = httpx.get(f"{self.cfg.ollama_base_url}/api/tags", timeout=1.5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _resolve(self) -> str | None:
        p = self.cfg.provider
        if p == "none":
            return None
        if p == "openai":
            return "openai" if self.cfg.openai_key else None
        if p == "ollama":
            return "ollama" if self._ollama_up() else None
        if self.cfg.openai_key:
            return "openai"
        return "ollama" if self._ollama_up() else None

    @property
    def available(self) -> bool:
        return self.provider is not None

    @property
    def label(self) -> str:
        if self.provider == "openai":
            return f"OpenAI-compatible ({self.cfg.openai_model})"
        if self.provider == "ollama":
            return f"Ollama ({self.cfg.ollama_model})"
        return "Built-in deterministic planner (no LLM configured)"

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float = 0.0, timeout: int = 90) -> str:
        if not self.provider:
            raise LLMUnavailable("No LLM provider configured")
        try:
            if self.provider == "openai":
                body = {"model": self.cfg.openai_model, "messages": messages, "temperature": temperature}
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                r = httpx.post(f"{self.cfg.openai_base_url.rstrip('/')}/chat/completions", json=body, timeout=timeout,
                               headers={"Authorization": f"Bearer {self.cfg.openai_key}"})
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            body = {"model": self.cfg.ollama_model, "messages": messages, "stream": False,
                    "options": {"temperature": temperature}}
            if json_mode:
                body["format"] = "json"
            r = httpx.post(f"{self.cfg.ollama_base_url}/api/chat", json=body, timeout=timeout * 2)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except httpx.HTTPStatusError as e:
            raise LLMUnavailable(f"LLM request failed ({e.response.status_code}): {e.response.text[:300]}") from e
        except httpx.HTTPError as e:
            raise LLMUnavailable(f"LLM request failed: {e}") from e

    def chat_json(self, messages: list[dict], **kw) -> dict:
        text = self.chat(messages, json_mode=True, **kw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                return json.loads(m.group(0))
            raise
