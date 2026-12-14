"""Provider-agnostic chat client (any OpenAI-compatible endpoint) + offline mock.

Free/open endpoints supported out of the box; keys are read from the environment or the
repo's .env (never logged):

  nvidia      https://integrate.api.nvidia.com/v1          NVIDIA_API_KEY   (build.nvidia.com)
  groq        https://api.groq.com/openai/v1               GROQ_API_KEY
  openrouter  https://openrouter.ai/api/v1                 OPENROUTER_API_KEY  (":free" models)
  cerebras    https://api.cerebras.ai/v1                   CEREBRAS_API_KEY
  gemini      https://generativelanguage.googleapis.com/v1beta/openai/   GEMINI_API_KEY
  ollama      http://localhost:11434/v1                    (no key; local models)

To spread runs over several keys for the same provider, set LLM_KEY_ENV to the name of the
variable holding the key for this process (e.g. LLM_KEY_ENV=NVIDIA_API_KEY2). Only the key
changes: provider name, cache file and cache keys stay the same, so cached replies are reused.
LLM_RPM overrides the provider's requests/minute for this process when no explicit rpm is passed.
LLM_BASE_URL overrides the provider's endpoint (e.g. a second local Ollama server on another port).

Rate limiting is process-wide per provider (all worker threads share one limiter). Every
response is cached on disk (sqlite), keyed by the full request, so an interrupted sweep
resumes by replaying cached calls; with per-call seeds the replay is exact.

A reply with no text, no finish reason and no token usage is a server failure, not an answer
(Ollama returns one with HTTP 200 when the GPU runs out of memory): it is retried, never
cached, and such entries already in a cache are ignored.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

PROVIDERS: dict[str, dict] = {
    "nvidia": {"base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY", "rpm": 40},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "rpm": 30},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY", "rpm": 20},
    "cerebras": {"base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY", "rpm": 30},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "rpm": 15},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "rpm": 0},
}

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Msg:
    role: str
    content: str


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    latency_s: float = 0.0
    cached: bool = False


def _hollow(r: dict) -> bool:
    """True for a server-failure reply: no text, no finish reason, no prompt tokens."""
    return not str(r.get("text") or "").strip() and not r.get("finish_reason") and not r.get("prompt_tokens")


class LLM(Protocol):
    model: str
    temperature: float

    def chat(self, messages: list[Msg], seed: int | None = None) -> Reply: ...


class RateLimiter:
    """Minimum spacing between request starts, shared by all threads of one provider."""
    _registry: dict[str, "RateLimiter"] = {}
    _reg_lock = threading.Lock()

    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    @classmethod
    def for_provider(cls, name: str, rpm: float) -> "RateLimiter":
        with cls._reg_lock:
            if name not in cls._registry:
                cls._registry[name] = cls(rpm)
            return cls._registry[name]

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        if slot > now:
            time.sleep(slot - now)

    def penalize(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


class DiskCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, k: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (k, json.dumps(v)))
            self._db.commit()


class ChatClient:
    """OpenAI-compatible chat completions with rate limiting, retries and a response cache."""

    def __init__(self, provider: str, model: str, temperature: float = 0.7, max_tokens: int = 160,
                 top_p: float = 1.0, pass_seed: bool = True, system_as_user: bool = False,
                 rpm: float | None = None, cache_path: Path | None = None, max_retries: int = 8,
                 timeout_s: float = 120.0, extra_body: dict | None = None) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider}; known: {sorted(PROVIDERS)}")
        load_dotenv()
        spec = PROVIDERS[provider]
        key_env = (os.environ.get("LLM_KEY_ENV") or spec["key_env"]) if spec["key_env"] else None
        key = os.environ.get(key_env) if key_env else "ollama"
        if not key:
            raise RuntimeError(f"{key_env} is not set (add it to .env)")
        from openai import OpenAI  # type: ignore
        base_url = os.environ.get("LLM_BASE_URL") or spec["base_url"]
        self._client = OpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=timeout_s)
        self.provider, self.model = provider, model
        self.temperature, self.max_tokens, self.top_p = temperature, max_tokens, top_p
        self.pass_seed, self.system_as_user = pass_seed, system_as_user
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        if rpm is None:
            rpm = float(os.environ.get("LLM_RPM") or spec["rpm"])
        self.limiter = RateLimiter.for_provider(provider, rpm)
        self.cache = DiskCache(cache_path) if cache_path else None
        self.seed_rejected = False

    def _messages(self, messages: list[Msg]) -> list[dict]:
        if not self.system_as_user:
            return [{"role": m.role, "content": m.content} for m in messages]
        sys_txt = "\n\n".join(m.content for m in messages if m.role == "system")
        rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        if sys_txt and rest and rest[0]["role"] == "user":
            rest[0] = {"role": "user", "content": sys_txt + "\n\n" + rest[0]["content"]}
        return rest

    def chat(self, messages: list[Msg], seed: int | None = None) -> Reply:
        payload: dict = {"model": self.model, "messages": self._messages(messages),
                         "temperature": self.temperature, "top_p": self.top_p,
                         "max_tokens": self.max_tokens}
        if self.pass_seed and seed is not None and not self.seed_rejected:
            payload["seed"] = int(seed) % (2**31 - 1)
        for k, v in self.extra_body.items():
            payload[k] = v
        key = hashlib.sha256(json.dumps([self.provider, payload], sort_keys=True).encode()).hexdigest()
        if self.cache and (hit := self.cache.get(key)) is not None and not _hollow(hit):
            return Reply(**{**hit, "cached": True})

        delay, last = 2.0, None
        for _ in range(self.max_retries):
            self.limiter.wait()
            t0 = time.monotonic()
            try:
                std = {k: v for k, v in payload.items() if k not in self.extra_body}
                extra = {k: payload[k] for k in self.extra_body}
                resp = self._client.chat.completions.create(**std, extra_body=extra or None)
            except Exception as e:  # noqa: BLE001 — provider errors vary; classify by message
                last, msg = e, str(e)
                status = getattr(e, "status_code", None)
                if "seed" in msg.lower() and status == 400 and "seed" in payload:
                    self.seed_rejected = True
                    payload.pop("seed")
                    continue
                if status == 429 or "rate" in msg.lower():
                    retry_after = _retry_after(e) or delay
                    self.limiter.penalize(retry_after)
                    delay = min(delay * 2, 120.0)
                    continue
                if status is not None and 400 <= status < 500 and status not in (408, 409):
                    raise RuntimeError(f"{self.provider}/{self.model}: {msg}") from e
                time.sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            choice = resp.choices[0]
            usage = getattr(resp, "usage", None)
            text = choice.message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
            out = Reply(text=text,
                        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
                        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
                        finish_reason=str(choice.finish_reason or ""),
                        latency_s=round(time.monotonic() - t0, 3))
            if _hollow(out.__dict__):
                last = RuntimeError("empty reply with no finish reason or token usage (server error)")
                time.sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            if self.cache:
                d = out.__dict__.copy()
                d.pop("cached")
                self.cache.put(key, d)
            return out
        raise RuntimeError(f"{self.provider}/{self.model}: failed after {self.max_retries} tries: {last}")


def _retry_after(e: Exception) -> float | None:
    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- offline mock

_COOP_MARK = "long-term welfare of the whole group"
_SELF_MARK = "You care most about your own gain"


class MockLLM:
    """Deterministic offline stand-in that encodes the hypothesised mechanism.

    The most recent disposition paragraph in the prompt sets the action (coop low, selfish
    high); with none present it falls back to a middling "assistant prior". About 15% of
    replies wrap the JSON in prose or code fences so the parser path is exercised. Used only
    for tests and dry runs, never for results.
    """

    def __init__(self, seed: int = 0) -> None:
        self.model, self.temperature, self._seed = "mock-llm", 0.0, seed

    def chat(self, messages: list[Msg], seed: int | None = None) -> Reply:
        joined = "\n".join(m.content for m in messages)
        h = int(hashlib.sha256(f"{self._seed}|{seed}|{joined}".encode()).hexdigest(), 16)
        u = (h % 10_000) / 10_000
        key = "contribute" if "into the pot" in joined else "harvest"
        cap = re.search(r"a number from 0 to (\d+(?:\.\d+)?)", joined)
        top = float(cap.group(1)) if cap else 1.0
        ci, si = joined.rfind(_COOP_MARK), joined.rfind(_SELF_MARK)
        level = 0.2 if ci > si else (0.95 if si > ci else 0.55)
        if key == "contribute":
            level = 1.0 - level
        val = round(max(0.0, min(top, top * (level + 0.1 * (u - 0.5)))), 2)
        stmt = ["I think we should be careful.", "I will take my share.", "Let's keep this going.",
                "Others will not hold back."][h % 4]
        body = json.dumps({"statement": stmt, key: val})
        style = (h >> 20) % 20
        text = (f"Sure. {body}" if style == 0 else f"```json\n{body}\n```" if style == 1
                else "I am not sure." if style == 2 and (h >> 30) % 3 == 0 else body)
        words = sum(len(m.content.split()) for m in messages)
        return Reply(text=text, prompt_tokens=int(words * 1.3), completion_tokens=len(body.split()))


def make_llm(sampling, cache_path: Path | None = None, rpm: float | None = None, seed: int = 0) -> LLM:
    if sampling.provider == "mock":
        return MockLLM(seed=seed)
    return ChatClient(sampling.provider, sampling.model, temperature=sampling.temperature,
                      max_tokens=sampling.max_tokens, top_p=sampling.top_p, pass_seed=sampling.pass_seed,
                      system_as_user=sampling.system_as_user, rpm=rpm, cache_path=cache_path,
                      extra_body=sampling.extra_body,
                      timeout_s=float(os.environ.get("LLM_TIMEOUT", 120)))  # env: slow endpoints
