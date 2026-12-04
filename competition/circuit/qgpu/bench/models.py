"""Model adapters. A model is anything with `complete(messages) -> Reply`."""

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class ModelError(Exception):
    pass


@dataclass
class Reply:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    seconds: float = 0.0


class OpenAIChat:
    """Any server that speaks OpenAI's /chat/completions. Unset options are not sent,
    because some models reject a temperature or a token cap.

    The reply is streamed. `on_progress(seconds, reasoning_chars, answer_chars)` is called
    every `progress_every` seconds while it arrives, keep-alives included."""

    def __init__(self, model: str, base_url: str, api_key: str,
                 temperature: float | None = None, max_tokens: int | None = None,
                 timeout: float = 1800.0, on_progress=None,
                 progress_every: float = 15.0) -> None:
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.on_progress, self.progress_every = on_progress, progress_every
        self.name = model

    def complete(self, messages: list[dict]) -> Reply:
        body = {"model": self.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_completion_tokens"] = self.max_tokens
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                     "Authorization": f"Bearer {self.api_key}"})
        text: list[str] = []
        refusal: list[str] = []
        finish = None
        reasoning = answer = 0
        usage: dict = {}
        t0 = last = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    now = time.time()
                    if now - t0 > self.timeout:
                        raise ModelError(f"no full reply after {self.timeout:.0f} seconds")
                    if self.on_progress and now - last >= self.progress_every:
                        last = now
                        self.on_progress(now - t0, reasoning, answer)
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise ModelError(f"stream error: {str(chunk['error'])[:500]}")
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        if delta.get("refusal"):
                            refusal.append(delta["refusal"])
                        reasoning += len(delta.get("reasoning")
                                         or delta.get("reasoning_content") or "")
                        if delta.get("content"):
                            text.append(delta["content"])
                            answer += len(delta["content"])
        except urllib.error.HTTPError as e:
            raise ModelError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ModelError(str(e)) from e
        if refusal or (finish == "content_filter" and not text):
            raise ModelError(f"refused ({finish}): {''.join(refusal)[:500]}")
        return Reply("".join(text), usage.get("prompt_tokens"), usage.get("completion_tokens"),
                     time.time() - t0)
