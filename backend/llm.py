"""
LLM caller — supports Ollama (local) and Groq (production).

Provider is controlled by LLM_PROVIDER in .env:
  LLM_PROVIDER=ollama   → talks to local Ollama server (default)
  LLM_PROVIDER=groq     → calls Groq cloud API (used on Render)

Usage:
    from llm import call_llm, parse_json_response
"""
import json
import logging
import re
import time

import requests
from requests.exceptions import ConnectionError, Timeout

from config import (
    LLM_PROVIDER,
    OLLAMA_URL, OLLAMA_MODEL,
    GROQ_API_KEY, GROQ_MODEL,
)

log = logging.getLogger("llm")


def call_llm(prompt: str, max_tokens: int = 500, json_mode: bool = False) -> str:
    if LLM_PROVIDER == "groq":
        return _call_groq(prompt, max_tokens, json_mode=json_mode)
    return _call_ollama(prompt, max_tokens)


def _call_ollama(prompt: str, max_tokens: int) -> str:
    log.debug("→ Ollama (%d chars)", len(prompt))
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=120,
        )
    except ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Run: ollama serve"
        )
    except Timeout:
        raise RuntimeError("Ollama timed out after 120s — try a smaller model.")

    if resp.status_code == 404:
        raise RuntimeError(
            f"Model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}"
        )
    resp.raise_for_status()
    result = resp.json()["response"].strip()
    log.debug("← Ollama (%d chars)", len(result))
    return result


def _call_groq(prompt: str, max_tokens: int, json_mode: bool = False) -> str:
    log.debug("→ Groq (%d chars)", len(prompt))
    capped_tokens = min(max(max_tokens, 256), 2500)
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": capped_tokens,
        "temperature": 0.1,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    for attempt in range(4):
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
        except ConnectionError:
            raise RuntimeError("Cannot reach Groq API — check internet connection.")
        except Timeout:
            raise RuntimeError("Groq request timed out after 60s.")

        if resp.status_code == 429 and attempt < 3:
            match = re.search(r"try again in ([\d.]+)s", resp.text)
            wait_s = float(match.group(1)) + 1.0 if match else 12.0
            log.warning("Groq rate limit (429) — waiting %.1fs before retry %d/3", wait_s, attempt + 1)
            time.sleep(wait_s)
            continue

        if resp.status_code == 401:
            raise RuntimeError("Invalid GROQ_API_KEY — get one at https://console.groq.com")
        if not resp.ok:
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text}")

        result = resp.json()["choices"][0]["message"]["content"].strip()
        log.debug("← Groq (%d chars)", len(result))
        return result

    raise RuntimeError("Groq rate limit persisted after retries.")


def parse_json_response(text: str):
    """Strip markdown code fences then parse JSON."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```\s*$",        "", text, flags=re.MULTILINE)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        log.warning("JSON parse failed: %s — raw: %.200s", e, text)
        raise
