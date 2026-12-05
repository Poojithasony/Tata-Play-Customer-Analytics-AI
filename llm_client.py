
"""Reliable client for the offline mock LLM and optional live API."""

import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages, retry rate limits, and return generated text."""

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not set."
            )
        url = LIVE_URL
    else:
        api_key = "offline-mock-key"
        url = mock_llm.URL

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):
        if live_mode:
            response = requests.post(
                url, headers=headers, json=payload, timeout=60
            )
        else:
            response = mock_llm.post(
                url, headers=headers, json=payload
            )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was truncated because it reached "
                    "the maximum token limit.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM request failed: rate limit persisted after 3 retries."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"LLM request failed with HTTP {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
