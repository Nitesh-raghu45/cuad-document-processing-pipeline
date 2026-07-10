"""
Shared Utilities.

Common helper functions for the pipeline: LLM client initialization (Groq),
retry logic, token estimation, and rate limiting.
"""

import time
import json
import re

from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

import config


# ─── LLM Client (Groq) ───────────────────────────────────────────────────────

_client_instance = None


def get_llm_client() -> OpenAI:
    """
    Initialize and return the Groq client (singleton).

    Uses the OpenAI-compatible SDK pointed at Groq's endpoint.

    Returns:
        OpenAI: Configured client for Groq API.

    Raises:
        ValueError: If GROQ_API_KEY is not set.
    """
    global _client_instance

    if _client_instance is not None:
        return _client_instance

    api_key = config.GROQ_API_KEY
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. "
            "Please set it in your .env file or as an environment variable.\n"
            "Get a free key at: https://console.groq.com/keys"
        )

    _client_instance = OpenAI(
        api_key=api_key,
        base_url=config.GROQ_BASE_URL,
    )

    return _client_instance


# ─── API Call with Retry ──────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(config.API_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=2, min=config.API_RETRY_WAIT_SECONDS, max=60),
    retry=retry_if_exception_type((Exception,)),
    before_sleep=lambda retry_state: print(
        f"    ↻ Retrying API call (attempt {retry_state.attempt_number + 1})..."
    ),
)
def call_llm(prompt: str, system_prompt: str = None, client: OpenAI = None) -> str:
    """
    Send a prompt to the Groq LLM with automatic retry logic.

    Args:
        prompt: The user prompt string to send.
        system_prompt: Optional system prompt for role-setting.
        client: Optional OpenAI client instance (uses default if not provided).

    Returns:
        The LLM's response text.
    """
    if client is None:
        client = get_llm_client()

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=messages,
        temperature=0.1,  # Low temperature for consistent extraction
        max_tokens=4096,
    )

    return response.choices[0].message.content


# ─── Rate Limiter ─────────────────────────────────────────────────────────────

class RateLimiter:
    """
    Simple rate limiter to respect API quotas.

    Ensures we don't exceed the configured calls per minute.
    """

    def __init__(self, calls_per_minute: int = None):
        self.calls_per_minute = calls_per_minute or config.API_CALLS_PER_MINUTE
        self.interval = 60.0 / self.calls_per_minute
        self.last_call_time = 0

    def wait(self):
        """Wait if necessary to respect rate limits."""
        elapsed = time.time() - self.last_call_time
        if elapsed < self.interval:
            sleep_time = self.interval - elapsed
            time.sleep(sleep_time)
        self.last_call_time = time.time()


# Global rate limiter instance
rate_limiter = RateLimiter()


# ─── JSON Parsing ─────────────────────────────────────────────────────────────

def parse_json_response(response_text: str) -> dict:
    """
    Parse JSON from LLM response, handling common formatting issues.

    LLMs often wrap JSON in markdown code blocks or include extra text.
    This function robustly extracts the JSON object.

    Args:
        response_text: Raw LLM response text.

    Returns:
        Parsed dictionary.
    """
    text = response_text.strip()

    # Try to extract JSON from markdown code block
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        text = json_match.group(1).strip()

    # Try to find JSON object directly
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        text = brace_match.group(0)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: try to fix common issues
        text = text.replace("'", '"')
        text = re.sub(r",\s*}", "}", text)  # Remove trailing commas
        text = re.sub(r",\s*]", "]", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {
                "error": "Failed to parse JSON response",
                "raw_response": response_text[:500],
            }


# ─── Text Utilities ───────────────────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """
    Rough estimation of token count for a text string.

    Uses the approximation of ~4 characters per token, which is
    a reasonable average for English text.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return len(text) // 4


def truncate_text(text: str, max_chars: int = 500) -> str:
    """
    Truncate text to a maximum length, adding ellipsis if truncated.

    Args:
        text: Input text.
        max_chars: Maximum character length.

    Returns:
        Truncated text.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."
