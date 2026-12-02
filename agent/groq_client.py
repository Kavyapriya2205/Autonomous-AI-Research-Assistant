import logging
import os
import time
from typing import Any

from groq import APIConnectionError, APIStatusError, Groq


LOGGER = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
RETRY_DELAYS_SECONDS = (1, 2)
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
DEFAULT_MAX_INPUT_TOKENS = 12000
PROMPT_TOKEN_ESTIMATE_BYTES_PER_TOKEN = 2
PROMPT_TOKEN_ESTIMATE_OVERHEAD = 16


def estimate_prompt_tokens(prompt: str) -> int:
    """Estimate input tokens conservatively from UTF-8 bytes."""
    prompt_bytes = len(prompt.encode("utf-8"))
    estimated_text_tokens = (
        prompt_bytes + PROMPT_TOKEN_ESTIMATE_BYTES_PER_TOKEN - 1
    ) // PROMPT_TOKEN_ESTIMATE_BYTES_PER_TOKEN
    return estimated_text_tokens + PROMPT_TOKEN_ESTIMATE_OVERHEAD


class GroqConfigurationError(RuntimeError):
    pass


class GroqRequestError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GroqResponseError(GroqRequestError):
    pass


class GroqLLM:
    """Small wrapper for Groq chat completions and transient-error retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        max_input_tokens: int | None = None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL")
        if not self.api_key:
            raise GroqConfigurationError(
                "Missing GROQ_API_KEY. Add your Groq key to the .env file."
            )
        if not self.model:
            raise GroqConfigurationError(
                "Missing GROQ_MODEL. Set the model in your .env file."
            )
        if max_input_tokens is None:
            configured_budget = os.getenv(
                "GROQ_MAX_INPUT_TOKENS",
                str(DEFAULT_MAX_INPUT_TOKENS),
            )
            try:
                max_input_tokens = int(configured_budget)
            except ValueError as exc:
                raise GroqConfigurationError(
                    "GROQ_MAX_INPUT_TOKENS must be a positive integer."
                ) from exc
        if (
            isinstance(max_input_tokens, bool)
            or not isinstance(max_input_tokens, int)
            or max_input_tokens <= 0
        ):
            raise GroqConfigurationError(
                "GROQ_MAX_INPUT_TOKENS must be a positive integer."
            )
        self.max_input_tokens = max_input_tokens
        self.client = client or Groq(api_key=self.api_key, max_retries=0)

    def generate_text(
        self,
        prompt: str,
        max_completion_tokens: int = 1000,
    ) -> str:
        estimated_prompt_tokens = estimate_prompt_tokens(prompt)
        LOGGER.info(
            "Groq chat request config: model=%s max_completion_tokens=%s "
            "reasoning_effort=low include_reasoning=false prompt_chars=%s "
            "estimated_input_tokens=%s max_input_tokens=%s",
            self.model,
            max_completion_tokens,
            len(prompt),
            estimated_prompt_tokens,
            self.max_input_tokens,
        )
        if estimated_prompt_tokens > self.max_input_tokens:
            raise GroqRequestError(
                "Estimated Groq prompt input of "
                f"{estimated_prompt_tokens} tokens exceeds the configured "
                f"budget of {self.max_input_tokens}.",
                status_code=413,
            )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                request: dict[str, Any] = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": max_completion_tokens,
                    "reasoning_effort": "low",
                    "include_reasoning": False,
                }
                response = self.client.chat.completions.create(
                    **request,
                )
                return self._extract_text(response)
            except APIStatusError as exc:
                status_code = exc.status_code
                error_type, error_code = self._api_error_metadata(exc)
                LOGGER.error(
                    "Groq API error: http_status=%s error_type=%s error_code=%s",
                    status_code,
                    error_type,
                    error_code,
                )
                if status_code in {401, 403}:
                    raise GroqRequestError(
                        f"Groq rejected GROQ_API_KEY (HTTP {status_code}). "
                        "Check that the key is valid and enabled.",
                        status_code=status_code,
                    ) from exc
                if status_code not in RETRYABLE_STATUS_CODES:
                    message = (
                        f"Groq request failed with HTTP {status_code} "
                        f"(type={error_type}, code={error_code})."
                    )
                    raise GroqRequestError(
                        message,
                        status_code=status_code,
                    ) from exc
                self._retry_or_raise(attempt, status_code, exc)
            except APIConnectionError as exc:
                self._retry_or_raise(attempt, None, exc)

        raise GroqRequestError("Groq request failed after all retry attempts.")

    @staticmethod
    def _api_error_metadata(error: APIStatusError) -> tuple[str, str]:
        body = error.body
        details = body.get("error") if isinstance(body, dict) else None
        if not isinstance(details, dict):
            return "unknown", "unknown"
        error_type = details.get("type")
        error_code = details.get("code")
        return (
            str(error_type)[:80] if error_type else "unknown",
            str(error_code)[:80] if error_code else "unknown",
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        choices = getattr(response, "choices", None)
        usage = getattr(response, "usage", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        safe_completion_tokens = (
            completion_tokens if isinstance(completion_tokens, int) else "unknown"
        )
        if not isinstance(choices, (list, tuple)) or not choices:
            LOGGER.error(
                "Groq response had no choices: completion_tokens=%s",
                safe_completion_tokens,
            )
            raise GroqResponseError(
                "Groq returned an invalid response: no choices "
                f"(completion_tokens={safe_completion_tokens})."
            )

        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        safe_finish_reason = str(finish_reason)[:40] if finish_reason else "unknown"
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            content_chars = len(content) if isinstance(content, str) else "unavailable"
            LOGGER.error(
                "Groq response had empty message content: finish_reason=%s "
                "completion_tokens=%s content_chars=%s",
                safe_finish_reason,
                safe_completion_tokens,
                content_chars,
            )
            raise GroqResponseError(
                "Groq returned empty or non-text message.content "
                f"(finish_reason={safe_finish_reason}, "
                f"completion_tokens={safe_completion_tokens}, "
                f"content_chars={content_chars})."
            )
        return content.strip()

    @staticmethod
    def _retry_or_raise(
        attempt: int,
        status_code: int | None,
        error: Exception,
    ) -> None:
        error_kind = (
            f"HTTP {status_code}"
            if status_code is not None
            else "a temporary connection error"
        )
        if attempt == MAX_ATTEMPTS:
            LOGGER.error(
                "Groq request failed after %s attempts (%s)",
                MAX_ATTEMPTS,
                error_kind,
            )
            if status_code == 429:
                message = (
                    "Groq rate limit persisted after 3 attempts. "
                    f"Check your Groq usage and rate limits. Details: {error}"
                )
            else:
                message = (
                    f"Groq request failed after 3 attempts ({error_kind}). "
                    f"Please try again later. Details: {error}"
                )
            raise GroqRequestError(message, status_code=status_code) from error

        delay = RETRY_DELAYS_SECONDS[attempt - 1]
        LOGGER.warning(
            "Groq request failed (%s, attempt %s/%s); retrying in %s second(s)",
            error_kind,
            attempt,
            MAX_ATTEMPTS,
            delay,
        )
        time.sleep(delay)
