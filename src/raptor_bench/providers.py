"""Explicit OpenAI-compatible gateway routes, bounded attempts, and safe response caches."""

import os
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletion

from .config import Limits, ProviderConfig
from .io import append_jsonl, digest, read_json, write_json


class BudgetExceeded(RuntimeError):
    """Raised before another request when the configured run allowance is exhausted."""


class ProviderFailure(RuntimeError):
    """Safe failure with no provider error text, Authorization headers, or credentials."""

    def __init__(self, status: int | None):
        self.status = status
        self.fatal = status is not None and status not in {408, 429} and status < 500
        super().__init__(f"Provider request failed (HTTP {status or 'connection'})")


class Budget:
    """Persist reservations before requests, including failed attempts and resumed runs.

    Input token allowance uses a conservative local estimate, not a provider billing
    guarantee. Output reservations use max_tokens. A hard call cap always applies.
    Single-process use only; concurrent writers are not supported.
    """

    def __init__(self, path: Path, limits: Limits):
        self.path, self.limits = path, limits
        self.state = (
            read_json(path)
            if path.exists()
            else {
                "attempts": 0,
                "reserved_input_tokens": 0,
                "reserved_output_tokens": 0,
            }
        )

    def reserve(self, input_tokens: int, output_tokens: int) -> None:
        proposed = {
            "attempts": self.state["attempts"] + 1,
            "reserved_input_tokens": self.state["reserved_input_tokens"] + input_tokens,
            "reserved_output_tokens": self.state["reserved_output_tokens"] + output_tokens,
        }
        caps = (
            self.limits.max_calls,
            self.limits.max_input_tokens,
            self.limits.max_output_tokens,
        )
        if any(value > cap for value, cap in zip(proposed.values(), caps, strict=True)):
            raise BudgetExceeded("Run allowance exhausted or disabled (zero limits)")
        write_json(self.path, proposed)
        self.state = proposed


class Gateway:
    """Send OpenAI-compatible requests to an explicit provider route.

    API key is read only from the configured local environment variable. SDK retry
    is disabled; all attempts pass through the persistent run budget. Redirects
    are disabled so a provider cannot forward credentials to a different host.
    """

    def __init__(
        self,
        config: ProviderConfig,
        cache: Path,
        budget: Budget,
        tokenizer,
        events: Path,
        transport: httpx.BaseTransport | None = None,
        sleeper=time.sleep,
        *,
        config_sha256: str | None = None,
    ):
        key = os.environ.get(config.key_env)
        if not key or key.endswith("REPLACE_LOCALLY"):
            raise ValueError(f"Set local environment variable {config.key_env}")
        self.config, self.cache, self.budget = config, cache, budget
        self.tokenizer, self.events, self.sleeper = tokenizer, events, sleeper
        self.event_provenance = {"config_sha256": config_sha256} if config_sha256 else {}
        self.client = OpenAI(
            api_key=key,
            base_url=config.base_url,
            max_retries=0,
            http_client=httpx.Client(
                transport=transport,
                follow_redirects=False,
                timeout=config.timeout_seconds,
            ),
        )

    def close(self) -> None:
        """Release transport connections; response artifacts remain on disk."""
        self.client.close()

    def catalog(self) -> dict:
        """Read only the explicitly configured, same-origin catalog URL."""
        if not self.config.models_url:
            raise ValueError("No models_url configured")
        try:
            return self.client.get(self.config.models_url, cast_to=dict[str, object])
        except APIStatusError as error:
            raise ProviderFailure(error.status_code) from None
        except APIConnectionError:
            raise ProviderFailure(None) from None

    def complete(self, messages: list[dict], purpose: str) -> dict:
        """Return cached or newly generated text, usage and returned model.

        Empty/truncated responses fail explicitly; they are not cached as summaries
        or treated as successful QA predictions. No response repair calls are made.
        """
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.config.max_output_tokens,
            **self.config.extra_body,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        identity = {
            "provider": self.config.model_dump(),
            "payload": payload,
            "purpose": purpose,
        }
        cache_path = self.cache / f"{digest(identity)}.json"
        if cache_path.exists():
            return {**read_json(cache_path), "cache_hit": True}
        # cl100k count is a reservation proxy; usage reports remain authoritative.
        reserve_input = 2 * sum(self.tokenizer.count(m["content"]) + 16 for m in messages)
        for attempt in range(3):
            self.budget.reserve(reserve_input, self.config.max_output_tokens)
            started = time.perf_counter()
            try:
                response = self.client.post(
                    self.config.completion_path,
                    cast_to=ChatCompletion,
                    body=payload,
                )
            except APIStatusError as error:
                status = error.status_code
            except APIConnectionError:
                status = None
            else:
                usage = response.usage.model_dump() if response.usage else None
                event = {
                    **self.event_provenance,
                    "purpose": purpose,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "http_status": 200,
                    "usage": usage,
                    "model": response.model,
                    "seconds": time.perf_counter() - started,
                }
                append_jsonl(self.events, event)
                if not response.choices:
                    raise ProviderFailure(200)
                choice = response.choices[0]
                content = choice.message.content
                if not content or choice.finish_reason not in {"stop", "end_turn"}:
                    raise ProviderFailure(200)
                result = {
                    "content": content,
                    "response_id": response.id,
                    "usage": usage,
                    "model": response.model,
                    "finish_reason": choice.finish_reason,
                    "seconds": event["seconds"],
                }
                write_json(cache_path, result)
                return {**result, "cache_hit": False}
            append_jsonl(
                self.events,
                {
                    **self.event_provenance,
                    "purpose": purpose,
                    "http_status": status,
                    "attempt": attempt + 1,
                },
            )
            failure = ProviderFailure(status)
            if failure.fatal or attempt == 2:
                raise failure from None
            self.sleeper(2**attempt)
        raise AssertionError("Unreachable retry state")
