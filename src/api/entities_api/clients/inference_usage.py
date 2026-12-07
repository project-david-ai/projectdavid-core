"""Request-scoped observations of OpenAI-compatible inference usage.

No persistence, pricing, estimation, or provider-specific request options.
A missing counter is unknown; repeated snapshots are never additive.
"""

from dataclasses import dataclass
from typing import Optional
from uuid import uuid4


def _count(value):
    if type(value) is not int or value < 0:  # noqa: E721
        raise ValueError("Expected a non-negative integer token count")
    return value


def _optional_count(data, key):
    value = data.get(key)
    return None if value is None else _count(value)


def _details(data, key):
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Expected a usage details object")
    return value


@dataclass(frozen=True)
class InferenceUsage:
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    reasoning_output_tokens: Optional[int] = None

    @classmethod
    def from_provider(cls, usage):
        if not isinstance(usage, dict):
            raise ValueError("Expected a usage object")
        inp = _optional_count(usage, "prompt_tokens")
        out = _optional_count(usage, "completion_tokens")
        total = _optional_count(usage, "total_tokens")
        cached = _optional_count(
            _details(usage, "prompt_tokens_details"), "cached_tokens"
        )
        flat_cached = _optional_count(usage, "cached_tokens")
        if cached is not None and flat_cached is not None and cached != flat_cached:
            raise ValueError("Conflicting cached token counts")
        if cached is None:
            cached = flat_cached
        reasoning = _optional_count(
            _details(usage, "completion_tokens_details"), "reasoning_tokens"
        )
        if inp is not None and out is not None:
            if total is not None and total != inp + out:
                raise ValueError("Inconsistent total token count")
            total = inp + out
        if total is not None and any(x is not None and x > total for x in (inp, out)):
            raise ValueError("Token component exceeds total")
        if cached is not None and inp is not None and cached > inp:
            raise ValueError("Cached tokens exceed input tokens")
        if reasoning is not None and out is not None and reasoning > out:
            raise ValueError("Reasoning tokens exceed output tokens")
        return cls(inp, out, total, cached, reasoning)


class InferenceAttemptMeter:
    """Single-use meter. The caller owns lifetime and eventual persistence.

    The latest nonempty valid snapshot is retained, not summed. Transport
    termination is separate from usage completeness; a provider-specific
    adapter must establish whether the observation is final.
    """

    def __init__(self):
        self.attempt_id = uuid4().hex
        self.model = None
        self.provider_response_id = None
        self.usage = None
        self.invalid_usage_frames = 0
        self.conflicting_response_ids = False
        self.status = "pending"

    @property
    def authority(self):
        return "provider_reported" if self.usage is not None else "unavailable"

    def begin(self, model):
        if self.status != "pending":
            raise RuntimeError("Inference attempt meter cannot be reused")
        self.model = model
        self.status = "streaming"

    def observe(self, frame):
        if not isinstance(frame, dict):
            return
        response_id = frame.get("id")
        if isinstance(response_id, str) and response_id:
            if self.provider_response_id is None:
                self.provider_response_id = response_id
            elif response_id != self.provider_response_id:
                self.conflicting_response_ids = True
        raw = frame.get("usage")
        if raw is None:
            return
        try:
            snapshot = InferenceUsage.from_provider(raw)
        except ValueError:
            self.invalid_usage_frames += 1
            return
        if snapshot != InferenceUsage():
            self.usage = snapshot

    def finish(self, status):
        if self.status == "streaming":
            self.status = status
