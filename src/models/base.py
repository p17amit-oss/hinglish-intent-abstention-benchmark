"""
models/base.py

The common interface every provider wrapper implements, so the harness
loop never contains provider-specific logic -- it calls .classify(prompt)
and gets the same shape back no matter which of the 6 models is underneath.
This is what makes the harness reusable rather than five separate scripts.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ClassificationResult:
    predicted_label: str            # cleaned-up label the model returned
    raw_response: str               # exactly what came back -- kept for failure analysis
    latency_ms: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    cost_usd: Optional[float]
    error: Optional[str] = None     # populated only if the call itself failed


class ModelWrapper(ABC):
    name: str                       # e.g. "claude-haiku-4-5"
    provider: str                   # e.g. "anthropic"
    input_cost_per_1m: float        # USD per 1M input tokens
    output_cost_per_1m: float       # USD per 1M output tokens

    @abstractmethod
    def _call(self, prompt: str) -> Tuple[str, int, int]:
        """
        Provider-specific: send the prompt, return (raw_text, input_tokens,
        output_tokens). Every subclass implements only this method -- all
        timing, cost calculation, and error handling lives here in the base
        class so it's identical across models.
        """
        raise NotImplementedError

    def classify(self, prompt: str) -> ClassificationResult:
        start = time.perf_counter()
        try:
            raw_text, in_tok, out_tok = self._call(prompt)
            latency_ms = (time.perf_counter() - start) * 1000
            cost = (
                in_tok / 1_000_000 * self.input_cost_per_1m
                + out_tok / 1_000_000 * self.output_cost_per_1m
            )
            label = raw_text.strip().upper().strip(".")
            return ClassificationResult(
                predicted_label=label,
                raw_response=raw_text,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
            )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return ClassificationResult(
                predicted_label="ERROR",
                raw_response="",
                latency_ms=latency_ms,
                input_tokens=None,
                output_tokens=None,
                cost_usd=None,
                error=str(e),
            )
