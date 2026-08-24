"""
models/sarvam_model.py

Wrapper for Sarvam's Indian-language model. Uses Sarvam-105B (sarvam-m,
originally planned, is deprecated and no longer available).

Reasoning mode is ON by default for Sarvam's models and reasoning tokens
bill as completion tokens -- explicitly disabled here (reasoning_effort=None)
since we want a bare label, not a reasoning trace, and leaving it on would
both inflate cost and risk truncated/empty responses if reasoning eats the
whole token budget (a documented gotcha in Sarvam's own docs).

Requires SARVAM_API_KEY in the environment. Pricing is in INR on Sarvam's
pricing page; converted to USD here at ~95.7 INR/USD (current at time of
writing) so cost tracking stays in one currency across all 6 models.
"""

import os

from sarvamai import SarvamAI

from models.base import ModelWrapper

INR_TO_USD = 1 / 95.7


class SarvamWrapper(ModelWrapper):
    provider = "sarvam"

    def __init__(self, model_name: str, input_cost_per_1m: float, output_cost_per_1m: float):
        self.name = model_name
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.client = SarvamAI(api_subscription_key=os.environ.get("SARVAM_API_KEY"))

    def _call(self, prompt: str):
        response = self.client.chat.completions(
            model=self.name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,  # a little more headroom than other providers -- see reasoning note
            reasoning_effort=None,  # disable thinking mode; we want a bare label
            temperature=0.0,
        )
        raw_text = response.choices[0].message.content or ""
        return raw_text, response.usage.prompt_tokens, response.usage.completion_tokens


def sarvam_105b():
    return SarvamWrapper(
        model_name="sarvam-105b",
        input_cost_per_1m=29.28 * INR_TO_USD,
        output_cost_per_1m=73.2 * INR_TO_USD,
    )
