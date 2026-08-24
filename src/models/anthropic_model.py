"""
models/anthropic_model.py

Wrapper for Claude models. Covers both our cheap-tier model (Haiku 4.5) and
our frontier model (Opus 4.8) -- same API, just a different model string and
cost rate, so one class handles both rather than duplicating code.

Requires ANTHROPIC_API_KEY in the environment (loaded from .env).
"""

import os

from anthropic import Anthropic

from models.base import ModelWrapper


class ClaudeWrapper(ModelWrapper):
    provider = "anthropic"

    def __init__(self, model_name: str, input_cost_per_1m: float, output_cost_per_1m: float):
        self.name = model_name
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def _call(self, prompt: str):
        message = self.client.messages.create(
            model=self.name,
            max_tokens=20,  # a label is a few tokens; keep this tight
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = message.content[0].text
        return raw_text, message.usage.input_tokens, message.usage.output_tokens


def claude_haiku():
    return ClaudeWrapper(
        model_name="claude-haiku-4-5-20251001",
        input_cost_per_1m=0.80,
        output_cost_per_1m=4.00,
    )


def claude_opus():
    return ClaudeWrapper(
        model_name="claude-opus-4-8",
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
    )
