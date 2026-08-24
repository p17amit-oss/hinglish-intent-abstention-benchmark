"""
models/openai_model.py

Wrapper for OpenAI models. Cheap tier: GPT-5.6 Luna.

Reasoning is ON by default for GPT-5.6 models (effort: medium) and reasoning
tokens count against max_completion_tokens -- caught this the same way we
caught it for Sarvam: a real test returned a BLANK prediction while still
reporting 20 output tokens used, meaning the entire token budget was consumed
by invisible reasoning before any visible answer was produced. Fixed by
explicitly setting reasoning_effort="none" and giving a bit more headroom.

Requires OPENAI_API_KEY in the environment.
"""

import os

from openai import OpenAI

from models.base import ModelWrapper


class OpenAIWrapper(ModelWrapper):
    provider = "openai"

    def __init__(self, model_name: str, input_cost_per_1m: float, output_cost_per_1m: float):
        self.name = model_name
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def _call(self, prompt: str):
        response = self.client.chat.completions.create(
            model=self.name,
            max_completion_tokens=50,  # headroom -- see reasoning note above
            reasoning_effort="none",   # a label needs no reasoning; avoids the blank-response bug
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.choices[0].message.content or ""
        return raw_text, response.usage.prompt_tokens, response.usage.completion_tokens


def gpt_luna():
    return OpenAIWrapper(
        model_name="gpt-5.6-luna",
        input_cost_per_1m=0.20,
        output_cost_per_1m=1.20,
    )
