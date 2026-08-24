"""
models/xai_model.py

Wrapper for xAI Grok models. Uses the OpenAI-compatible endpoint xAI
provides, so this reuses the openai SDK with a different base_url rather
than a separate xAI-specific library.

Model note: grok-4.1-fast (originally planned as our cheap-tier choice) was
retired May 15, 2026 and now redirects to grok-4.3 -- using grok-4.3
directly rather than the dead alias.

Requires XAI_API_KEY in the environment.
"""

import os

from openai import OpenAI

from models.base import ModelWrapper


class GrokWrapper(ModelWrapper):
    provider = "xai"

    def __init__(self, model_name: str, input_cost_per_1m: float, output_cost_per_1m: float):
        self.name = model_name
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.client = OpenAI(
            api_key=os.environ.get("XAI_API_KEY"),
            base_url="https://api.x.ai/v1",
        )

    def _call(self, prompt: str):
        response = self.client.chat.completions.create(
            model=self.name,
            max_tokens=20,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.choices[0].message.content or ""
        return raw_text, response.usage.prompt_tokens, response.usage.completion_tokens


def grok():
    return GrokWrapper(
        model_name="grok-4.3",
        input_cost_per_1m=1.25,
        output_cost_per_1m=2.50,
    )
