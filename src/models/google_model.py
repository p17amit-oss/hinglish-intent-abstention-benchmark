"""
models/google_model.py

Wrapper for Google Gemini models. Cheap tier: Gemini 3.5 Flash-Lite.
(gemini-2.5-flash-lite was originally planned but returned a 404 on first
real test -- sunset for new API users as of this project, redirecting to
gemini-3.5-flash-lite. Caught by actually running it, not by re-reading docs.)

Requires GOOGLE_API_KEY in the environment.
"""

import os

from google import genai

from models.base import ModelWrapper


class GeminiWrapper(ModelWrapper):
    provider = "google"

    def __init__(self, model_name: str, input_cost_per_1m: float, output_cost_per_1m: float):
        self.name = model_name
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    def _call(self, prompt: str):
        response = self.client.models.generate_content(
            model=self.name,
            contents=prompt,
        )
        raw_text = response.text or ""
        usage = response.usage_metadata
        return raw_text, usage.prompt_token_count, usage.candidates_token_count


def gemini_flash_lite():
    return GeminiWrapper(
        model_name="gemini-3.5-flash-lite",
        input_cost_per_1m=0.30,
        output_cost_per_1m=2.50,
    )
