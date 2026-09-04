"""Wraps a Gemini model as a DeepEval-compatible LLM, used both as the judge
that scores metrics and as the generator behind synthetic golden creation.
"""
import os

from deepeval.models.base_model import DeepEvalBaseLLM
from google import genai


class GeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "gemini-3.7-flash"):
        self.model_name = model_name
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        self.client = genai.Client(api_key=api_key)

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(model=self.model_name, contents=prompt)
        return response.text

    async def a_generate(self, prompt: str) -> str:
        response = await self.client.aio.models.generate_content(model=self.model_name, contents=prompt)
        return response.text

    def get_model_name(self) -> str:
        return self.model_name
