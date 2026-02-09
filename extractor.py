import os
import json
from pypdf import PdfReader
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig  # New import
from deepeval.models.base_model import DeepEvalBaseLLM
from google import genai


# gemini wrapper
class GeminiModel(DeepEvalBaseLLM):
    def __init__(self, model_name="gemini-2.0-flash"):
        self.model_name = model_name
        self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text

    async def a_generate(self, prompt: str) -> str:
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text

    def get_model_name(self):
        return self.model_name


# pdf extraction
def get_all_contexts_from_pdf(pdf_path, pages_per_context=4):
    print(f"sampling {pdf_path}...")
    reader = PdfReader(pdf_path)
    contexts = []
    temp_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            temp_text += f"--- Page {i + 1} ---\n{text}\n"
        if (i + 1) % pages_per_context == 0 or (i + 1) == len(reader.pages):
            contexts.append([temp_text])
            temp_text = ""
    return contexts


def scale_golden_dataset(pdf_path):
    all_contexts = get_all_contexts_from_pdf(pdf_path)
    gemini_model = GeminiModel()

    evolution_config = EvolutionConfig(num_evolutions=1)

    synthesizer = Synthesizer(
        model=gemini_model,
        evolution_config=evolution_config
    )

    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=all_contexts,
        max_goldens_per_context=1,
        include_expected_output=True
    )

    if not os.path.exists("./results"):
        os.makedirs("./results")

    synthesizer.save_as(file_type="json", directory="./results")

if __name__ == "__main__":
    scale_golden_dataset("thpguide.pdf")