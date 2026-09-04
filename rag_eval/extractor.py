"""Generates a synthetic golden test set (question / expected-answer pairs)
from a source PDF, using DeepEval's Synthesizer to read and "evolve"
questions out of the text with a Gemini judge model.
"""
import argparse
from pathlib import Path

from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig
from dotenv import load_dotenv
from pypdf import PdfReader

from rag_eval.judge import GeminiJudge

load_dotenv()


def extract_contexts(pdf_path: Path, pages_per_context: int) -> list[list[str]]:
    reader = PdfReader(pdf_path)
    contexts: list[list[str]] = []
    buffer = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            buffer += f"--- Page {i + 1} ---\n{text}\n"
        if (i + 1) % pages_per_context == 0 or (i + 1) == len(reader.pages):
            contexts.append([buffer])
            buffer = ""
    return contexts


def generate_goldens(
    pdf_path: Path,
    output_dir: Path,
    *,
    pages_per_context: int = 4,
    max_goldens_per_context: int = 1,
    num_evolutions: int = 1,
    judge_model: str = "gemini-3.7-flash",
) -> None:
    print(f"sampling {pdf_path}...")
    contexts = extract_contexts(pdf_path, pages_per_context)
    print(f"extracted {len(contexts)} context windows")

    synthesizer = Synthesizer(
        model=GeminiJudge(judge_model),
        evolution_config=EvolutionConfig(num_evolutions=num_evolutions),
    )
    synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        max_goldens_per_context=max_goldens_per_context,
        include_expected_output=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    synthesizer.save_as(file_type="json", directory=str(output_dir))
    print(f"goldens saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="source PDF to generate goldens from")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--pages-per-context", type=int, default=4)
    parser.add_argument("--max-goldens-per-context", type=int, default=1)
    parser.add_argument("--num-evolutions", type=int, default=1)
    parser.add_argument("--judge-model", default="gemini-3.7-flash")
    args = parser.parse_args()

    generate_goldens(
        args.pdf,
        args.output_dir,
        pages_per_context=args.pages_per_context,
        max_goldens_per_context=args.max_goldens_per_context,
        num_evolutions=args.num_evolutions,
        judge_model=args.judge_model,
    )


if __name__ == "__main__":
    main()
