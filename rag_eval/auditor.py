"""Runs a golden test set against a RAG pipeline and scores each answer with
three DeepEval metrics — Contextual Recall, Answer Relevancy, Faithfulness —
using Gemini as the judge. Any pipeline registered in `rag_eval.pipeline` can
be audited by name via --pipeline.
"""
import argparse
import json
import time
from pathlib import Path

from deepeval.metrics import AnswerRelevancyMetric, ContextualRecallMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from rag_eval.judge import GeminiJudge
from rag_eval.pipeline import RAGPipeline, load_pipeline
from rag_eval.retry import with_backoff

load_dotenv()


def build_test_cases(goldens: list[dict], pipeline: RAGPipeline) -> list[LLMTestCase]:
    test_cases = []
    print(f"querying pipeline for {len(goldens)} cases...")
    for i, entry in enumerate(goldens):
        print(f"[{i + 1}/{len(goldens)}] {entry['input'][:60]}...")
        try:
            output = pipeline(entry["input"])
            test_cases.append(
                LLMTestCase(
                    input=entry["input"],
                    actual_output=output["answer"],
                    retrieval_context=output["context"],
                    expected_output=entry["expected_output"],
                )
            )
        except Exception as e:
            print(f"    failed: {e}")
    return test_cases


def score_test_cases(
    test_cases: list[LLMTestCase], judge_model: str, threshold: float, cooldown: float
) -> list[dict]:
    judge = GeminiJudge(judge_model)
    metrics = {
        "recall": ContextualRecallMetric(threshold=threshold, model=judge, async_mode=False),
        "relevancy": AnswerRelevancyMetric(threshold=threshold, model=judge, async_mode=False),
        "faithfulness": FaithfulnessMetric(threshold=threshold, model=judge, async_mode=False),
    }

    results = []
    for i, test_case in enumerate(test_cases):
        print(f"evaluating case {i + 1}/{len(test_cases)}...")
        try:
            scores = {}
            for key, metric in metrics.items():
                with_backoff(lambda m=metric: m.measure(test_case))
                scores[key] = {"score": metric.score, "reason": metric.reason}

            print("    " + " | ".join(f"{k}: {v['score']:.2f}" for k, v in scores.items()))
            results.append(
                {
                    "case": i + 1,
                    "input": test_case.input,
                    **{k: v["score"] for k, v in scores.items()},
                    **{f"reason_{k}": v["reason"] for k, v in scores.items()},
                }
            )
        except Exception as e:
            print(f"    evaluation error: {e}")
            continue

        if cooldown and i < len(test_cases) - 1:
            time.sleep(cooldown)

    return results


def run_audit(
    goldens_path: Path,
    output_path: Path,
    *,
    pipeline_name: str = "thp_rag",
    judge_model: str = "gemini-3.7-flash",
    threshold: float = 0.7,
    cooldown: float = 12.0,
) -> None:
    if not goldens_path.exists():
        raise FileNotFoundError(f"could not find {goldens_path}")

    goldens = json.loads(goldens_path.read_text())
    pipeline = load_pipeline(pipeline_name)

    test_cases = build_test_cases(goldens, pipeline)
    results = score_test_cases(test_cases, judge_model, threshold, cooldown)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\naudit complete — report saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", default="thp_rag", help="registered adapter name (see rag_eval/pipeline.py)")
    parser.add_argument("--goldens", type=Path, default=Path("results/goldens.json"))
    parser.add_argument("--output", type=Path, default=Path("results/audit_report.json"))
    parser.add_argument("--judge-model", default="gemini-3.7-flash")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument(
        "--cooldown", type=float, default=12.0, help="seconds to sleep between cases to stay under rate limits"
    )
    args = parser.parse_args()

    run_audit(
        args.goldens,
        args.output,
        pipeline_name=args.pipeline,
        judge_model=args.judge_model,
        threshold=args.threshold,
        cooldown=args.cooldown,
    )


if __name__ == "__main__":
    main()
