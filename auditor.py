import sys
import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from app import query_rag
from extractor import GeminiModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, AnswerRelevancyMetric, FaithfulnessMetric

#connect to rag
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent  # llm eval root
thp_rag_path = project_root / "THP-RAG"
sys.path.append(str(thp_rag_path))

load_dotenv(dotenv_path=thp_rag_path / ".env")


def run_performance_audit():
    #load pdfs
    goldens_path = Path(__file__).parent / "results" / "goldens.json"
    if not goldens_path.exists():
        print(f"could not find {goldens_path}")
        return

    with open(goldens_path, "r") as f:
        goldens = json.load(f)

    # judge
    gemini_judge = GeminiModel(model_name="gemini-2.0-flash")

    recall_metric = ContextualRecallMetric(threshold=0.7, model=gemini_judge, async_mode=False)
    relevancy_metric = AnswerRelevancyMetric(threshold=0.7, model=gemini_judge, async_mode=False)
    faithfulness_metric = FaithfulnessMetric(threshold=0.7, model=gemini_judge, async_mode=False)

    test_cases = []

    print(f"querying RAG for {len(goldens)} cases...")

    for i, entry in enumerate(goldens):
        print(f"[{i + 1}/{len(goldens)}] RAG query: {entry['input'][:60]}...")

        try:
            rag_output = query_rag(entry['input'])

            test_case = LLMTestCase(
                input=entry['input'],
                actual_output=rag_output["answer"],
                retrieval_context=rag_output["context"],
                expected_output=entry['expected_output']
            )
            test_cases.append(test_case)
        except Exception as e:
            print(f"failed on case {i + 1}: {e}")

    # evaluation
    results = []

    for i, test_case in enumerate(test_cases):
        print(f"evaluating case {i + 1}/{len(test_cases)}...")
        try:
            # metrics
            recall_metric.measure(test_case)
            relevancy_metric.measure(test_case)
            faithfulness_metric.measure(test_case)

            print(f"    Rec: {recall_metric.score:.2f} | Rel: {relevancy_metric.score:.2f} | Faith: {faithfulness_metric.score:.2f}")

            results.append({
                "case": i + 1,
                "input": test_case.input,
                "recall": recall_metric.score,
                "relevancy": relevancy_metric.score,
                "faithfulness": faithfulness_metric.score, # Added to report
                "reason_recall": recall_metric.reason,
                "reason_relevancy": relevancy_metric.reason,
                "reason_faithfulness": faithfulness_metric.reason # Added reasoning
            })

            #cooldown
            if i < len(test_cases) - 1:
                time.sleep(12)

        except Exception as e:
            if "429" in str(e):
                print(f"quota exhausted. waiting 30s")
                time.sleep(30)
            else:
                print(f"evaluation error on case {i + 1}: {e}")
            continue

    # final report
    print("\naudit success")
    output_path = Path(__file__).parent / "results" / "audit_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"report saved to: {output_path}")


if __name__ == "__main__":
    run_performance_audit()