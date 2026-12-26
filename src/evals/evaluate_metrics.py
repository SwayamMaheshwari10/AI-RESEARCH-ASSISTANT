"""Score saved RAG outputs with RAGAS."""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "data" / "Outputs"

JUDGE_MODEL = "qwen/qwen3.8-27b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="file inside data/Outputs/")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    args = parser.parse_args()

    path = OUTPUTS / args.input
    records = json.loads(path.read_text(encoding="utf-8"))

    load_dotenv(ROOT / ".env")  # provides GROQ_API_KEY
    llm = ChatGroq(model=args.judge_model, temperature=0, max_tokens=16384)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    answer_relevancy.strictness = 1  # Groq supports only one completion per request

    data = Dataset.from_dict({
        "user_input": [r["question"] for r in records],
        "response": [r["generated_answer"] for r in records],
        "retrieved_contexts": [r["contexts"] for r in records],
        "reference": [r["ground_truth_answer"] for r in records],
    })
    result = evaluate(
        data,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, timeout=300),
        raise_exceptions=True,
    )

    for name in METRICS:
        for record, score in zip(records, result[name]):
            record.setdefault("ragas_scores", {})[name] = score
    for record in records:
        record["ragas_judge_model"] = args.judge_model
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    for name in METRICS:
        mean = sum(r["ragas_scores"][name] for r in records) / len(records)
        print(f"{name.replace('_', ' ').title():<20}{mean:.4f}")


if __name__ == "__main__":
    main()