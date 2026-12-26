"""Run the RAG pipeline on the benchmark questions and save the outputs."""

import argparse
import hashlib
import json
from pathlib import Path

from src.data_loader import load_all_pdfs
from src.search import PROMPT, RAGSearch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUTS = DATA / "Outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("dense", "hybrid_rerank"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    questions = json.loads((DATA / "evaluation_dataset.json").read_text(encoding="utf-8"))
    config = {
        "mode": args.mode,
        "top_k": args.top_k,
        "generator_model": "openai/gpt-oss-120b",
        "embedding_model": "all-MiniLM-L6-v2",
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
    }

    # Separate index so evaluation runs do not touch the app's own index.
    rag = RAGSearch(persist_directory=str(DATA / "eval_index"), collection_name="rag_evaluation")
    rag.index_documents(load_all_pdfs(str(DATA / "pdfs")))

    records = []
    for question in questions:
        result = rag.answer(question["question"], top_k=args.top_k, mode=args.mode)
        records.append({
            **question,
            "evaluation_config": config,
            "generated_answer": result["answer"],
            "contexts": result["contexts"],
            "sources": result["sources"],
            "retrieval_s": result["retrieval_s"],
            "generation_s": result["generation_s"],
        })
        print(f"{question['question_id']} done")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUTS / f"rag_outputs_{args.mode}.json"
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()