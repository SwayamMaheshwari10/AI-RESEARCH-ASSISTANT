"""Print dense and hybrid + rerank results side by side."""

import json
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parents[2] / "data" / "Outputs"
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")

ROWS = [
    *((name.replace("_", " ").title(), lambda r, n=name: r["ragas_scores"][n]) for name in METRICS),
    ("Retrieval latency (s)", lambda r: r["retrieval_s"]),
    ("Generation latency (s)", lambda r: r["generation_s"]),
    ("Total latency (s)", lambda r: r["retrieval_s"] + r["generation_s"]),
]


def main() -> None:
    dense = json.loads((OUTPUTS / "rag_outputs_dense.json").read_text(encoding="utf-8"))
    hybrid = json.loads((OUTPUTS / "rag_outputs_hybrid_rerank.json").read_text(encoding="utf-8"))

    print(f"{'Metric':<26}{'Dense':>10}{'Hybrid + Rerank':>18}{'Change':>10}")
    print("-" * 64)
    for title, get in ROWS:
        left = sum(map(get, dense)) / len(dense)
        right = sum(map(get, hybrid)) / len(hybrid)
        print(f"{title:<26}{left:>10.4f}{right:>18.4f}{right - left:>+10.4f}")


if __name__ == "__main__":
    main()