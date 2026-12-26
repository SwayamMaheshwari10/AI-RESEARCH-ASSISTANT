"""Hybrid retrieval: dense (Chroma) + sparse (BM25), merged with Reciprocal Rank Fusion."""

import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class HybridRetriever:
    def __init__(self, vectorstore, dense_k: int = 10, bm25_k: int = 10, rrf_k: int = 60):
        self.vectorstore = vectorstore
        self.dense_k, self.bm25_k, self.rrf_k = dense_k, bm25_k, rrf_k
        # BM25 is built in memory from the exact chunks stored in Chroma, so both
        # retrievers share the same IDs, text and metadata.
        self.chunks = vectorstore.get_all_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    def dense(self, query_embedding) -> list[dict]:
        return self.vectorstore.query(query_embedding, top_k=self.dense_k)

    def sparse(self, query: str) -> list[dict]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.bm25_k]
        # A zero score means the chunk shares no term with the query: not a real match.
        return [self.chunks[i] for i in top if scores[i] > 0]

    def retrieve(self, query: str, query_embedding) -> list[dict]:
        """Fuse both rankings with RRF: score(chunk) = sum over rankers of 1 / (k + rank)."""
        chunks, rrf = {}, {}
        for results in (self.dense(query_embedding), self.sparse(query)):
            for rank, chunk in enumerate(results, start=1):
                chunks[chunk["id"]] = chunk
                rrf[chunk["id"]] = rrf.get(chunk["id"], 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(rrf, key=rrf.get, reverse=True)
        return [{**chunks[i], "rrf_score": rrf[i]} for i in ranked]
