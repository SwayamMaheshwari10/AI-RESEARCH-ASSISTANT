"""RAG pipeline: hybrid retrieval (dense + BM25 + RRF) -> cross-encoder rerank -> grounded answer."""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.embedding import EmbeddingPipeline
from src.reranker import CrossEncoderReranker
from src.retrieval import HybridRetriever
from src.vectorstore import VectorStore

load_dotenv()

MODES = ("dense", "hybrid", "hybrid_rerank")
NO_RESULTS = "No relevant information found in the uploaded documents."
PROMPT = """You are an AI research assistant.

Answer the question using ONLY the context below.
If the answer is not present in the context, say so clearly.

Context:
{context}

Question:
{question}

Answer:"""


def build_sources(chunks: list[dict]) -> list[dict]:
    """Unique (file, page) citations built from chunk metadata, never from the LLM."""
    sources, seen = [], set()
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        file = Path(meta.get("source", "")).name or "Unknown source"
        try:
            page = int(meta["page"]) + 1  # PyPDFLoader pages are 0-based; show 1-based.
        except (KeyError, TypeError, ValueError):
            page = None
        if (file, page) not in seen:
            seen.add((file, page))
            sources.append({"file": file, "page": page})
    return sources


class RAGSearch:
    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = "pdf_documents",
        llm_model: str = "openai/gpt-oss-120b",
    ):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")

        self.embedding_pipeline = EmbeddingPipeline()
        self.vectorstore = VectorStore(collection_name=collection_name, persist_directory=persist_directory)
        self.retriever = HybridRetriever(self.vectorstore)  # BM25 over what is already stored
        self.reranker = CrossEncoderReranker()
        # The Groq SDK retries 429/5xx responses with backoff; max_retries raises the cap.
        self.llm = ChatGroq(model=llm_model, groq_api_key=api_key, temperature=0.1, max_retries=5)
        print("[INFO] RAGSearch initialized (LangChain + Groq)")

    def index_documents(self, documents: list) -> None:
        """Chunk, embed and store documents (replacing the collection), then rebuild BM25."""
        chunks = self.embedding_pipeline.chunk_documents(documents)
        embeddings = self.embedding_pipeline.embed_chunks(chunks)
        self.vectorstore.clear_collection()
        self.vectorstore.build_from_documents(chunks, embeddings)
        self.retriever = HybridRetriever(self.vectorstore)

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> list[dict]:
        """dense = vector search only; hybrid = dense + BM25 via RRF; hybrid_rerank = + cross-encoder."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        embedding = self.embedding_pipeline.model.encode(query)
        if mode == "dense":
            return self.retriever.dense(embedding)[:top_k]
        candidates = self.retriever.retrieve(query, embedding)
        if mode == "hybrid":
            return candidates[:top_k]
        return self.reranker.rerank(query, candidates, top_k=top_k)

    def answer(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> dict:
        """Return the answer plus its contexts, sources and per-stage latency (seconds)."""
        start = time.perf_counter()
        chunks = self.retrieve(query, top_k=top_k, mode=mode)
        retrieved = time.perf_counter()
        if not chunks:
            return {"answer": NO_RESULTS, "contexts": [], "sources": [],
                    "retrieval_s": retrieved - start, "generation_s": 0.0}

        context = "\n\n".join(c["text"] for c in chunks)
        response = self.llm.invoke(PROMPT.format(context=context, question=query))
        return {
            "answer": response.content.strip(),
            "contexts": [c["text"] for c in chunks],
            "sources": build_sources(chunks),
            "retrieval_s": retrieved - start,
            "generation_s": time.perf_counter() - retrieved,
        }

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        """Answer + citations as one string (what the Streamlit app displays)."""
        result = self.answer(query, top_k=top_k)
        if not result["sources"]:
            return result["answer"]
        lines = [f"[{i}] {s['file']} - page {s['page'] or 'N/A'}" for i, s in enumerate(result["sources"], 1)]
        return result["answer"] + "\n\nSources:\n" + "\n".join(lines)
