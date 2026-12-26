import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from chromadb.errors import NotFoundError


class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = None):
        if persist_directory is None:
            # Keep persistence anchored to the project root regardless of cwd.
            persist_directory = str(Path(__file__).resolve().parent.parent / "data" / "vector_store")
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self._open(collection_name)
        print(f"[INFO] Vector store ready at {persist_directory} with collection '{collection_name}'")

    def _open(self, name: str):
        return self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def clear_collection(self):
        """Delete and recreate the collection to avoid stale retrieval results."""
        name = self.collection.name
        try:
            self.client.delete_collection(name=name)
        except NotFoundError:
            pass
        self.collection = self._open(name)

    def build_from_documents(self, chunks: List[Any], embeddings: np.ndarray):
        """Save chunk text, embeddings and metadata to ChromaDB."""
        documents = [chunk.page_content for chunk in chunks]
        # Chroma only accepts str/int/float/bool metadata values.
        metadatas = [{k: str(v) for k, v in chunk.metadata.items()} for chunk in chunks]

        # Deterministic, readable IDs ("paper.pdf-p3-c1") keep BM25 and Chroma aligned
        # and make results reproducible across indexing runs.
        ids, position = [], defaultdict(int)
        for meta in metadatas:
            source, page = Path(meta.get("source", "unknown")).name, meta.get("page", "?")
            ids.append(f"{source}-p{page}-c{position[(source, page)]}")
            position[(source, page)] += 1

        self.collection.add(
            documents=documents,
            embeddings=embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings,
            metadatas=metadatas,
            ids=ids,
        )

    def get_all_chunks(self) -> List[Dict]:
        """Return every stored chunk with its ID and metadata (used to build the BM25 index)."""
        data = self.collection.get(include=["documents", "metadatas"])
        return [
            {"id": i, "text": doc, "metadata": meta or {}}
            for i, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def query(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """Return the top_k nearest chunks by cosine distance."""
        count = self.collection.count()
        if count == 0 or top_k <= 0:
            return []
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=min(top_k, count)
        )
        return [
            {"id": i, "text": doc, "metadata": meta, "score": dist}
            for i, doc, meta, dist in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]
