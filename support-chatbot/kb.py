from pathlib import Path
from typing import List, Tuple
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"


class LocalKnowledgeBase:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)
        self.chunks: List[str] = []
        self.index: faiss.IndexFlatIP | None = None

    def _chunk_text(self, text: str, max_chars: int = 500) -> List[str]:
        """Splits markdown/text by paragraphs or double newlines into clean chunks."""
        raw_blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
        chunks: List[str] = []
        for block in raw_blocks:
            if len(block) <= max_chars:
                chunks.append(block)
            else:
                for i in range(0, len(block), max_chars):
                    chunks.append(block[i : i + max_chars].strip())
        return chunks

    def ingest_text(self, text: str) -> int:
        """Adds new text chunks into the FAISS index (cosine similarity via normalized IP)."""
        new_chunks = self._chunk_text(text)
        if not new_chunks:
            return 0

        embeddings = self.model.encode(new_chunks, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        return len(new_chunks)

    def ingest_file(self, file_path: str | Path) -> int:
        text = Path(file_path).read_text(encoding="utf-8")
        return self.ingest_text(text)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Returns top_k (chunk_text, similarity_score) pairs."""
        if self.index is None or not self.chunks:
            return []

        q_vec = self.model.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype="float32")
        scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append((self.chunks[idx], float(score)))
        return results

    def clear(self) -> None:
        self.chunks = []
        self.index = None