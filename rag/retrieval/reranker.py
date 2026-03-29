"""
retrieval/reranker.py

Cross-encoder re-ranker (Section 21 — Production Improvements).
Uses sentence-transformers CrossEncoder for precise relevance scoring
after initial FAISS MMR retrieval.

Falls back to original ordering if the model is unavailable.
"""

from typing import List
from langchain_core.documents import Document


class CrossEncoderReranker:
    """
    Re-ranks a list of Documents against a query using a cross-encoder model.

    Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
      — fast, accurate, good for passage re-ranking.

    Usage
    -----
    reranker = CrossEncoderReranker()
    top_docs = reranker.rerank(query="AI Engineer Python", documents=retrieved, top_k=5)
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model     = None
        self._load()

    def _load(self):
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            print(f"[Reranker] ✅ Cross-encoder loaded: {self.model_name}")
        except ImportError:
            print("[Reranker] ⚠️  sentence-transformers not installed. "
                  "pip install sentence-transformers")
        except Exception as e:
            print(f"[Reranker] ⚠️  Could not load cross-encoder: {e}")

    # ── Public API ────────────────────────────────────────────────────────────

    def rerank(
        self,
        query    : str,
        documents: List[Document],
        top_k    : int = 6,
    ) -> List[Document]:
        """
        Score each document against the query, sort descending, return top_k.
        Falls back to documents[:top_k] if the model is unavailable.
        """
        if not self._model or not documents:
            return documents[:top_k]

        pairs  = [(query, doc.page_content) for doc in documents]
        scores = self._model.predict(pairs)

        ranked = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
        result = [doc for _, doc in ranked[:top_k]]

        print(f"[Reranker] Re-ranked {len(documents)} → kept top {len(result)}")
        return result