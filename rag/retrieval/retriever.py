"""
retrieval/retriever.py

MMR-based retriever over the two FAISS indices (Section 6).
Config from config/retriever_config.yaml:
  search_type  : mmr
  k            : 6
  fetch_k      : 20
  lambda_mult  : 0.5
  score_threshold: 0.75

Fallback to similarity_search when MMR raises an exception.
"""

import os
import yaml
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from ingestion.build_index import load_index

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
_rcfg_path  = BASE_DIR / "config" / "retriever_config.yaml"
_mcfg_path  = BASE_DIR / "config" / "model_config.yaml"

with open(_rcfg_path) as f:
    RCFG = yaml.safe_load(f)
with open(_mcfg_path) as f:
    MCFG = yaml.safe_load(f)


class DocumentRetriever:
    """
    Loads both FAISS indices on init.
    Exposes retrieve_resume_chunks() and retrieve_cover_letter_chunks().
    """

    def __init__(self):
        # Runs fully locally — no API key required
        self._embeddings = HuggingFaceEmbeddings(
            model_name = MCFG["embedding_model"],   # sentence-transformers/all-MiniLM-L6-v2
            model_kwargs = {"device": "cpu"},        # change to "cuda" if you have a GPU
            encode_kwargs = {"normalize_embeddings": True},
        )
        self.resume_store       : FAISS | None = None
        self.cover_letter_store : FAISS | None = None
        self._load_indices()

    # ── Index loading ─────────────────────────────────────────────────────────

    def _load_indices(self):
        try:
            self.resume_store = load_index("resume_index", self._embeddings)
        except FileNotFoundError as e:
            print(f"[Retriever] ⚠️  {e}")

        try:
            self.cover_letter_store = load_index("cover_letter_index", self._embeddings)
        except FileNotFoundError as e:
            print(f"[Retriever] ⚠️  {e}")

    # ── MMR search with fallback ──────────────────────────────────────────────

    def _mmr_search(
        self,
        store : FAISS,
        query : str,
        k     : int,
    ) -> List[Document]:
        """Run MMR; fall back to similarity search if MMR fails."""
        try:
            return store.max_marginal_relevance_search(
                query      = query,
                k          = k,
                fetch_k    = RCFG["fetch_k"],
                lambda_mult= RCFG["lambda_mult"],
            )
        except Exception as err:
            print(f"[Retriever] MMR failed ({err}), falling back to similarity search.")
            return store.similarity_search(query, k=k)

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve_resume_chunks(self, queries: List[str]) -> List[Document]:
        """
        Run MMR over resume_index for each query.
        Deduplicates across queries by comparing first-100-char content snippets.
        """
        if not self.resume_store:
            print("[Retriever] Resume index unavailable — returning empty list.")
            return []

        seen   : set          = set()
        chunks : List[Document] = []

        for query in queries:
            results = self._mmr_search(self.resume_store, query, RCFG["k"])
            for doc in results:
                key = doc.page_content[:100]
                if key not in seen:
                    seen.add(key)
                    chunks.append(doc)

        print(f"[Retriever] Resume chunks retrieved: {len(chunks)}")
        return chunks

    def retrieve_cover_letter_chunks(self, queries: List[str]) -> List[Document]:
        """
        Run MMR over cover_letter_index for each query.
        Returns at most min(k, 4) cover letter chunks (they're short templates).
        """
        if not self.cover_letter_store:
            print("[Retriever] Cover letter index unavailable — returning empty list.")
            return []

        k_cover = min(RCFG["k"], 4)
        seen    : set           = set()
        chunks  : List[Document] = []

        for query in queries:
            results = self._mmr_search(self.cover_letter_store, query, k_cover)
            for doc in results:
                key = doc.page_content[:100]
                if key not in seen:
                    seen.add(key)
                    chunks.append(doc)

        print(f"[Retriever] Cover letter chunks retrieved: {len(chunks)}")
        return chunks

    def retrieve_all(
        self,
        resume_queries: List[str],
        cover_queries : List[str],
    ) -> Dict[str, List[Document]]:
        """Convenience wrapper — retrieves both in one call."""
        return {
            "resume_chunks"       : self.retrieve_resume_chunks(resume_queries),
            "cover_letter_chunks" : self.retrieve_cover_letter_chunks(cover_queries),
        }