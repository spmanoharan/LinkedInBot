"""
ingestion/build_index.py

Builds and persists two FAISS indices (Section 17):
  vectorstore/faiss_index/resume_index/
  vectorstore/faiss_index/cover_letter_index/

FAISS strategy:
  - IndexFlatIP  (inner-product / cosine similarity)
  - Embeddings normalized before storage
  - Separate indices for resumes and cover letters

Run:
  python main.py --build-index
  — or directly —
  cd rag && python -m ingestion.build_index
"""

import os
import yaml
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from ingestion.document_loader import load_all_documents
from ingestion.chunking import chunk_documents

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent      # rag/
CONFIG_PATH    = BASE_DIR / "config" / "model_config.yaml"
VECTORSTORE    = BASE_DIR / "vectorstore" / "faiss_index"

with open(CONFIG_PATH) as f:
    _cfg = yaml.safe_load(f)

EMBEDDING_MODEL = _cfg["embedding_model"]   # sentence-transformers/all-MiniLM-L6-v2
# ── Index type (change this one line to switch index) ─────────────────────────
# IndexFlatIP   → exact cosine similarity — best for your dataset size 
# IndexFlatL2   → exact euclidean distance
# IndexIVFFlat  → approximate, faster for 10k-1M vectors
# IndexHNSW     → approximate, very fast, high memory usage
# INDEX_TYPE = "IndexFlatIP"



# ── Per-file metadata (Section 7) ─────────────────────────────────────────────
# Adjust to match your actual resume files.
RESUME_METADATA: Dict[str, Dict] = {
    "Shanmugapriya_M_General.pdf": {
        "candidate_name"  : "Shanmugapriya M",
        "role_focus"      : "AI Engineer",
        "role_type"       : "Gen AI / ML",
        "experience_level": "Fresher",
        "experience_years": "0-1",
        "industry"        : "Artificial Intelligence",
        "primary_skills"  : ["Python", "LangChain", "LLMs", "RAG", "FAISS"],
        "skills"          : ["Python", "LangChain", "LLMs", "RAG", "FAISS",
                             "OpenAI API", "LangGraph", "Vector Databases"],
    },
    "Shanmugapriya_M_Triage_Engineer.pdf": {
        "candidate_name"  : "Shanmugapriya M",
        "role_focus"      : "Backend Engineer",
        "role_type"       : "Backend",
        "experience_level": "Experienced",
        "experience_years": "0-11",
        "industry"        : "Software Engineering",
        "primary_skills"  : ["Python", "FastAPI", "PostgreSQL", "C++", "Splunk"],
        "skills"          : ["Python", "FastAPI", "PostgreSQL", "Docker",
                             "REST APIs", "pytest"],
    },
    "Shanmugapriya_Manoharan_LLM.pdf": {
        "candidate_name"  : "Shanmugapriya M",
        "role_focus"      : "General Software Engineer",
        "role_type"       : "Full-Stack",
        "experience_level": "Experienced",
        "experience_years": "0-11",
        "industry"        : "Technology",
        "primary_skills"  : ["Python", "JavaScript", "SQL", "REST APIs"],
        "skills"          : ["Python", "JavaScript", "SQL", "REST APIs",
                             "Git", "Linux", "HTML", "CSS"],
    },
}

COVER_LETTER_METADATA: Dict[str, Dict] = {
    "cover_ai.txt": {
        "target_role"    : "AI Engineer",
        "tone"           : "professional",
        "seniority_level": "entry",
    },
    "cover_backend.txt": {
        "target_role"    : "Backend Engineer",
        "tone"           : "professional",
        "seniority_level": "entry",
    },
    "cover_general.txt": {
        "target_role"    : "Software Engineer",
        "tone"           : "professional",
        "seniority_level": "entry",
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_embeddings() -> HuggingFaceEmbeddings:
    """
    Returns HuggingFace local embeddings.
    Downloads model on first run (~90 MB), then cached locally.
    No API key required — runs fully on your machine.
    """
    return HuggingFaceEmbeddings(
        model_name    = EMBEDDING_MODEL,
        model_kwargs  = {"device": "cpu"},          # change to "cuda" for GPU
        encode_kwargs = {"normalize_embeddings": True},
    )


def _build_and_save(
    documents  : List[Document],
    embeddings : HuggingFaceEmbeddings,
    index_name : str,
) -> FAISS:
    """
    Build a FAISS index from documents and save it to disk.
    Uses IndexFlatIP (cosine) via LangChain's FAISS wrapper.
    """
    save_path = VECTORSTORE / index_name
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"\n[IndexBuilder] Building '{index_name}' "
          f"with {len(documents)} chunk(s)...")

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(str(save_path))

    print(f"[IndexBuilder] ✅ Saved '{index_name}' → {save_path}")
    return vectorstore


def load_index(index_name: str, embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Load a persisted FAISS index from disk."""
    load_path = VECTORSTORE / index_name
    if not load_path.exists():
        raise FileNotFoundError(
            f"FAISS index '{index_name}' not found at {load_path}. "
            "Run: python main.py --build-index"
        )
    vs = FAISS.load_local(
        str(load_path), embeddings, allow_dangerous_deserialization=True
    )
    print(f"[IndexBuilder] Loaded '{index_name}' from {load_path}")
    return vs


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_all_indices():
    """
    Full ingestion pipeline:
      load → chunk → embed → index → save
    """
    embeddings = _get_embeddings()

    # 1. Load raw documents
    raw = load_all_documents()

    if not raw["resumes"] and not raw["cover_letters"]:
        print("[IndexBuilder] ❌ No documents found. "
              "Add PDFs to data/resumes/ and TXTs to data/cover_letters/.")
        return None, None

    # 2. Chunk with metadata
    chunked = chunk_documents(
        resumes            = raw["resumes"],
        cover_letters      = raw["cover_letters"],
        resume_metadata_map= RESUME_METADATA,
        cover_metadata_map = COVER_LETTER_METADATA,
    )

    # 3. Build and save separate FAISS indices
    resume_store = None
    cover_store  = None

    if chunked["resume_chunks"]:
        resume_store = _build_and_save(
            chunked["resume_chunks"], embeddings, "resume_index"
        )

    if chunked["cover_letter_chunks"]:
        cover_store = _build_and_save(
            chunked["cover_letter_chunks"], embeddings, "cover_letter_index"
        )

    print("\n✅ All FAISS indices built successfully.")
    return resume_store, cover_store


# ── Direct execution ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    build_all_indices()