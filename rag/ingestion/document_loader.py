"""
ingestion/document_loader.py

Loads resumes (PDF) and cover letters (TXT) from the data/ directory.
Each document gets base metadata attached before chunking.
"""

from pathlib import Path
from typing import List, Dict

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent          # rag/
RESUME_DIR = BASE_DIR / "data" / "resumes"
COVER_DIR  = BASE_DIR / "data" / "cover_letters"


def load_resumes() -> List[Document]:
    """
    Load every PDF inside data/resumes/.
    Returns a flat list of LangChain Document objects (one per PDF page).
    Each document carries:
        source_file   – filename
        document_type – "resume"
    """
    documents: List[Document] = []

    pdf_files = list(RESUME_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"[Loader] ⚠️  No PDF files found in {RESUME_DIR}. "
              "Add resume_ai_engineer.pdf, resume_backend.pdf, resume_general.pdf")
        return documents

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pages  = loader.load()
        for page in pages:
            page.metadata["source_file"]   = pdf_path.name
            page.metadata["document_type"] = "resume"
        documents.extend(pages)
        print(f"[Loader] ✅ Loaded resume  : {pdf_path.name}  ({len(pages)} page(s))")

    return documents


def load_cover_letters() -> List[Document]:
    """
    Load every .txt file inside data/cover_letters/.
    Returns a flat list of LangChain Document objects (one per file).
    Each document carries:
        source_file   – filename
        document_type – "cover_letter"
    """
    documents: List[Document] = []

    txt_files = list(COVER_DIR.glob("*.txt"))
    if not txt_files:
        print(f"[Loader] ⚠️  No TXT files found in {COVER_DIR}.")
        return documents

    for txt_path in txt_files:
        loader = TextLoader(str(txt_path))
        docs   = loader.load()
        for doc in docs:
            doc.metadata["source_file"]   = txt_path.name
            doc.metadata["document_type"] = "cover_letter"
        documents.extend(docs)
        print(f"[Loader] ✅ Loaded cover   : {txt_path.name}")

    return documents


def load_all_documents() -> Dict[str, List[Document]]:
    """
    Convenience wrapper – loads both resumes and cover letters.

    Returns:
        {
            "resumes"      : List[Document],
            "cover_letters": List[Document]
        }
    """
    print("\n[Loader] ── Loading documents ──────────────────────────────")
    resumes       = load_resumes()
    cover_letters = load_cover_letters()
    print(f"[Loader] Total: {len(resumes)} resume page(s), "
          f"{len(cover_letters)} cover letter(s)\n")
    return {"resumes": resumes, "cover_letters": cover_letters}