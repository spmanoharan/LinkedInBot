"""
ingestion/chunking.py

Semantic chunking strategy (Section 4 of spec):

RESUMES
  • Split by sections: Summary | Skills | Work Experience | Projects | Certifications
  • Each Work-Experience role becomes its own chunk
  • Chunk size : 300–600 tokens  (approx 1200–2400 chars)
  • Overlap    : 50 tokens        (approx 200 chars)
  • Metadata   : role_type | industry | experience_years | skills | document_type

COVER LETTERS
  • Stored as full templates — no heavy chunking
  • Max 800 tokens (≈ 3200 chars)
  • Metadata : target_role | tone | seniority_level | document_type
"""

import re
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Resume section regex patterns ─────────────────────────────────────────────
# (?i) flag placed ONCE at the very start of the combined pattern
_SECTION_PATTERNS = [
    r"^\s*(summary|objective|professional\s+summary|profile)\s*$",
    r"^\s*(skills|technical\s+skills|core\s+competencies|key\s+skills)\s*$",
    r"^\s*(experience|work\s+experience|employment|professional\s+experience)\s*$",
    r"^\s*(projects?|personal\s+projects?|key\s+projects?)\s*$",
    r"^\s*(education|academic\s+background|qualifications?)\s*$",
    r"^\s*(certifications?|certificates?|licenses?)\s*$",
    r"^\s*(awards?|achievements?|accomplishments?|honors?)\s*$",
    r"^\s*(publications?|research)\s*$",
]
_COMBINED = re.compile("(?i)" + "|".join(_SECTION_PATTERNS))

# ── Token ↔ char approximation (1 token ≈ 4 chars) ──────────────────────────
_CHUNK_MAX_CHARS   = 2400   # 600 tokens
_CHUNK_OVERLAP     = 200    # 50  tokens
_COVER_MAX_CHARS   = 3200   # 800 tokens
_COVER_OVERLAP     = 100


# ── Per-file metadata defaults ────────────────────────────────────────────────
# Users can override these by editing build_index.py RESUME_METADATA /
# COVER_LETTER_METADATA dictionaries.
_RESUME_DEFAULTS: Dict[str, Any] = {
    "candidate_name"  : "Shanmugapriya M",
    "role_type"       : "Software Engineer",
    "industry"        : "Technology",
    "experience_years": "0-11",
    "skills"          : [],
    "document_type"   : "resume",
}

_COVER_DEFAULTS: Dict[str, Any] = {
    "target_role"    : "Software Engineer",
    "tone"           : "professional",
    "seniority_level": "experienced",
    "document_type"  : "cover_letter",
}


# ─────────────────────────────────────────────────────────────────────────────
# RESUME CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def _split_into_sections(text: str) -> List[Dict[str, str]]:
    """
    Walk through lines and group them by detected section headers.
    Returns [{"header": str, "body": str}, ...]
    """
    lines    = text.splitlines()
    sections = []
    current  = {"header": "General", "body_lines": []}

    for line in lines:
        if _COMBINED.match(line):
            if current["body_lines"]:
                sections.append({
                    "header": current["header"],
                    "body"  : "\n".join(current["body_lines"]).strip(),
                })
            current = {"header": line.strip(), "body_lines": []}
        else:
            current["body_lines"].append(line)

    # Flush last section
    if current["body_lines"]:
        sections.append({
            "header": current["header"],
            "body"  : "\n".join(current["body_lines"]).strip(),
        })

    return [s for s in sections if s["body"]]


def _make_splitter(max_chars: int, overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size     = max_chars,
        chunk_overlap  = overlap,
        length_function= len,
        separators     = ["\n\n", "\n", " ", ""],
    )


def chunk_resume(
    document : Document,
    extra_meta: Dict[str, Any] | None = None,
) -> List[Document]:
    """
    Semantically chunk a resume Document.

    Steps
    -----
    1. Detect section headers → split text into sections.
    2. For each section, if it exceeds _CHUNK_MAX_CHARS → sub-split with overlap.
    3. Attach full metadata to every chunk.

    Returns a list of Document chunks.
    """
    extra_meta = extra_meta or {}
    base_meta  = {**_RESUME_DEFAULTS, **document.metadata, **extra_meta,
                  "document_type": "resume"}

    text     = document.page_content
    sections = _split_into_sections(text)

    # Fallback: no sections detected → fixed-size chunking
    if len(sections) <= 1:
        splitter = _make_splitter(_CHUNK_MAX_CHARS, _CHUNK_OVERLAP)
        raw_chunks = splitter.split_text(text)
        return [
            Document(
                page_content=chunk,
                metadata={**base_meta, "section": "auto", "chunk_index": str(i)},
            )
            for i, chunk in enumerate(raw_chunks)
        ]

    chunks: List[Document] = []
    for sec_idx, section in enumerate(sections):
        section_text = f"{section['header']}\n{section['body']}"

        if len(section_text) <= _CHUNK_MAX_CHARS:
            chunks.append(Document(
                page_content=section_text,
                metadata={**base_meta,
                          "section"    : section["header"],
                          "chunk_index": f"{sec_idx}.0"},
            ))
        else:
            splitter   = _make_splitter(_CHUNK_MAX_CHARS, _CHUNK_OVERLAP)
            sub_chunks = splitter.split_text(section_text)
            for sub_idx, sub in enumerate(sub_chunks):
                chunks.append(Document(
                    page_content=sub,
                    metadata={**base_meta,
                              "section"    : section["header"],
                              "chunk_index": f"{sec_idx}.{sub_idx}"},
                ))

    print(f"[Chunker] Resume '{base_meta.get('source_file', '')}' "
          f"→ {len(sections)} section(s) → {len(chunks)} chunk(s)")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# COVER LETTER CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def chunk_cover_letter(
    document  : Document,
    extra_meta: Dict[str, Any] | None = None,
) -> List[Document]:
    """
    Store cover letters as full templates.
    Only sub-split if they exceed 800 tokens (~3200 chars).
    """
    extra_meta = extra_meta or {}
    base_meta  = {**_COVER_DEFAULTS, **document.metadata, **extra_meta,
                  "document_type": "cover_letter"}

    text = document.page_content

    if len(text) <= _COVER_MAX_CHARS:
        chunks = [Document(
            page_content=text,
            metadata={**base_meta, "chunk_index": "0"},
        )]
    else:
        splitter   = _make_splitter(_COVER_MAX_CHARS, _COVER_OVERLAP)
        raw_chunks = splitter.split_text(text)
        chunks     = [
            Document(
                page_content=chunk,
                metadata={**base_meta, "chunk_index": str(i)},
            )
            for i, chunk in enumerate(raw_chunks)
        ]

    print(f"[Chunker] Cover letter '{base_meta.get('source_file', '')}' "
          f"→ {len(chunks)} chunk(s)")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# BATCH WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def chunk_documents(
    resumes             : List[Document],
    cover_letters       : List[Document],
    resume_metadata_map : Dict[str, Dict] | None = None,
    cover_metadata_map  : Dict[str, Dict] | None = None,
) -> Dict[str, List[Document]]:
    """
    Chunk all loaded documents in one call.

    Parameters
    ----------
    resume_metadata_map  : {filename → metadata_dict}
        Extra metadata injected per resume file (e.g. role_focus, skills).
    cover_metadata_map   : {filename → metadata_dict}
        Extra metadata injected per cover letter file.

    Returns
    -------
    {
        "resume_chunks"       : List[Document],
        "cover_letter_chunks" : List[Document],
    }
    """
    resume_metadata_map = resume_metadata_map or {}
    cover_metadata_map  = cover_metadata_map  or {}

    print("\n[Chunker] ── Chunking documents ─────────────────────────────")

    resume_chunks: List[Document] = []
    for doc in resumes:
        # here each doc is a pages from the original PDF, carrying metadata:
        #  source_file=page 1 from resume1.pdf, document_type="resume".    
        fname  = doc.metadata.get("source_file", "")
        # along with that we are passing meta data for this resume1.pdf file
        extra  = resume_metadata_map.get(fname, {})
        resume_chunks.extend(chunk_resume(doc, extra))

    cover_chunks: List[Document] = []
    for doc in cover_letters:
        fname = doc.metadata.get("source_file", "")
        extra = cover_metadata_map.get(fname, {})
        cover_chunks.extend(chunk_cover_letter(doc, extra))

    print(f"[Chunker] Total → {len(resume_chunks)} resume chunk(s), "
          f"{len(cover_chunks)} cover letter chunk(s)\n")

    return {
        "resume_chunks"       : resume_chunks,
        "cover_letter_chunks" : cover_chunks,
    }