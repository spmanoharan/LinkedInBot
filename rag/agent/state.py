"""
agent/state.py

LangGraph state schema (Section 12).

The spec defines the minimal fields:
    job_description       : dict
    resume_chunks         : list
    cover_letter_chunks   : list
    tailored_resume       : str
    tailored_cover_letter : str
    application_status    : str

Extended here with fields needed by the full pipeline
(retrieval queries, validation, metrics, etc.).
"""

from typing import TypedDict, List, Dict, Any, Optional
from langchain_core.documents import Document


class JobApplicationState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────────
    raw_job_description : str           # Raw text scraped / pasted from LinkedIn
    linkedin_job_url    : str           # Source URL (for logging)

    # ── Parsed Job Description (Section 8) ────────────────────────────────────
    job_description     : dict          # Structured JSON {title, company, skills, …}

    # ── Retrieval (Sections 6, 9) ─────────────────────────────────────────────
    retrieval_queries   : Dict[str, Any]   # {resume_queries, cover_letter_queries, …}
    resume_chunks       : list             # List[Document] — retrieved resume chunks
    cover_letter_chunks : list             # List[Document] — retrieved cover letter chunks

    # ── Generation (Sections 10, 11) ──────────────────────────────────────────
    tailored_resume       : str         # Final ATS-optimised resume text
    tailored_cover_letter : str         # Final personalised cover letter text
    keyword_coverage      : List[str]   # ATS keywords matched
    missing_keywords      : List[str]   # ATS keywords not covered

    # ── Validation (Section 15) ───────────────────────────────────────────────
    validation_result   : Dict[str, Any]   # {status: PASS|FAIL, issues: [...]}
    validation_attempts : int              # Tracks regeneration loop count

    # ── Submission (Section 16) ───────────────────────────────────────────────
    screening_answers   : Dict[str, str]   # {question: answer}
    application_status  : str              # pending | submitted | failed | skipped | dry_run

    # ── Metrics / Logging (Sections 18, 19) ───────────────────────────────────
    ats_match_percentage : float        # keyword_coverage / required_skills × 100
    retrieval_score      : float        # Proxy: chunk count ratio

    # ── Error handling ─────────────────────────────────────────────────────────
    error_message        : Optional[str]