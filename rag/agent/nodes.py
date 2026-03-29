"""
agent/nodes.py

LangGraph node functions (Section 13).

Nodes defined here (in pipeline order):
  1. parse_job_description
  2. retrieve_documents
  3. tailor_resume
  4. generate_cover_letter
  5. validate_output
  6. submit_application

Extra node:
  fallback_retrieve  — used when primary retrieval returns nothing (Section 14)
"""

import json
import datetime
import pathlib
from typing import Dict, Any

from langchain_core.documents import Document

from agent.state import JobApplicationState
from generation.generator import ApplicationGenerator
from retrieval.retriever import DocumentRetriever
from retrieval.reranker import CrossEncoderReranker

# ── Singletons ────────────────────────────────────────────────────────────────
# Initialised lazily — only once per agent session.
_generator : ApplicationGenerator | None = None
_retriever : DocumentRetriever     | None = None
_reranker  : CrossEncoderReranker  | None = None

MAX_VALIDATION_ATTEMPTS = 2   # retry loop cap (Section 14)


def _gen() -> ApplicationGenerator:
    global _generator
    if _generator is None:
        _generator = ApplicationGenerator()
    return _generator


def _ret() -> DocumentRetriever:
    global _retriever
    if _retriever is None:
        _retriever = DocumentRetriever()
    return _retriever


def _rer() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


# ─────────────────────────────────────────────────────────────────────────────
# Node 1 — parse_job_description
# ─────────────────────────────────────────────────────────────────────────────

def parse_job_description(state: JobApplicationState) -> Dict[str, Any]:
    """
    Parse raw LinkedIn job description text into structured JSON.
    Fields: title, company, required_skills, preferred_skills,
            experience_required, tools, keywords, responsibilities.
    """
    print("\n[Node 1] parse_job_description")
    structured = _gen().parse_job_description(state["raw_job_description"])
    return {
        "job_description"    : structured,
        "application_status" : "parsed",
        "validation_attempts": 0,
        "error_message"      : None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 — retrieve_documents
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_documents(state: JobApplicationState) -> Dict[str, Any]:
    """
    Generate FAISS retrieval queries from the structured JD,
    then fetch relevant resume and cover letter chunks via MMR.
    Applies cross-encoder re-ranking to resume chunks.
    """
    print("\n[Node 2] retrieve_documents")

    # Generate search queries
    queries        = _gen().generate_retrieval_queries(state["job_description"])
    resume_q       = queries.get("resume_queries",
                                 [state["job_description"].get("title", "engineer")])
    cover_q        = queries.get("cover_letter_queries",
                                 [state["job_description"].get("title", "engineer")])

    # Retrieve from FAISS
    retrieved      = _ret().retrieve_all(resume_q, cover_q)
    resume_chunks  = retrieved["resume_chunks"]
    cover_chunks   = retrieved["cover_letter_chunks"]

    # Re-rank resume chunks
    if resume_chunks and resume_q:
        resume_chunks = _rer().rerank(resume_q[0], resume_chunks, top_k=8)

    retrieval_score = min(len(resume_chunks) / 8.0, 1.0)
    error = None if resume_chunks else (
        "No resume chunks retrieved. "
        "Ensure FAISS indices are built (--build-index) and resumes are in data/resumes/."
    )

    return {
        "retrieval_queries"  : queries,
        "resume_chunks"      : resume_chunks,
        "cover_letter_chunks": cover_chunks,
        "retrieval_score"    : retrieval_score,
        "application_status" : "retrieved",
        "error_message"      : error,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 — tailor_resume
# ─────────────────────────────────────────────────────────────────────────────

def tailor_resume(state: JobApplicationState) -> Dict[str, Any]:
    """
    Use retrieved resume chunks to generate an ATS-optimised tailored resume.
    Never fabricates — only rewrites retrieved content.
    """
    print("\n[Node 3] tailor_resume")

    data = _gen().tailor_resume(
        structured_jd = state["job_description"],
        resume_chunks = state["resume_chunks"],
    )

    tailored         = data.get("tailored_resume", "")
    kw_coverage      = data.get("keyword_coverage", [])
    kw_missing       = data.get("missing_keywords", [])
    required         = state["job_description"].get("required_skills", [])
    ats_pct          = (len(kw_coverage) / len(required) * 100) if required else 0.0

    return {
        "tailored_resume"    : tailored,
        "keyword_coverage"   : kw_coverage,
        "missing_keywords"   : kw_missing,
        "ats_match_percentage": round(ats_pct, 1),
        "application_status" : "resume_tailored",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4 — generate_cover_letter
# ─────────────────────────────────────────────────────────────────────────────

def generate_cover_letter(state: JobApplicationState) -> Dict[str, Any]:
    """
    Generate a personalised 250-400 word cover letter that references
    the specific company and role from the job description.
    """
    print("\n[Node 4] generate_cover_letter")

    data = _gen().generate_cover_letter(
        structured_jd      = state["job_description"],
        cover_letter_chunks= state["cover_letter_chunks"],
        resume_chunks      = state["resume_chunks"],
    )

    return {
        "tailored_cover_letter": data.get("cover_letter", ""),
        "application_status"   : "cover_letter_generated",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 5 — validate_output
# ─────────────────────────────────────────────────────────────────────────────

def validate_output(state: JobApplicationState) -> Dict[str, Any]:
    """
    Strict validation of the resume + cover letter:
      - No hallucinated skills
      - Resume aligns with JD
      - Cover letter references company correctly
      - No grammatical errors
    Returns PASS or FAIL with a list of issues.
    """
    print("\n[Node 5] validate_output")

    attempts   = state.get("validation_attempts", 0) + 1
    validation = _gen().validate_application(
        structured_jd  = state["job_description"],
        tailored_resume= state["tailored_resume"],
        cover_letter   = state["tailored_cover_letter"],
    )

    status = "validated" if validation.get("status") == "PASS" else "validation_failed"
    return {
        "validation_result"  : validation,
        "validation_attempts": attempts,
        "application_status" : status,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 6 — submit_application
# ─────────────────────────────────────────────────────────────────────────────

def submit_application(state: JobApplicationState) -> Dict[str, Any]:
    """
    Trigger the LinkedIn Easy Apply automation layer.
    If the automation module is unavailable, logs output and marks as 'skipped'.
    """
    print("\n[Node 6] submit_application")

    final_status = "failed"
    try:
        from agent.linkedin_automation import LinkedInEasyApply
        bot = LinkedInEasyApply()
        ok  = bot.apply(
            job_url           = state.get("linkedin_job_url", ""),
            resume_text       = state["tailored_resume"],
            cover_letter_text = state["tailored_cover_letter"],
            resume_chunks     = state["resume_chunks"],
        )
        final_status = "submitted" if ok else "failed"
    except ImportError:
        print("[Node 6] ⚠️  Automation layer not available — output logged only.")
        final_status = "skipped"
    except Exception as e:
        print(f"[Node 6] ❌ Submission error: {e}")
        final_status = "failed"

    _log_application(state, final_status)
    return {"application_status": final_status}


# ─────────────────────────────────────────────────────────────────────────────
# Fallback node — fallback_retrieve
# ─────────────────────────────────────────────────────────────────────────────

def fallback_retrieve(state: JobApplicationState) -> Dict[str, Any]:
    """
    Broader fallback queries when primary retrieval returns nothing.
    Used as conditional edge target from retrieve_documents.
    """
    print("\n[Node ?] fallback_retrieve")

    title        = state["job_description"].get("title", "software engineer")
    broad_q      = [title, "Python", "software development", "engineering"]
    resume_chunks = _ret().retrieve_resume_chunks(broad_q)
    cover_chunks  = _ret().retrieve_cover_letter_chunks([title])

    return {
        "resume_chunks"      : resume_chunks,
        "cover_letter_chunks": cover_chunks,
        "application_status" : "fallback_retrieved",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Logging helper  (Section 18)
# ─────────────────────────────────────────────────────────────────────────────

def _log_application(state: JobApplicationState, status: str):
    """Append one JSONL record to logs/applications.jsonl."""
    jd  = state.get("job_description", {})
    rec = {
        "timestamp"       : datetime.datetime.utcnow().isoformat(),
        "job_title"       : jd.get("title"),
        "company"         : jd.get("company"),
        "url"             : state.get("linkedin_job_url"),
        "status"          : status,
        "ats_match_pct"   : state.get("ats_match_percentage"),
        "retrieval_score" : state.get("retrieval_score"),
        "validation"      : state.get("validation_result", {}).get("status"),
        "keyword_coverage": state.get("keyword_coverage", []),
        "missing_keywords": state.get("missing_keywords", []),
    }
    log_path = pathlib.Path("logs/applications.jsonl")
    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[Logger] Application logged → status: {status}")