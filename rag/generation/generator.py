"""
generation/generator.py

All LLM generation calls for the job application pipeline.
Uses HuggingFace Inference API (config/model_config.yaml) via LangChain.
Embedding runs fully locally via sentence-transformers — no API key needed.

Methods
-------
parse_job_description(raw_text)            → dict  (Section 8)
generate_retrieval_queries(structured_jd)  → dict  (Section 9)
tailor_resume(structured_jd, chunks)       → dict  (Section 10)
generate_cover_letter(jd, cover, resume)   → dict  (Section 11)
validate_application(jd, resume, letter)   → dict  (Section 15)
answer_screening_question(q, chunks)       → str   (Section 16)
"""

import os
import json
import re
import yaml
from pathlib import Path
from typing import List, Dict, Any
import torch


# from langchain_community.llms import HuggingFaceHub
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.documents import Document

from generation.prompts import (
    JD_PARSE_PROMPT,
    RETRIEVAL_QUERY_PROMPT,
    RESUME_TAILOR_PROMPT,
    COVER_LETTER_PROMPT,
    VALIDATION_PROMPT,
    SCREENING_PROMPT,
)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
with open(BASE_DIR / "config" / "model_config.yaml") as f:
    _cfg = yaml.safe_load(f)


# ── Helpers ───────────────────────────────────────────────────────────────────

# def _build_llm(temperature: float | None = None) -> HuggingFaceHub:
#     """
#     Returns a HuggingFaceHub LLM using the free Inference API.
#     Requires HF_API_TOKEN in your .env file.
#     Get a free token at: https://huggingface.co/settings/tokens
#     """
#     return HuggingFaceHub(
#         repo_id    = ,
#         huggingfacehub_api_token = os.environ["HF_API_TOKEN"],
#         model_kwargs = {
#             "temperature" : temperature if temperature is not None else _cfg["temperature"],
#             "max_new_tokens": _cfg["max_tokens"],
#             "return_full_text": False,   # return only the generated part
#         },
#     )

def _build_llm():
    model_id = _cfg["llm_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        # torch_dtype=torch.float16,
        dtype=torch.float16 ,
        # device_map="auto",       # puts on GPU if available
    )

    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=_cfg["max_tokens"],
        # temperature=_cfg["temperature"],
    )

    return HuggingFacePipeline(pipeline=gen_pipe)


import json
import re
from typing import Dict, Any

def _parse_json(text: str) -> Dict:
    clean = re.sub(r"```(?:json)?|```", "", text).strip()
    print(f"[Shanmu Debugs] Raw LLM output (first 200 chars): {clean[:200]}")

    # Take the last JSON block (model's answer), not the prompt schema
    start = clean.rfind("{")
    end = clean.rfind("}")

    if start == -1 or end == -1 or start > end:
        print("[Generator] ⚠️ No JSON object found in LLM output")
        print(f"[Generator]    Raw (first 400 chars): {clean[:400]}")
        return {}

    json_str = clean[start : end + 1]
    print(f"[Shanmu Debugs] JSON candidate: {json_str[:200]}")

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"[Generator] ⚠️  JSON parse error: {e}")
        print(f"[Generator]    JSON candidate (first 400 chars): {json_str[:400]}")
        return {}

def _docs_to_text(docs: List[Document]) -> str:
    """Format documents as numbered, metadata-annotated text blocks."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source  = doc.metadata.get("source_file", "")
        section = doc.metadata.get("section", "")
        header  = f"[Chunk {i}"
        if source:
            header += f" | {source}"
        if section:
            header += f" | {section}"
        header += "]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


# ── Main class ────────────────────────────────────────────────────────────────

class ApplicationGenerator:
    """
    Central LLM generation hub for the LinkedIn Job Application Agent.
    All methods are stateless — pass inputs, receive structured outputs.
    """

    def __init__(self):
        self._llm = _build_llm()
        print(f"[Generator] Initialized with model: {_cfg['llm_model']}")

    # ── 1. Parse Job Description ──────────────────────────────────────────────

    def parse_job_description(self, raw_text: str) -> Dict[str, Any]:
        """
        Convert raw LinkedIn job description text → structured JSON.
        Fields: title, company, required_skills, preferred_skills,
                experience_required, tools, keywords, responsibilities
        """
        print("[Generator] Parsing job description...")
        chain  = JD_PARSE_PROMPT | self._llm
        result = chain.invoke({"job_description_text": raw_text})
        # parsed = _parse_json(result.content)
        parsed = _parse_json(result)
        print(f"[Generator] ✅ Parsed: {parsed.get('title')} @ {parsed.get('company')}")
        return parsed

    # ── 2. Generate Retrieval Queries ─────────────────────────────────────────

    def generate_retrieval_queries(self, structured_jd: Dict) -> Dict[str, Any]:
        """
        Given a structured JD, generate FAISS search queries for
        resume chunks and cover letter templates.
        Returns: {resume_queries, cover_letter_queries, key_matching_skills}
        """
        print("[Generator] Generating retrieval queries...")
        chain  = RETRIEVAL_QUERY_PROMPT | self._llm
        result = chain.invoke({"structured_jd": json.dumps(structured_jd, indent=2)})
        # queries = _parse_json(result.content)
        queries = _parse_json(result)
        print(f"[Generator] ✅ Queries → "
              f"{len(queries.get('resume_queries', []))} resume, "
              f"{len(queries.get('cover_letter_queries', []))} cover letter")
        return queries

    # ── 3. Tailor Resume ──────────────────────────────────────────────────────

    def tailor_resume(
        self,
        structured_jd : Dict,
        resume_chunks : List[Document],
    ) -> Dict[str, Any]:
        """
        Rewrite retrieved resume chunks to maximise ATS keyword match.
        Returns: {tailored_resume, keyword_coverage, missing_keywords}
        Constraint: never fabricate — only use retrieved content.
        """
        print("[Generator] Tailoring resume...")
        chain  = RESUME_TAILOR_PROMPT | self._llm
        result = chain.invoke({
            "structured_jd": json.dumps(structured_jd, indent=2),
            "resume_chunks": _docs_to_text(resume_chunks),
        })
        # data = _parse_json(result.content)
        data = _parse_json(result)
        print(f"[Generator] ✅ Resume tailored | "
              f"matched: {len(data.get('keyword_coverage', []))}, "
              f"missing: {len(data.get('missing_keywords', []))}")
        return data

    # ── 4. Generate Cover Letter ──────────────────────────────────────────────

    def generate_cover_letter(
        self,
        structured_jd     : Dict,
        cover_letter_chunks: List[Document],
        resume_chunks     : List[Document],
    ) -> Dict[str, Any]:
        """
        Produce a personalised 250-400 word cover letter.
        References specific company & role from the JD.
        Returns: {cover_letter}
        """
        print("[Generator] Generating cover letter...")
        chain  = COVER_LETTER_PROMPT | self._llm
        result = chain.invoke({
            "structured_jd"      : json.dumps(structured_jd, indent=2),
            "cover_letter_chunks": _docs_to_text(cover_letter_chunks),
            "resume_chunks"      : _docs_to_text(resume_chunks[:4]),  # top 4
        })
        data       = _parse_json(result)
        word_count = len(data.get("cover_letter", "").split())
        print(f"[Generator] ✅ Cover letter generated ({word_count} words)")
        return data

    # ── 5. Validate Application ───────────────────────────────────────────────

    def validate_application(
        self,
        structured_jd : Dict,
        tailored_resume: str,
        cover_letter  : str,
    ) -> Dict[str, Any]:
        """
        Strict validator — checks for hallucinated skills, alignment,
        company reference, and grammar.
        Returns: {status: "PASS" | "FAIL", issues: [...]}
        """
        print("[Generator] Validating application...")
        chain  = VALIDATION_PROMPT | _build_llm()  # HF min temp ~0.1
        result = chain.invoke({
            "structured_jd" : json.dumps(structured_jd, indent=2),
            "tailored_resume": tailored_resume,
            "cover_letter"  : cover_letter,
        })
        data   = _parse_json(result)
        status = data.get("status", "FAIL")
        issues = data.get("issues", [])
        print(f"[Generator] Validation → {status}"
              + (f" | Issues: {issues}" if issues else ""))
        return data

    # ── 6. Screening Question Answerer ────────────────────────────────────────

    def answer_screening_question(
        self,
        question     : str,
        resume_chunks: List[Document],
    ) -> str:
        """
        Answer a LinkedIn screening question using ONLY retrieved resume content.
        2-4 sentences, no fabrication.
        """
        print(f"[Generator] Answering screening Q: {question[:60]}...")
        chain  = SCREENING_PROMPT | self._llm
        result = chain.invoke({
            "resume_content": _docs_to_text(resume_chunks),
            "question"      : question,
        })
        answer = result.strip()
        print(f"[Generator] Answer: {answer[:80]}...")
        return answer