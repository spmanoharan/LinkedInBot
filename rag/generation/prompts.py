"""
generation/prompts.py

All LangChain ChatPromptTemplates used by the agent.
System prompts are loaded from config/prompt_config.yaml (Sections 9-11, 15, 16, 22).
"""

import yaml
from pathlib import Path

from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

# ── Load prompt strings from config ──────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
_cfg_path  = BASE_DIR / "config" / "prompt_config.yaml"
with open(_cfg_path) as f:
    _P = yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Job Description Parser  (Section 8)
# ─────────────────────────────────────────────────────────────────────────────
JD_PARSE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "You are an expert job description analyst. "
        "Extract structured information precisely from LinkedIn job descriptions."
    ),
    HumanMessagePromptTemplate.from_template(
        """Parse the following LinkedIn job description into this exact JSON schema:

{{
  "title"              : "<job title>",
  "company"            : "<company name>",
  "required_skills"    : ["<skill>", ...],
  "preferred_skills"   : ["<skill>", ...],
  "experience_required": "<e.g. 0-2 years>",
  "tools"              : ["<tool>", ...],
  "keywords"           : ["<keyword>", ...],
  "responsibilities"   : ["<responsibility>", ...]
}}

Formatting rules (very important):
- Return ONLY a valid JSON object.
- No backticks, no ```json fences.
- No comments, no explanations, no extra text.
- All keys above must be present, even if some arrays are empty.

Job Description:
{job_description_text}

Now output the JSON object:"""
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Retrieval Query Generator  (Section 9)
# ─────────────────────────────────────────────────────────────────────────────
RETRIEVAL_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(_P["retrieval_query_prompt"]),
    HumanMessagePromptTemplate.from_template(
        """Structured Job Description (JSON):
{structured_jd}

Return ONLY this JSON:
{{
  "resume_queries"        : ["<query1>", "<query2>", "<query3>"],
  "cover_letter_queries"  : ["<query1>", "<query2>"],
  "key_matching_skills"   : ["<skill1>", "<skill2>", ...]
}}"""
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Resume Tailoring  (Section 10)
# ─────────────────────────────────────────────────────────────────────────────
RESUME_TAILOR_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(_P["resume_optimization_prompt"]),
    HumanMessagePromptTemplate.from_template(
        """Structured Job Description:
{structured_jd}

Retrieved Resume Chunks:
{resume_chunks}

Return ONLY this JSON:
{{
  "tailored_resume"   : "<full tailored resume text>",
  "keyword_coverage"  : ["<matched keyword>", ...],
  "missing_keywords"  : ["<not covered>", ...]
}}"""
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Cover Letter Generation  (Section 11)
# ─────────────────────────────────────────────────────────────────────────────
COVER_LETTER_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(_P["cover_letter_prompt"]),
    HumanMessagePromptTemplate.from_template(
        """Structured Job Description:
{structured_jd}

Retrieved Cover Letter Template:
{cover_letter_chunks}

Retrieved Resume Highlights:
{resume_chunks}

Return ONLY this JSON:
{{
  "cover_letter": "<final cover letter text — 250 to 400 words>"
}}"""
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Application Validator  (Section 15)
# ─────────────────────────────────────────────────────────────────────────────
VALIDATION_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(_P["validation_prompt"]),
    HumanMessagePromptTemplate.from_template(
        """Job Description:
{structured_jd}

Tailored Resume:
{tailored_resume}

Cover Letter:
{cover_letter}

Return ONLY this JSON:
{{
  "status": "PASS" or "FAIL",
  "issues": ["<issue1>", ...]
}}"""
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Screening Question Answerer  (Section 16)
# ─────────────────────────────────────────────────────────────────────────────
SCREENING_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(_P["screening_question_prompt"]),
    HumanMessagePromptTemplate.from_template(
        """Candidate Resume Content:
{resume_content}

Question: {question}

Answer in 2-4 sentences using only the resume content above. No fabrication."""
    ),
])