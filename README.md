# 🤖 LinkedIn Auto Job Application Agent
### RAG-Powered · LangChain · LangGraph · FAISS · HuggingFace · 100% Free

An autonomous AI agent that stores your resumes and cover letters in a FAISS
vector database, retrieves the most relevant content for each job posting using
RAG, tailors your resume and cover letter using a free HuggingFace LLM,
validates the output for accuracy, and automatically submits LinkedIn Easy Apply
applications — **no paid API required**.

---

## 📁 Project Structure

```
your_project/
├── venv/                            ← virtual environment (outside rag/)
└── rag/
    │
    ├── config/
    │   ├── model_config.yaml        # Embedding model, LLM, temperature
    │   ├── retriever_config.yaml    # MMR search params
    │   └── prompt_config.yaml       # All system prompts
    │
    ├── data/
    │   ├── resumes/
    │   │   ├── resume_ai_engineer.pdf   ← YOUR resume (AI / ML roles)
    │   │   ├── resume_backend.pdf       ← YOUR resume (Backend roles)
    │   │   └── resume_general.pdf       ← YOUR resume (General roles)
    │   │
    │   └── cover_letters/
    │       ├── cover_ai.txt         # Cover letter template — AI Engineer
    │       ├── cover_backend.txt    # Cover letter template — Backend Engineer
    │       └── cover_general.txt    # Cover letter template — General roles
    │
    ├── vectorstore/
    │   └── faiss_index/             # Auto-generated — do not edit manually
    │       ├── resume_index/
    │       └── cover_letter_index/
    │
    ├── ingestion/
    │   ├── document_loader.py       # Loads PDF resumes and TXT cover letters
    │   ├── chunking.py              # Semantic section-based chunking
    │   └── build_index.py           # Builds & saves FAISS indices
    │
    ├── retrieval/
    │   ├── retriever.py             # MMR retrieval with dedup + fallback
    │   └── reranker.py              # Cross-encoder re-ranking
    │
    ├── generation/
    │   ├── prompts.py               # All LangChain prompt templates
    │   └── generator.py             # All LLM generation calls
    │
    ├── agent/
    │   ├── state.py                 # LangGraph TypedDict state schema
    │   ├── nodes.py                 # 6 pipeline node functions + fallback
    │   ├── graph.py                 # LangGraph flow with conditional edges
    │   └── linkedin_automation.py   # Playwright / Selenium Easy Apply bot
    │
    ├── main.py                      # CLI entry point
    ├── requirements.txt             # All Python dependencies
    ├── .env                         # Your secrets (never commit this)
    ├── .env.example                 # Safe template to copy from
    └── .gitignore
```

---

## 🏗️ System Architecture

```
LinkedIn Job Posting (URL or pasted text)
              │
              ▼
  ┌───────────────────────┐
  │  parse_job_description │── HuggingFace LLM → structured JSON
  └───────────┬───────────┘   {title, company, skills, keywords ...}
              │
              ▼
  ┌───────────────────────┐
  │   retrieve_documents   │── HF Embeddings (local) → FAISS MMR search
  └───────────┬───────────┘   Cross-Encoder rerank
              │
       ┌──────┴────────────────────────────────┐
       │ (empty retrieval)                       │ (chunks found)
       ▼                                         ▼
  fallback_retrieve                        tailor_resume
  broad queries retry              HuggingFace LLM → ATS resume
       │                                         │
       └──────────────────────────►──────────────┘
                                                 │
                                                 ▼
                                    generate_cover_letter
                                    HuggingFace LLM → 250-400 words
                                                 │
                                                 ▼
                                         validate_output
                                    HuggingFace LLM → PASS / FAIL
                                                 │
                            ┌────────────────────┤
                            │ FAIL (retries < 2)  │ PASS
                            ▼                     ▼
                      tailor_resume        submit_application
                      (regenerate)         Playwright / Selenium
                                                   │
                                                   ▼
                                        logs/applications.jsonl
```

---

## ⚙️ Tech Stack

| Layer | Technology | Cost |
|---|---|---|
| LLM | `mistralai/Mistral-7B-Instruct-v0.3` via HuggingFace Inference API | Free tier |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` | Free, runs locally |
| Vector Store | FAISS — `IndexFlatIP` (cosine similarity) | Free |
| Retrieval | MMR — Maximal Marginal Relevance | Free |
| Re-ranking | Cross-Encoder `ms-marco-MiniLM-L-6-v2` | Free, runs locally |
| Orchestration | LangGraph | Free |
| Framework | LangChain | Free |
| Automation | Playwright → Selenium fallback | Free |

> 💡 **Embeddings run 100% locally** on your CPU — no internet or token needed for indexing.
> The only token needed is `HF_API_TOKEN` for LLM inference calls.

---

## 🚀 Setup — Step by Step

### Step 1 — Create project folders

**Windows PowerShell:**
```powershell
mkdir your_project
cd your_project
python -m venv venv
venv\Scripts\activate

mkdir rag
cd rag
mkdir config
mkdir data
mkdir data\resumes
mkdir data\cover_letters
mkdir vectorstore
mkdir vectorstore\faiss_index
mkdir ingestion
mkdir retrieval
mkdir generation
mkdir agent
```

**Mac / Linux / Git Bash:**
```bash
mkdir your_project && cd your_project
python -m venv venv
source venv/bin/activate

mkdir -p rag/{config,data/{resumes,cover_letters},vectorstore/faiss_index,ingestion,retrieval,generation,agent}
cd rag
```

---

### Step 2 — Copy all project files

Place every downloaded file into its matching folder:

```
main.py                              → rag/
requirements.txt                     → rag/
.env.example                         → rag/
config/model_config.yaml             → rag/config/
config/retriever_config.yaml         → rag/config/
config/prompt_config.yaml            → rag/config/
ingestion/document_loader.py         → rag/ingestion/
ingestion/chunking.py                → rag/ingestion/
ingestion/build_index.py             → rag/ingestion/
retrieval/retriever.py               → rag/retrieval/
retrieval/reranker.py                → rag/retrieval/
generation/prompts.py                → rag/generation/
generation/generator.py              → rag/generation/
agent/state.py                       → rag/agent/
agent/nodes.py                       → rag/agent/
agent/graph.py                       → rag/agent/
agent/linkedin_automation.py         → rag/agent/
data/cover_letters/cover_ai.txt      → rag/data/cover_letters/
data/cover_letters/cover_backend.txt → rag/data/cover_letters/
data/cover_letters/cover_general.txt → rag/data/cover_letters/
```

Create `__init__.py` in each package folder:

```powershell
# Windows PowerShell
New-Item ingestion\__init__.py -ItemType File
New-Item retrieval\__init__.py  -ItemType File
New-Item generation\__init__.py -ItemType File
New-Item agent\__init__.py      -ItemType File
```

```bash
# Mac / Linux / Git Bash
touch ingestion/__init__.py retrieval/__init__.py generation/__init__.py agent/__init__.py
```

---

### Step 3 — Install dependencies

Make sure your venv is activated first, then:

```bash
pip install -r requirements.txt
playwright install chromium
```

> The first run will also automatically download the embedding model
> (`all-MiniLM-L6-v2`, ~90 MB) and cache it locally.

---

### Step 4 — Get a free HuggingFace API token

1. Go to [huggingface.co](https://huggingface.co) → Sign up (free)
2. Go to **Settings → Access Tokens**
3. Click **New token** → Role: `Read` → Copy the token

---

### Step 5 — Configure environment variables

```bash
cp .env.example .env        # Mac / Linux / Git Bash
copy .env.example .env      # Windows PowerShell
```

Open `.env` and fill in:

```env
# HuggingFace token (free — huggingface.co/settings/tokens)
HF_API_TOKEN=hf_...

# LinkedIn credentials
LINKEDIN_EMAIL=your@email.com
LINKEDIN_PASSWORD=your_password

# Optional — LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=linkedin-job-agent
```

> ⚠️ Never commit `.env` to version control. Add it to `.gitignore`.

---

### Step 6 — Add your resume PDFs

```
data/resumes/
├── resume_ai_engineer.pdf    ← AI / ML focused resume
├── resume_backend.pdf        ← Backend focused resume
└── resume_general.pdf        ← General purpose resume
```

Don't have 3 separate PDFs yet? Copy one to all three names:

```powershell
# Windows PowerShell
Copy-Item "C:\Users\You\my_resume.pdf" "data\resumes\resume_ai_engineer.pdf"
Copy-Item "C:\Users\You\my_resume.pdf" "data\resumes\resume_backend.pdf"
Copy-Item "C:\Users\You\my_resume.pdf" "data\resumes\resume_general.pdf"
```

```bash
# Mac / Linux / Git Bash
cp ~/my_resume.pdf data/resumes/resume_ai_engineer.pdf
cp ~/my_resume.pdf data/resumes/resume_backend.pdf
cp ~/my_resume.pdf data/resumes/resume_general.pdf
```

---

### Step 7 — Build the FAISS indices

```bash
python main.py --build-index
```

Expected output:
```
[Loader]  resume 'resume_ai_engineer.pdf' → 2 pages
[Chunker] 'resume_ai_engineer.pdf' → 8 resume chunks
[Builder] Embedding 24 chunks for 'resume_index' ...   ← runs locally, no API call
[Builder] Saved 'resume_index'       (24 vectors)
[Builder] Saved 'cover_letter_index' (3 vectors)
✅  Both FAISS indices built and saved successfully.
```

---

## 💻 Usage

```bash
# Apply via LinkedIn job URL
python main.py --url "https://www.linkedin.com/jobs/view/1234567890"

# Apply via pasted job description
python main.py --jd "We are looking for an AI Engineer with Python, LangChain..."

# Apply via saved job description file
python main.py --jd-file path/to/job_description.txt

# Dry run — full pipeline, no browser submission
python main.py --url "..." --no-submit

# Save output to JSON
python main.py --jd-file job.txt --no-submit --output result.json
```

---

## 🔄 LangGraph Pipeline — Node by Node

| # | Node | What it does |
|---|---|---|
| 1 | `parse_job_description` | HF LLM converts raw JD text → structured JSON |
| 2 | `retrieve_documents` | Generates FAISS queries, MMR search, cross-encoder rerank |
| — | `fallback_retrieve` | Triggered if primary retrieval returns nothing |
| 3 | `tailor_resume` | HF LLM rewrites resume sections to match JD keywords |
| 4 | `generate_cover_letter` | HF LLM generates 250–400 word personalised cover letter |
| 5 | `validate_output` | HF LLM checks for hallucinations, alignment, grammar |
| 6 | `submit_application` | Playwright / Selenium fills and submits Easy Apply form |

### Conditional edges

```
retrieve_documents  ── (no chunks)        ──► fallback_retrieve ──► tailor_resume
validate_output     ── (FAIL, retry < 2)  ──► tailor_resume
validate_output     ── (PASS or exhausted)──► submit_application
```

---

## ⚙️ Configuration Reference

### `config/model_config.yaml`
```yaml
# Embedding — runs locally, no API key needed
embedding_model: sentence-transformers/all-MiniLM-L6-v2
embedding_dimension: 384

# LLM — HuggingFace Inference API (free tier)
llm_model: mistralai/Mistral-7B-Instruct-v0.3
temperature: 0.2
max_tokens: 1500
```

**Alternative free LLMs** — swap `llm_model` value:
```yaml
llm_model: HuggingFaceH4/zephyr-7b-beta          # good quality, no approval needed
llm_model: meta-llama/Meta-Llama-3-8B-Instruct   # best quality, needs HF approval
llm_model: tiiuae/falcon-7b-instruct              # lightweight
```

### `config/retriever_config.yaml`
```yaml
search_type: mmr
k: 6              # Chunks returned per query
fetch_k: 20       # Candidate pool before MMR filtering
lambda_mult: 0.5  # 0.0 = max diversity  ·  1.0 = max relevance
score_threshold: 0.75
```

---

## 📄 Chunking Strategy

### Resume — Semantic Section Chunking

| Section | Chunks created |
|---|---|
| Summary / Objective / Profile | 1 chunk |
| Skills / Technical Skills | 1 chunk |
| Work Experience | 1 chunk per role |
| Projects | 1 chunk per project |
| Education | 1 chunk |
| Certifications | 1 chunk |

- Chunk size: **300–600 tokens**
- Overlap: **50 tokens**
- Metadata: `role_type`, `industry`, `experience_years`, `skills`, `document_type="resume"`

### Cover Letter — Full Template Storage
- Stored whole — no splitting unless > 800 tokens
- Metadata: `target_role`, `tone`, `seniority_level`, `document_type="cover_letter"`

---

## 📝 Log Format

Every application is appended to `logs/applications.jsonl`:

```json
{
  "timestamp": "2025-06-01T10:23:45",
  "job_title": "AI Engineer",
  "company": "Acme Corp",
  "status": "submitted",
  "ats_match_pct": 87.5,
  "retrieval_score": 0.92,
  "validation_status": "PASS",
  "keyword_coverage": ["Python", "LangChain", "RAG"],
  "missing_keywords": ["Kubernetes"],
  "validation_attempts": 1
}
```

---

## 🔒 Security

- `HF_API_TOKEN` and LinkedIn credentials loaded from `.env` only — never hardcoded
- Credentials are never written to logs or output files
- 30–90 second random delay between consecutive applications (rate limiting)
- Add `.env` to `.gitignore`

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `HF_API_TOKEN not set` | Add token to `rag/.env` — get free token at huggingface.co |
| `Index not found` | Run `python main.py --build-index` first |
| `No resume chunks retrieved` | Confirm PDFs are in `data/resumes/` and rebuild index |
| Model download slow | First run downloads ~90 MB embedding model — wait for it |
| HF Inference API rate limit | Free tier has limits — wait a minute and retry |
| Playwright not found | Run `playwright install chromium` |
| PowerShell `mkdir -p` error | Use separate `mkdir folder` per directory |
| JSON parse error from LLM | Raise `max_tokens` in `model_config.yaml` |
| LinkedIn scraping blocked | Use `--jd` or `--jd-file` instead of `--url` |

---

## 🔮 Roadmap

- [ ] Skill gap analyser
- [ ] Job filtering agent — skip poor-match postings automatically
- [ ] Rejection learning loop
- [ ] Switch to fully local LLM via Ollama (no internet needed at all)
- [ ] Encrypted resume storage at rest

---

## 📦 Dependencies

```
# Core RAG / Orchestration
langchain  langchain-community  langgraph

# HuggingFace (LLM + Embeddings — free)
huggingface-hub  sentence-transformers  transformers

# Vector Store
faiss-cpu

# Document Loading
pypdf  unstructured

# Automation
playwright  selenium  webdriver-manager

# PDF Export
fpdf2

# Config / Env
pyyaml  python-dotenv

# Observability (optional)
langsmith
```

---

## 👤 Author

**Shanmugapriya M**
Built with LangChain · LangGraph · FAISS · HuggingFace · Playwright
