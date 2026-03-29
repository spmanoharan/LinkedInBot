"""
main.py  —  LinkedIn Auto Job Application Agent
================================================

Usage
-----
# Step 1 — Build FAISS indices (run once after adding resumes)
python main.py --build-index

# Step 2 — Run the agent
python main.py --url  "https://www.linkedin.com/jobs/view/1234567890"
python main.py --jd   "We are looking for an AI Engineer with Python …"
python main.py --jd-file  path/to/job_description.txt

# Optional flags
--no-submit      Run full pipeline but skip actual LinkedIn submission (dry run)
--output FILE    Save tailored resume + cover letter to a JSON file

Environment variables (set in .env or shell):
  HF_API_TOKEN        — required (free token from huggingface.co/settings/tokens)
  LINKEDIN_EMAIL      — required for --url / submission
  LINKEDIN_PASSWORD   — required for --url / submission
  LANGCHAIN_API_KEY   — optional, for LangSmith tracing
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (rag/.env)
load_dotenv(Path(__file__).resolve().parent / ".env")


# ── Environment check ─────────────────────────────────────────────────────────

def _check_env():
    if not os.environ.get("HF_API_TOKEN"):
        print("❌  HF_API_TOKEN is not set.\n"
              "    Get a free token at https://huggingface.co/settings/tokens\n"
              "    Then add it to rag/.env as:  HF_API_TOKEN=hf_...")
        sys.exit(1)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="LinkedIn Auto Job Application Agent (RAG-powered)"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--build-index", action="store_true",
                     help="Ingest resumes + cover letters and build FAISS indices")
    src.add_argument("--url",     type=str,
                     help="LinkedIn job posting URL to scrape and apply to")
    src.add_argument("--jd",      type=str,
                     help="Raw job description text (inline string)")
    src.add_argument("--jd-file", type=str,
                     help="Path to a .txt file containing the job description")

    p.add_argument("--no-submit", action="store_true",
                   help="Dry run — skip actual LinkedIn submission")
    p.add_argument("--output",    type=str, default=None,
                   help="Save output JSON to this file path")
    return p.parse_args()


# ── Build index mode ──────────────────────────────────────────────────────────

def _run_build_index():
    print("=" * 60)
    print("🔨  Building FAISS Indices")
    print("=" * 60)
    from ingestion.build_index import build_all_indices
    build_all_indices()
    print("\n✅  Indices ready. Run the agent with --url or --jd.")


# ── Agent run mode ────────────────────────────────────────────────────────────

def _initial_state(raw_jd: str, job_url: str) -> dict:
    return {
        "raw_job_description" : raw_jd,
        "linkedin_job_url"    : job_url,
        "job_description"     : {},
        "retrieval_queries"   : {},
        "resume_chunks"       : [],
        "cover_letter_chunks" : [],
        "tailored_resume"     : "",
        "tailored_cover_letter": "",
        "keyword_coverage"    : [],
        "missing_keywords"    : [],
        "validation_result"   : {},
        "validation_attempts" : 0,
        "screening_answers"   : {},
        "application_status"  : "pending",
        "ats_match_percentage": 0.0,
        "retrieval_score"     : 0.0,
        "error_message"       : None,
    }


def _patch_submit_for_dry_run():
    """Replace submit_application node with a no-op for dry runs."""
    import agent.nodes as _nodes
    import json, datetime, pathlib

    def _dry_submit(state):
        print("\n[Node 6] submit_application  ── DRY RUN (no actual submission) ──")
        rec = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "job_title": state["job_description"].get("title"),
            "company"  : state["job_description"].get("company"),
            "status"   : "dry_run",
        }
        log = pathlib.Path("logs/applications.jsonl")
        log.parent.mkdir(exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return {"application_status": "dry_run"}

    _nodes.submit_application = _dry_submit


def _scrape_jd(url: str) -> str:
    """Scrape job description from a LinkedIn URL using Playwright/Selenium."""
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page    = browser.new_page()
            page.goto(url)
            page.wait_for_load_state("networkidle")
            try:
                page.click('button:has-text("See more")', timeout=3000)
            except Exception:
                pass
            for sel in [".jobs-description__content", ".job-view-layout", "article"]:
                el = page.query_selector(sel)
                if el:
                    text = el.inner_text().strip()
                    if len(text) > 100:
                        browser.close()
                        return text
            text = page.inner_text("body")
            browser.close()
            return text
    except Exception:
        pass

    try:
        from selenium import webdriver
        from selenium.webdriver.common.by import By
        from selenium.webdriver.chrome.options import Options
        opts = Options()
        opts.add_argument("--headless=new")
        driver = webdriver.Chrome(options=opts)
        driver.get(url)
        import time; time.sleep(4)
        for sel in [".jobs-description__content", ".job-view-layout"]:
            try:
                el   = driver.find_element(By.CSS_SELECTOR, sel)
                text = el.text.strip()
                if len(text) > 100:
                    driver.quit()
                    return text
            except Exception:
                continue
        text = driver.find_element(By.TAG_NAME, "body").text
        driver.quit()
        return text
    except Exception as e:
        print(f"[Scraper] ❌ Could not scrape URL: {e}")
        return ""


def _run_agent(raw_jd: str, job_url: str, no_submit: bool, output_path: str | None):
    print("=" * 60)
    print("🤖  LinkedIn Job Application Agent")
    print("=" * 60)

    if no_submit:
        _patch_submit_for_dry_run()

    from agent.graph import get_compiled_graph
    app   = get_compiled_graph()
    draw_graph = app.get_graph()
    print("\n=== Mermaid graph ===\n")
    print(draw_graph.draw_mermaid())
    state = app.invoke(_initial_state(raw_jd, job_url))

    _print_summary(state)
    if output_path:
        _save_output(state, output_path)
    return state


def _print_summary(state: dict):
    jd  = state.get("job_description", {})
    val = state.get("validation_result", {})
    print("\n" + "=" * 60)
    print("📋  APPLICATION SUMMARY")
    print("=" * 60)
    print(f"  Role          : {jd.get('title')} @ {jd.get('company')}")
    print(f"  Status        : {state.get('application_status')}")
    print(f"  ATS Match     : {state.get('ats_match_percentage')}%")
    print(f"  Retrieval     : {state.get('retrieval_score', 0):.2f}")
    print(f"  Validation    : {val.get('status', 'N/A')}")
    if val.get("issues"):
        print(f"  Issues        : {', '.join(val['issues'])}")
    print(f"  KW Matched    : {len(state.get('keyword_coverage', []))}")
    print(f"  KW Missing    : {len(state.get('missing_keywords', []))}")
    if state.get("error_message"):
        print(f"  Error         : {state['error_message']}")
    print("=" * 60)

    resume_preview = state.get("tailored_resume", "")[:500]
    cover_preview  = state.get("tailored_cover_letter", "")[:400]
    if resume_preview:
        print(f"\n📄  TAILORED RESUME (preview):\n{resume_preview}…\n")
    if cover_preview:
        print(f"✉️   COVER LETTER (preview):\n{cover_preview}…\n")


def _save_output(state: dict, path: str):
    output = {
        "job"                 : state.get("job_description"),
        "tailored_resume"     : state.get("tailored_resume"),
        "cover_letter"        : state.get("tailored_cover_letter"),
        "keyword_coverage"    : state.get("keyword_coverage"),
        "missing_keywords"    : state.get("missing_keywords"),
        "ats_match_percentage": state.get("ats_match_percentage"),
        "validation"          : state.get("validation_result"),
        "status"              : state.get("application_status"),
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n💾  Output saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    _check_env()
    args = _parse_args()

    if args.build_index:
        _run_build_index()
        return

    # Resolve raw JD text
    raw_jd  = ""
    job_url = ""

    if args.url:
        job_url = args.url
        print(f"[Main] Scraping job description from: {job_url}")
        raw_jd = _scrape_jd(job_url)
        if not raw_jd:
            print("❌  Could not scrape the job description.\n"
                  "    Try --jd 'paste text here' or --jd-file path/to/jd.txt")
            sys.exit(1)

    elif args.jd:
        raw_jd = args.jd.strip()

    elif args.jd_file:
        fp = Path(args.jd_file)
        if not fp.exists():
            print(f"❌  File not found: {args.jd_file}")
            sys.exit(1)
        raw_jd = fp.read_text(encoding="utf-8").strip()
    print("SHANMU calling agent with the following job description:\n")
    print(raw_jd)
    _run_agent(
        raw_jd     = raw_jd,
        job_url    = job_url,
        no_submit  = args.no_submit,
        output_path= args.output,
    )


if __name__ == "__main__":
    main()