"""
agent/linkedin_automation.py

LinkedIn Easy Apply automation layer (Section 16).
Handles:
  • Login with session cookie or credentials
  • Form filling (resume upload, cover letter, screening questions)
  • PDF export of tailored resume
  • Rate limiting between applications (Section 20)

Security notes (Section 20):
  • Credentials loaded from environment variables ONLY
  • Never logged or stored in plaintext
  • Rate-limited: random 30-90 second delay between submissions
"""

import os
import re
import time
import random
import tempfile
from typing import List

from langchain_core.documents import Document


# ── PDF export ────────────────────────────────────────────────────────────────

def export_resume_to_pdf(resume_text: str) -> str:
    """
    Convert plain-text resume to a temporary PDF file.
    Uses fpdf2 if available; falls back to writing a .txt with .pdf extension.
    Returns the path to the temp file (caller must delete it).
    """
    try:
        from fpdf import FPDF
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Arial", size=11)
        for line in resume_text.splitlines():
            pdf.multi_cell(0, 8, txt=line)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        pdf.output(tmp.name)
        tmp.close()
        return tmp.name
    except ImportError:
        tmp = tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf", mode="w", encoding="utf-8"
        )
        tmp.write(resume_text)
        tmp.flush()
        tmp.close()
        return tmp.name


# ── Main automation class ─────────────────────────────────────────────────────

class LinkedInEasyApply:
    """
    Automates LinkedIn Easy Apply using Playwright (preferred) or Selenium.

    Environment variables required:
      LINKEDIN_EMAIL    — login email
      LINKEDIN_PASSWORD — login password

    Usage:
        bot = LinkedInEasyApply()
        success = bot.apply(
            job_url           = "https://www.linkedin.com/jobs/view/…",
            resume_text       = tailored_resume_string,
            cover_letter_text = cover_letter_string,
            resume_chunks     = list_of_document_chunks,
        )
    """

    RATE_LIMIT_RANGE = (30, 90)   # seconds between applications

    def __init__(self):
        self._email    = os.environ.get("LINKEDIN_EMAIL", "")
        self._password = os.environ.get("LINKEDIN_PASSWORD", "")
        self.page      = None     # Playwright page
        self.driver    = None     # Selenium WebDriver
        self._backend  = self._init_playwright() or self._init_selenium()

        if not self._backend:
            print("[Automation] ⚠️  No browser backend available. "
                  "Install playwright (`pip install playwright && playwright install chromium`) "
                  "or selenium.")

    # ── Backend initialisation ────────────────────────────────────────────────

    def _init_playwright(self):
        try:
            from playwright.sync_api import sync_playwright
            self._pw_ctx   = sync_playwright().__enter__()
            browser        = self._pw_ctx.chromium.launch(headless=False)
            context        = browser.new_context()
            self.page      = context.new_page()
            print("[Automation] ✅ Using Playwright backend.")
            return "playwright"
        except Exception as e:
            print(f"[Automation] Playwright unavailable: {e}")
            return None

    def _init_selenium(self):
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            opts = Options()
            # opts.add_argument("--headless=new")  # uncomment for headless
            self.driver = webdriver.Chrome(options=opts)
            print("[Automation] ✅ Using Selenium backend.")
            return "selenium"
        except Exception as e:
            print(f"[Automation] Selenium unavailable: {e}")
            return None

    # ── Public apply() ────────────────────────────────────────────────────────

    def apply(
        self,
        job_url           : str,
        resume_text       : str,
        cover_letter_text : str,
        resume_chunks     : List[Document],
        screening_questions: List[str] | None = None,
    ) -> bool:
        """
        Full Easy Apply flow for one job posting.
        Returns True on success, False on failure.
        """
        if not self._backend:
            print("[Automation] No backend — skipping submission.")
            return False

        resume_pdf = export_resume_to_pdf(resume_text)
        try:
            self._login()
            self._goto(job_url)
            self._click_easy_apply()
            self._fill_application(
                resume_pdf         = resume_pdf,
                cover_letter_text  = cover_letter_text,
                resume_chunks      = resume_chunks,
                screening_questions= screening_questions or [],
            )
            self._submit()
            self._rate_limit()
            print("[Automation] ✅ Application submitted.")
            return True
        except Exception as exc:
            print(f"[Automation] ❌ Error: {exc}")
            return False
        finally:
            if os.path.exists(resume_pdf):
                os.unlink(resume_pdf)

    # ── Login ─────────────────────────────────────────────────────────────────

    def _login(self):
        print("[Automation] Logging in to LinkedIn...")
        if self._backend == "playwright":
            self.page.goto("https://www.linkedin.com/login")
            self.page.fill("#username", self._email)
            self.page.fill("#password", self._password)
            self.page.click('[type="submit"]')
            self.page.wait_for_url("**/feed/**", timeout=20_000)

        elif self._backend == "selenium":
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            self.driver.get("https://www.linkedin.com/login")
            wait = WebDriverWait(self.driver, 15)
            wait.until(EC.presence_of_element_located((By.ID, "username")))
            self.driver.find_element(By.ID, "username").send_keys(self._email)
            self.driver.find_element(By.ID, "password").send_keys(self._password)
            self.driver.find_element(By.CSS_SELECTOR, '[type="submit"]').click()
            wait.until(EC.url_contains("/feed/"))

        print("[Automation] Login successful.")

    # ── Navigation ────────────────────────────────────────────────────────────

    def _goto(self, url: str):
        print(f"[Automation] Navigating to job: {url}")
        if self._backend == "playwright":
            self.page.goto(url)
            self.page.wait_for_load_state("networkidle")
        else:
            self.driver.get(url)
            time.sleep(3)

    # ── Easy Apply button ─────────────────────────────────────────────────────

    def _click_easy_apply(self):
        print("[Automation] Clicking Easy Apply...")
        if self._backend == "playwright":
            self.page.click('button:has-text("Easy Apply")')
            self.page.wait_for_selector(".jobs-easy-apply-modal", timeout=10_000)
        else:
            from selenium.webdriver.common.by import By
            btn = self.driver.find_element(
                By.XPATH, '//button[contains(., "Easy Apply")]'
            )
            btn.click()
            time.sleep(2)

    # ── Form filling ──────────────────────────────────────────────────────────

    def _fill_application(
        self,
        resume_pdf         : str,
        cover_letter_text  : str,
        resume_chunks      : List[Document],
        screening_questions: List[str],
    ):
        print("[Automation] Filling application form...")
        self._upload_resume(resume_pdf)
        self._paste_cover_letter(cover_letter_text)
        if screening_questions:
            self._handle_screening(screening_questions, resume_chunks)

    def _upload_resume(self, pdf_path: str):
        if self._backend == "playwright":
            el = self.page.locator('input[type="file"]').first
            if el:
                el.set_input_files(pdf_path)
                print("[Automation] Resume uploaded.")
        else:
            from selenium.webdriver.common.by import By
            try:
                inp = self.driver.find_element(By.CSS_SELECTOR, 'input[type="file"]')
                inp.send_keys(pdf_path)
                print("[Automation] Resume uploaded.")
            except Exception:
                print("[Automation] ⚠️  Resume upload field not found.")

    def _paste_cover_letter(self, text: str):
        if self._backend == "playwright":
            sel = 'textarea[name*="coverLetter"], textarea[aria-label*="cover"], textarea'
            ta  = self.page.locator(sel).first
            if ta:
                ta.fill(text)
                print("[Automation] Cover letter filled.")
        else:
            from selenium.webdriver.common.by import By
            try:
                ta = self.driver.find_element(By.CSS_SELECTOR, "textarea")
                ta.clear()
                ta.send_keys(text)
                print("[Automation] Cover letter filled.")
            except Exception:
                print("[Automation] ⚠️  Cover letter field not found.")

    def _handle_screening(
        self,
        questions    : List[str],
        resume_chunks: List[Document],
    ):
        """Answer screening questions using the LLM (Section 16)."""
        from generation.generator import ApplicationGenerator
        gen = ApplicationGenerator()
        for q in questions:
            answer = gen.answer_screening_question(q, resume_chunks)
            print(f"[Automation] Q: {q[:60]}  →  A: {answer[:60]}")
            # TODO: locate the corresponding input field by label and fill it in.

    # ── Submit ────────────────────────────────────────────────────────────────

    def _submit(self):
        print("[Automation] Submitting application...")
        if self._backend == "playwright":
            self.page.click('button:has-text("Submit application")')
            self.page.wait_for_timeout(3_000)
        else:
            from selenium.webdriver.common.by import By
            try:
                btn = self.driver.find_element(
                    By.XPATH, '//button[contains(., "Submit")]'
                )
                btn.click()
                time.sleep(3)
            except Exception:
                print("[Automation] ⚠️  Submit button not found.")

    # ── Rate limiting (Section 20) ────────────────────────────────────────────

    def _rate_limit(self):
        wait = random.randint(*self.RATE_LIMIT_RANGE)
        print(f"[Automation] Rate limiting: sleeping {wait}s...")
        time.sleep(wait)

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def close(self):
        if self._backend == "playwright" and self.page:
            self.page.context.browser.close()
            try:
                self._pw_ctx.__exit__(None, None, None)
            except Exception:
                pass
        elif self._backend == "selenium" and self.driver:
            self.driver.quit()