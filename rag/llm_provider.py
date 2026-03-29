"""
generation/llm_provider.py
───────────────────────────
Factory that returns a LangChain-compatible LLM based on model_config.yaml.

Supported FREE backends:
  huggingface_api  → HuggingFace Inference API (free tier, needs HF_TOKEN)
  llamacpp         → Local GGUF model via llama-cpp-python (fully offline)
  ollama           → Local Ollama server (ollama run mistral)

Switch backends by editing config/model_config.yaml  llm_provider field.
"""

import os
import yaml
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CFG      = yaml.safe_load((BASE_DIR / "config" / "model_config.yaml").read_text())


def get_llm():
    """Return a LangChain LLM based on llm_provider setting in model_config.yaml."""
    provider = CFG.get("llm_provider", "huggingface_api")
    model    = CFG.get("llm_model", "mistralai/Mistral-7B-Instruct-v0.3")
    temp     = float(CFG.get("temperature", 0.2))
    max_tok  = int(CFG.get("max_new_tokens", 1500))

    # ── Option A: HuggingFace Inference API (FREE tier) ────────────────────
    if provider == "huggingface_api":
        try:
            from langchain_huggingface import HuggingFaceEndpoint
            hf_token = os.environ.get("HF_TOKEN", "")
            if not hf_token:
                print("[LLM] WARN: HF_TOKEN not set. Set it in .env for HF Inference API.")
            llm = HuggingFaceEndpoint(
                repo_id=model,
                huggingfacehub_api_token=hf_token,
                temperature=temp,
                max_new_tokens=max_tok,
                task="conversational",
            )
            print(f"[LLM] Using HuggingFace Inference API: {model}")
            return llm
        except ImportError:
            print("[LLM] langchain_huggingface not installed. pip install langchain-huggingface")
            raise

    # ── Option B: Local GGUF via llama-cpp-python (fully offline) ─────────
    elif provider == "llamacpp":
        try:
            from langchain_community.llms import LlamaCpp
            model_path = str(BASE_DIR / model)
            if not Path(model_path).exists():
                raise FileNotFoundError(
                    f"GGUF model not found at {model_path}\n"
                    "Download from: https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
                )
            llm = LlamaCpp(
                model_path=model_path,
                temperature=temp,
                max_tokens=max_tok,
                n_ctx=4096,
                n_threads=os.cpu_count(),
                verbose=False,
            )
            print(f"[LLM] Using LlamaCpp (local GGUF): {model}")
            return llm
        except ImportError:
            print("[LLM] llama-cpp-python not installed. pip install llama-cpp-python")
            raise

    # ── Option C: Ollama local server ──────────────────────────────────────
    elif provider == "ollama":
        try:
            from langchain_ollama import OllamaLLM
            llm = OllamaLLM(
                model=model,
                temperature=temp,
                num_predict=max_tok,
            )
            print(f"[LLM] Using Ollama local server: {model}")
            return llm
        except ImportError:
            print("[LLM] langchain_ollama not installed. pip install langchain-ollama")
            raise

    else:
        raise ValueError(
            f"Unknown llm_provider '{provider}'. "
            "Choose: huggingface_api | llamacpp | ollama"
        )
