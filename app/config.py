"""Settings, read from environment variables or a .env file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# Default "is this relevant at all?" cut-offs, per reranker. Below it, the app refuses without calling the LLM.
DEFAULT_THRESHOLDS = {"lexical": 0.30, "cross-encoder": 0.30, "none": 0.30}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---------- answer generation ----------
    # extractive: offline, no key: quotes the best sentences from the retrieved passages (default; used by tests)
    # gemini    : Gemini via the Gemini API key, or Vertex AI with GOOGLE_GENAI_USE_VERTEXAI=true
    # openai    : OpenAI, or any OpenAI-compatible API via OPENAI_BASE_URL
    # anthropic : Claude via the Anthropic API
    # ollama    : a local model served by Ollama
    llm_provider: Literal["extractive", "gemini", "openai", "anthropic", "ollama"] = "extractive"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    google_genai_use_vertexai: bool = False
    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    max_answer_tokens: int = 1024

    # ---------- OCR for screenshots, photos and scanned PDF pages ----------
    # rapidocr : offline ONNX OCR, installed with pip, no system packages (default)
    # tesseract: the classic engine (needs the tesseract binary)
    # gemini   : Gemini vision transcribes the image (best on messy screenshots)
    # none     : skip images
    ocr_provider: Literal["rapidocr", "tesseract", "gemini", "none"] = "rapidocr"
    gemini_ocr_model: str = "gemini-2.5-flash"
    # rapidocr tuning for small machines: shrink big images to this many pixels on the long side (0 = no limit),
    # CPU threads (0 = all cores) and recognition batch size (0 = default). Smaller values use much less memory.
    ocr_max_side: int = 0
    ocr_threads: int = 0
    ocr_rec_batch: int = 0

    # ---------- embeddings ----------
    embedding_provider: Literal["tfidf", "fastembed", "openai", "gemini"] = "tfidf"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "gemini-embedding-001"

    # ---------- retrieval ----------
    search_mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    reranker: Literal["lexical", "cross-encoder", "none"] = "lexical"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    top_k: int = 4
    candidates: int = 12  # how many fused hits go to the reranker
    rrf_k: int = 60  # reciprocal rank fusion constant
    relevance_threshold: float | None = None
    chunk_size: int = 500
    chunk_overlap: int = 80

    # ---------- memory ----------
    history_turns: int = 6  # turns kept per chat for follow-up questions
    max_notes: int = 200  # long-term notes kept per vault

    # ---------- storage and limits ----------
    data_dir: Path = ROOT / "data"
    allow_uploads: bool = True
    allow_vault_create: bool = True
    max_upload_mb: int = 8
    # Optional shared token for the API (Authorization: Bearer ...). On Cloud Run, prefer IAP with Google sign-in.
    api_token: str | None = None
    # Refuse to start without a real token (or demo mode). The Docker image turns this on.
    require_auth: bool = False
    max_pdf_pages: int = 0  # 0 = no limit
    max_image_megapixels: int = 0  # 0 = no limit

    # ---------- public demo ----------
    # Every visitor gets a private copy of the sample vaults, tied to their browser tab and deleted after
    # DEMO_SESSION_MINUTES. Their questions, notes, uploads and new vaults are never seen by anyone else,
    # and requests are rate limited.
    demo_mode: bool = False
    demo_session_minutes: int = 60
    demo_max_sessions: int = 30
    demo_max_uploads: int = 3
    demo_max_new_vaults: int = 2
    demo_max_notes: int = 20
    demo_asks_per_minute: int = 20
    demo_uploads_per_hour: int = 10

    # The header your proxy puts the visitor's address in, for the demo's per-visitor limits. Empty: use the
    # connection's own address, or Cloudflare's CF-Connecting-IP on Render (which sets RENDER=true).
    client_ip_header: str = ""
    render: bool = False

    # Optional links shown in the sidebar (handy on a hosted demo).
    project_url: str | None = None
    author_name: str | None = None
    author_url: str | None = None

    @field_validator(
        "relevance_threshold", "gemini_api_key", "openai_api_key", "openai_base_url", "anthropic_api_key",
        "google_cloud_project", "api_token", "project_url", "author_name", "author_url", mode="before",
    )
    @classmethod
    def empty_to_none(cls, v):
        return None if v == "" else v

    @property
    def vaults_dir(self) -> Path:
        return self.data_dir / "vaults"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def threshold(self) -> float:
        if self.relevance_threshold is not None:
            return self.relevance_threshold
        return DEFAULT_THRESHOLDS[self.reranker]


@lru_cache
def get_settings() -> Settings:
    return Settings()
