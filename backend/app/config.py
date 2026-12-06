"""Centralized compliance constants and runtime configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Literal, Tuple
from urllib.parse import urlparse

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: c:\Mutual Fund FAQ assistant
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Immutable compliance constants
DISCLAIMER_TEXT: str = "Facts-only. No investment advice."
MAX_RESPONSE_SENTENCES: int = 3

WELCOME_MESSAGE: str = (
    "Welcome to the Mutual Fund FAQ Assistant. Ask factual, verifiable questions "
    "about supported HDFC Mutual Fund and Quantum Mutual Fund Direct Growth schemes, "
    "or how to download mutual fund statements and capital gains reports."
)

STARTER_QUESTIONS: Tuple[str, str, str] = (
    "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
    "What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
    "How can I download my mutual fund statement or capital gains report?",
)

# Strict domain allowlist: official AMC, AMFI, SEBI, RTA/CAS, and reference Groww product context only
ALLOWED_DOMAINS: FrozenSet[str] = frozenset(
    {
        "hdfcfund.com",
        "www.hdfcfund.com",
        "quantumamc.com",
        "www.quantumamc.com",
        "amfiindia.com",
        "www.amfiindia.com",
        "sebi.gov.in",
        "www.sebi.gov.in",
        "investor.sebi.gov.in",
        "mfcentral.com",
        "www.mfcentral.com",
        "groww.in",
        "www.groww.in",
    }
)

OFFICIAL_AMC_DOMAINS: FrozenSet[str] = frozenset(
    {
        "hdfcfund.com",
        "www.hdfcfund.com",
        "quantumamc.com",
        "www.quantumamc.com",
    }
)

REGULATORY_DOMAINS: FrozenSet[str] = frozenset(
    {
        "amfiindia.com",
        "www.amfiindia.com",
        "sebi.gov.in",
        "www.sebi.gov.in",
        "investor.sebi.gov.in",
    }
)

SUPPORTED_AMCS: FrozenSet[str] = frozenset(
    {
        "HDFC Mutual Fund",
        "Quantum Mutual Fund",
    }
)

REQUIRED_FAQ_CATEGORIES: Tuple[str, ...] = (
    "expense_ratio",
    "exit_load",
    "min_sip",
    "lock_in_period",
    "riskometer",
    "benchmark_index",
)

# Embedding constants for BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSION: int = 384
EMBEDDING_MAX_SEQ_LENGTH: int = 512
BGE_QUERY_INSTRUCTION_PREFIX: str = (
    "Represent this sentence for searching relevant passages: "
)


def is_url_allowed(url: str) -> bool:
    """Return True if the URL uses HTTPS and belongs to ALLOWED_DOMAINS."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in ALLOWED_DOMAINS


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    llm_provider: Literal["groq", "openai", "gemini"] = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_api_key: str = ""
    openai_api_key: str = ""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    embedding_normalize: bool = True
    chroma_collection_name: str = "mf_faq_chunks"
    chroma_distance_metric: Literal["cosine"] = "cosine"

    sources_manifest_path: Path = Field(
        default=PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json"
    )
    processed_chunks_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    )
    chroma_persist_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma_db")
    sqlite_db_path: Path = Field(default=PROJECT_ROOT / "data" / "threads.sqlite3")

    api_host: str = "127.0.0.1"
    # Railway injects PORT; local/dev may use API_PORT.
    api_port: int = Field(
        default=8000,
        validation_alias=AliasChoices("API_PORT", "PORT"),
    )
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
