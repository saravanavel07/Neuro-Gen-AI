"""Centralized application settings and filesystem paths for neuro.gen."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback when python-dotenv is absent
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

_EPHEMERAL_API_SECRET = secrets.token_hex(32)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration loaded from environment variables."""

    app_name: str = "neuro.gen"
    app_subtitle: str = "Neuro-Symbolic Intelligence Platform"
    version: str = "1.0.0"
    environment: str = field(
        default_factory=lambda: os.getenv("NEUROGEN_ENV", "development")
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("NEUROGEN_LOG_LEVEL", "INFO").upper()
    )

    base_dir: Path = BASE_DIR
    datasets_dir: Path = BASE_DIR / "datasets"
    saved_models_dir: Path = BASE_DIR / "saved_models"
    assets_dir: Path = BASE_DIR / "assets"

    db_path: Path = field(default_factory=lambda: _resolve_db_path())
    api_secret: str = field(
        default_factory=lambda: os.getenv("NEUROGEN_API_SECRET") or _EPHEMERAL_API_SECRET
    )
    api_host: str = field(
        default_factory=lambda: os.getenv("NEUROGEN_API_HOST", "127.0.0.1")
    )
    api_port: int = field(
        default_factory=lambda: int(os.getenv("NEUROGEN_API_PORT", "8000"))
    )
    api_base_url: str = field(
        default_factory=lambda: os.getenv("NEUROGEN_API_BASE_URL", "http://127.0.0.1:8000")
    )
    allowed_origins: list[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "NEUROGEN_ALLOWED_ORIGINS",
                "http://localhost:8501,http://127.0.0.1:8501",
            ).split(",")
            if origin.strip()
        ]
    )


def _resolve_db_path() -> Path:
    raw = os.getenv("NEUROGEN_DB_PATH", "database/neurogen.db")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def safe_resolve_in_dir(base_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly inside base_dir to prevent path traversal."""
    clean_name = Path(filename).name
    if not clean_name or clean_name in {".", ".."}:
        raise ValueError("Invalid filename supplied.")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / clean_name).resolve()
    if resolved_target.parent != resolved_base:
        raise ValueError("Resolved path escapes the allowed directory.")
    return resolved_target


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured scientific logging for neuro.gen."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("neurogen")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance and ensure required directories exist."""
    settings = Settings()
    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    settings.saved_models_dir.mkdir(parents=True, exist_ok=True)
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
