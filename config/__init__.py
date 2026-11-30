"""Configuration package for neuro.gen."""

from __future__ import annotations

from typing import Any

__all__ = ["Settings", "get_settings", "PALETTE", "inject_global_theme"]


def __getattr__(name: str) -> Any:
    if name in {"Settings", "get_settings"}:
        from config import settings

        return getattr(settings, name)
    if name in {"PALETTE", "inject_global_theme"}:
        from config import theme

        return getattr(theme, name)
    raise AttributeError(f"module 'config' has no attribute {name!r}")
