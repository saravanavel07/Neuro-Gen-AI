"""Secure API key generation, HMAC hashing, and FastAPI bearer authentication."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any, Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from config.settings import get_settings
from database.db import DatabaseManager, get_db

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def hash_api_key(raw_key: str) -> str:
    """Compute an HMAC-SHA256 digest of a raw API key using the server secret."""
    secret = get_settings().api_secret.encode("utf-8")
    return hmac.new(secret, raw_key.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_api_key(key_name: str, role: str = "api_client", db: Optional[DatabaseManager] = None) -> dict[str, Any]:
    """
    Generate a new cryptographically secure API key using Python's secrets module.
    Returns the plaintext key once; only the HMAC hash is persisted in SQLite.
    """
    db_mgr = db or get_db()
    raw_token = secrets.token_urlsafe(32)
    full_key = f"ng_live_{raw_token}"
    key_prefix = full_key[:14] + "..."
    key_hash = hash_api_key(full_key)
    key_id = db_mgr.create_api_key_record(
        key_name=key_name,
        key_prefix=key_prefix,
        key_hash=key_hash,
        role=role,
    )
    return {
        "id": key_id,
        "key_name": key_name,
        "key_prefix": key_prefix,
        "api_key": full_key,
        "role": role,
    }


def verify_raw_api_key(raw_key: str, db: Optional[DatabaseManager] = None) -> Optional[dict[str, Any]]:
    """Verify an API key against SQLite using constant-time comparison."""
    if not raw_key or not raw_key.startswith("ng_live_"):
        return None
    db_mgr = db or get_db()
    candidate_hash = hash_api_key(raw_key.strip())
    record = db_mgr.get_active_api_key_by_hash(candidate_hash)
    if record is None:
        return None
    if not hmac.compare_digest(record["key_hash"], candidate_hash):
        return None
    db_mgr.touch_api_key_usage(int(record["id"]))
    return record


async def require_api_key(
    x_api_key: Optional[str] = Security(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> dict[str, Any]:
    """FastAPI dependency enforcing API key authentication via X-API-Key or Bearer token."""
    raw = x_api_key or (bearer.credentials if bearer else None)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API credentials. Provide X-API-Key or Authorization: Bearer <key>.",
        )
    record = verify_raw_api_key(raw)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or revoked API key.",
        )
    return record
