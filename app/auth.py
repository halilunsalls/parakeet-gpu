from __future__ import annotations

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(
    api_key: str | None = Security(_api_key_header),
) -> str:
    """FastAPI dependency that enforces API-key authentication.

    Behaviour:
    - If ``AUTH_ENABLED=false`` → always passes through.
    - If no keys are configured → passes through (misconfiguration warning
      should appear in startup log).
    - Otherwise, the ``X-API-Key`` header must match one of ``API_KEYS``.
    """
    if not settings.auth_enabled:
        return "auth-disabled"

    if not settings.api_keys:
        return "no-keys-configured"

    if not api_key or api_key not in settings.api_keys:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return api_key
