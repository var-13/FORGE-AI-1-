"""Security utilities for file uploads, path traversal protection, and secret masking."""

from __future__ import annotations

import re
from pathlib import Path

from forgeai.core.exceptions import ForgeAIError

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".csv", ".txt", ".md", ".docx"}
MAX_UPLOAD_FILE_BYTES = 15 * 1024 * 1024  # 15 MB per file
MAX_PROJECT_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB per project

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SECRET_PATTERNS = (
    re.compile(r"(sk-[a-zA-Z0-9\-_]{8,})"),
    re.compile(r"(Bearer\s+[a-zA-Z0-9._\-]{8,})", re.IGNORECASE),
)


class UploadValidationError(ForgeAIError):
    """Raised when an uploaded file fails extension, size, or path safety checks."""


def sanitize_filename(raw_name: str) -> str:
    """Sanitize a client-supplied filename and validate its extension."""
    base = Path(raw_name or "").name.strip()
    if not base or base in {".", ".."}:
        raise UploadValidationError("Invalid empty or relative filename.")
    cleaned = _SAFE_NAME_RE.sub("_", base).lstrip(".")
    if not cleaned:
        raise UploadValidationError("Filename contains no safe characters.")
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}"
        )
    return cleaned


def resolve_safe_path(base_dir: Path, relative_name: str) -> Path:
    """Resolve a path strictly inside base_dir, blocking traversal."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / relative_name).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise UploadValidationError("Path traversal attempt blocked.")
    return target


def mask_secret(secret: str | None) -> str:
    """Return a masked representation of an API key without exposing the secret."""
    if not secret:
        return ""
    s = secret.strip()
    if len(s) <= 8:
        return "••••••••"
    return f"{s[:4]}••••{s[-4:]}"


def sanitize_log_text(text: str, extra_secrets: list[str] | None = None) -> str:
    """Strip any secret-looking tokens or configured keys from user-visible logs."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    for sec in extra_secrets or []:
        if sec and len(sec) >= 6:
            cleaned = cleaned.replace(sec, "[REDACTED]")
    return cleaned
