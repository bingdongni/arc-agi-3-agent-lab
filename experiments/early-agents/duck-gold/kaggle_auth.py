"""Fail-closed Kaggle authentication helpers.

Credentials are deliberately read only from the process environment.  This
module never writes or prints the token and rejects historical redaction
placeholders so diagnostic scripts fail before making a network request.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


_REDACTED_MARKERS = ("REDACTED", "REVOKED", "PLACEHOLDER", "CHANGEME")
_WRITE_ENABLE_VARIABLE = "ARC_KAGGLE_ALLOW_WRITE"


def require_kaggle_write(
    operation: str,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Require an explicit per-process opt-in before any Kaggle mutation.

    Authentication alone is intentionally insufficient.  Read-only scripts
    continue to work with a token, while uploads, cancellations, pushes, and
    competition submissions fail before their first network write unless the
    caller deliberately sets ``ARC_KAGGLE_ALLOW_WRITE=1``.
    """

    source = os.environ if environ is None else environ
    if str(source.get(_WRITE_ENABLE_VARIABLE, "")).strip() != "1":
        raise RuntimeError(
            f"Refusing Kaggle write operation {operation!r}. Set "
            f"{_WRITE_ENABLE_VARIABLE}=1 only after the applicable preflight stage passes."
        )
    require_kaggle_token(source)


def require_kaggle_token(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    token = str(source.get("KAGGLE_API_TOKEN") or source.get("KAGGLE_KEY") or "").strip()
    if not token or any(marker in token.upper() for marker in _REDACTED_MARKERS):
        raise RuntimeError(
            "Kaggle credentials are not configured. Set KAGGLE_API_TOKEN in the "
            "process environment or an external secret manager; never store it in this repository."
        )
    if len(token) < 20 or any(character.isspace() for character in token):
        raise RuntimeError("Kaggle credential has an invalid shape.")
    return token


def authenticated_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    output = dict(source)
    output["KAGGLE_API_TOKEN"] = require_kaggle_token(source)
    output.pop("KAGGLE_KEY", None)
    return output


def bearer_headers(
    base: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    headers = dict(base or {})
    headers["Authorization"] = f"Bearer {require_kaggle_token(environ)}"
    return headers
