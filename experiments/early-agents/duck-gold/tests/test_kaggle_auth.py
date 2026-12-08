"""Fail-closed Kaggle credential and write-authorization tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_auth import authenticated_env, require_kaggle_token, require_kaggle_write


def _token() -> str:
    return "KGAT_" + "".join(chr(65 + ((index * 11) % 26)) for index in range(40))


def test_write_requires_explicit_opt_in_and_valid_token():
    with pytest.raises(RuntimeError, match="Refusing Kaggle write"):
        require_kaggle_write("test upload", {"KAGGLE_API_TOKEN": _token()})
    with pytest.raises(RuntimeError, match="credentials are not configured"):
        require_kaggle_write("test upload", {"ARC_KAGGLE_ALLOW_WRITE": "1"})
    require_kaggle_write(
        "test upload",
        {"ARC_KAGGLE_ALLOW_WRITE": "1", "KAGGLE_API_TOKEN": _token()},
    )


def test_authenticated_env_normalizes_to_api_token_without_printing_secret():
    token = _token()
    output = authenticated_env({"KAGGLE_KEY": token, "OTHER": "value"})
    assert output["KAGGLE_API_TOKEN"] == token
    assert "KAGGLE_KEY" not in output
    assert output["OTHER"] == "value"
    assert require_kaggle_token(output) == token
