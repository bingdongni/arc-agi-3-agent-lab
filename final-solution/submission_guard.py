"""Atomic local claims prevent duplicate UTC-day or notebook-version requests."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def claim_submission(database, *, kernel_id, version, notebook_sha256, now=None):
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('Expected a positive notebook version')
    if not re.fullmatch(r'[0-9a-f]{64}', notebook_sha256):
        raise ValueError('Expected a SHA256 notebook digest')
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Submission claim time must be timezone-aware')
    now = now.astimezone(timezone.utc)
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = {'claim_id': uuid.uuid4().hex, 'utc_day': now.date().isoformat(),
             'kernel_id': kernel_id, 'version': version,
             'notebook_sha256': notebook_sha256, 'claimed_at_utc': now.isoformat()}
    with closing(sqlite3.connect(path, timeout=15)) as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS claims (
            claim_id TEXT PRIMARY KEY, utc_day TEXT NOT NULL UNIQUE,
            kernel_id TEXT NOT NULL, version INTEGER NOT NULL,
            notebook_sha256 TEXT NOT NULL, claimed_at_utc TEXT NOT NULL,
            state TEXT NOT NULL, response_json TEXT,
            UNIQUE(kernel_id, version))''')
        try:
            with connection:
                connection.execute('''INSERT INTO claims
                    (claim_id, utc_day, kernel_id, version, notebook_sha256, claimed_at_utc, state)
                    VALUES (?, ?, ?, ?, ?, ?, 'claimed')''',
                    tuple(claim[k] for k in ('claim_id', 'utc_day', 'kernel_id', 'version',
                                             'notebook_sha256', 'claimed_at_utc')))
        except sqlite3.IntegrityError as exc:
            raise RuntimeError('UTC day or notebook version already has a submission claim; '
                               'reconcile submission history before any retry') from exc
    return claim


def record_submission_result(database, claim_id, response):
    with closing(sqlite3.connect(database, timeout=15)) as connection, connection:
        changed = connection.execute('''UPDATE claims SET state='accepted', response_json=?
            WHERE claim_id=? AND state='claimed' ''',
            (json.dumps(response, ensure_ascii=False), claim_id)).rowcount
        if changed != 1:
            raise RuntimeError('Submission claim result is unresolved; do not repeat the request')
