"""Transactional selection and rollback of offline research snapshots."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from src.contracts import validate_and_partition_artist_skills
from src.m6_distillation.offline_import import _read_json
from src.skill_dsl.theory_prior_interface import TheoryPriorEngine

DIGEST = re.compile(r"[a-f0-9]{64}\Z")


def _connect(store: Path) -> sqlite3.Connection:
    return sqlite3.connect(store / "library.sqlite3", timeout=10, isolation_level="IMMEDIATE")


def _snapshot(store: Path, digest: str) -> tuple[Path, dict]:
    if not DIGEST.fullmatch(digest):
        raise ValueError("Knowledge snapshot ID must be a SHA-256 digest")
    target = store / f"{digest}.json"
    if target.is_symlink():
        raise ValueError("Knowledge snapshots cannot be symbolic links")
    raw, document = _read_json(target)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Knowledge snapshot changed on disk: {digest}")
    return target, document


def _resolve(store: Path, ids: list[str], version: str) -> tuple[TheoryPriorEngine, dict]:
    theory = TheoryPriorEngine()
    skills_by_id = {}
    gaps = []
    for digest in ids:
        path, doc = _snapshot(store, digest)
        if "prior_pack_id" in doc and "skills" not in doc:
            theory.mount_textbook_corpus(path)
        elif "skills" in doc and "prior_pack_id" not in doc:
            checked = validate_and_partition_artist_skills(doc)
            for skill in checked["skills"]:
                sid = skill["skill_id"]
                if sid in skills_by_id and skills_by_id[sid] != skill:
                    raise ValueError(f"Conflicting skill ID in knowledge version: {sid}")
                skills_by_id[sid] = skill
            gaps.extend(checked["capability_gaps"])
        else:
            raise ValueError(f"Unknown knowledge snapshot type: {digest}")
    return theory, validate_and_partition_artist_skills({
        "schema_version": "1.0", "library_version": version,
        "skills": list(skills_by_id.values()), "capability_gaps": gaps,
    })


def select_version(store: Path, snapshot_ids: list[str]) -> str:
    """Validate an explicit research version before switching the active pointer."""
    snapshot_ids = list(dict.fromkeys(snapshot_ids))
    if not snapshot_ids or len(snapshot_ids) > 100:
        raise ValueError("Supply between 1 and 100 snapshots")
    payload = json.dumps(snapshot_ids, separators=(",", ":"))
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    _resolve(store, snapshot_ids, version)
    with closing(_connect(store)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS versions (id TEXT PRIMARY KEY, snapshot_ids TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS current_version (key INTEGER PRIMARY KEY CHECK (key=1), version TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO versions (id, snapshot_ids) VALUES (?, ?)", (version, payload))
        db.execute("INSERT INTO current_version (key, version) VALUES (1, ?) "
                   "ON CONFLICT (key) DO UPDATE SET version=excluded.version", (version,))
    return version


def _version_data(db: sqlite3.Connection, version: str | None) -> tuple[str, list[str]]:
    if version is None:
        row = db.execute(
            "SELECT v.id, v.snapshot_ids FROM current_version c JOIN versions v ON v.id=c.version WHERE c.key=1"
        ).fetchone()
    else:
        row = db.execute("SELECT id, snapshot_ids FROM versions WHERE id=?", (version,)).fetchone()
    if row is None:
        raise ValueError("No matching knowledge version has been selected")
    version, payload = row
    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != version:
        raise ValueError("Knowledge version manifest changed on disk")
    return version, json.loads(payload)


def load_version(store: Path, version: str | None = None) -> tuple[str, list[str], TheoryPriorEngine, dict]:
    if not (store / "library.sqlite3").is_file():
        raise ValueError("Knowledge store has no selected research version")
    with closing(_connect(store)) as db:
        version, ids = _version_data(db, version)
    theory, skills = _resolve(store, ids, version)
    return version, ids, theory, skills


def rollback_version(store: Path, version: str) -> str:
    """Restore a previously selected research manifest and verify its snapshot hashes."""
    selected, *_ = load_version(store, version)
    with closing(_connect(store)) as db, db:
        db.execute("UPDATE current_version SET version=? WHERE key=1", (selected,))
    return selected
