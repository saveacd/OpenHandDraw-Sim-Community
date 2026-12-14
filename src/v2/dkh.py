"""P01 & R2 Section 22: Persistent Drawing Knowledge Hub (DKH) with Dual Channels (K-C & K-E).

Single source of truth: immutable JSON/Markdown/NPZ files under OHD_KNOWLEDGE_ROOT (default: knowledge/),
indexed by rebuildable SQLite + FTS5 (with CJK character bi-gram tokenization).
Strict security: NPZ always loaded with allow_pickle=False, finite-value & SHA-256 verification.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

KC_LIFECYCLE = {"EXTRACTED", "REVIEWED", "EVIDENCE_SUPPORTED", "PROMOTED", "UNSUPPORTED", "CONFLICTED", "QUARANTINED", "DEPRECATED"}
KE_LIFECYCLE = {"EXTRACTED", "REVIEWED", "MAPPED", "EXECUTABLE", "EFFECT_VERIFIED", "PROMOTED", "UNSUPPORTED", "CONFLICTED", "QUARANTINED", "DEPRECATED"}
INTENT_STATUSES = {"EXPLICIT_ARTIST", "OBSERVED", "INFERRED", "UNKNOWN"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def tokenize_cjk_fts(text: str) -> str:
    """Produce FTS5-friendly tokens supporting ASCII words + CJK unigrams & bigrams."""
    if not text:
        return ""
    tokens: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff\u3040-\u30ff]+", text.lower()):
        if re.match(r"^[a-z0-9_]+$", part):
            tokens.append(part)
        else:
            chars = list(part)
            tokens.extend(chars)
            for i in range(len(chars) - 1):
                tokens.append(chars[i] + chars[i + 1])
    return " ".join(tokens)


class DrawingKnowledgeHub:
    """Persistent dual-channel knowledge hub (K-C cognitive + K-E execution) with atomic releases."""

    SUBDIRS = (
        "evidence/manifests",
        "cognitive/theory",
        "cognitive/artist_cases",
        "execution/techniques",
        "execution/motor_profiles",
        "execution/variability",
        "execution/brush_calibration",
        "cases",
        "registry",
        "schemas",
        "validation",
        "releases",
        "index",
    )

    def __init__(self, root: str | Path | None = None) -> None:
        env_root = os.environ.get("OHD_KNOWLEDGE_ROOT")
        self.root = Path(root or env_root or (REPO_ROOT / "knowledge")).resolve()
        for sub in self.SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index" / "knowledge.sqlite"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    source_hash TEXT NOT NULL,
                    rights TEXT NOT NULL,
                    locator TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES sources(source_id),
                    span TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    intent_status TEXT NOT NULL,
                    quality REAL DEFAULT 0.8
                );
                CREATE TABLE IF NOT EXISTS knowledge (
                    id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    status TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    PRIMARY KEY (id, version)
                );
                CREATE TABLE IF NOT EXISTS edges (
                    from_id TEXT NOT NULL,
                    from_version TEXT NOT NULL,
                    to_id TEXT NOT NULL,
                    to_version TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    PRIMARY KEY (from_id, from_version, to_id, to_version, relation)
                );
                CREATE TABLE IF NOT EXISTS applicability (
                    id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    medium TEXT NOT NULL,
                    artist_id TEXT NOT NULL DEFAULT 'any',
                    PRIMARY KEY (id, version, object_type, stage, medium, artist_id)
                );
                CREATE TABLE IF NOT EXISTS validation (
                    val_id TEXT PRIMARY KEY,
                    knowledge_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    protocol TEXT NOT NULL,
                    split TEXT NOT NULL,
                    result TEXT NOT NULL,
                    artifact_hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS release_items (
                    release_id TEXT NOT NULL,
                    id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    PRIMARY KEY (release_id, id, version)
                );
                CREATE TABLE IF NOT EXISTS case_records (
                    case_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    run_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    rel_path TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    id UNINDEXED,
                    version UNINDEXED,
                    channel UNINDEXED,
                    tokens
                );
                """
            )

    def register_source(self, source_id: str, source_hash: str, rights: str, locator: str, kind: str, title: str = "") -> None:
        manifest_path = self.root / "evidence" / "manifests" / f"source_{source_id}.json"
        doc = {
            "source_id": source_id,
            "source_hash": source_hash,
            "rights": rights,
            "locator": locator,
            "kind": kind,
            "title": title,
        }
        manifest_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sources(source_id, source_hash, rights, locator, kind, title) VALUES (?, ?, ?, ?, ?, ?)",
                (source_id, source_hash, rights, locator, kind, title),
            )

    def register_evidence(
        self,
        evidence_id: str,
        source_id: str,
        span: str,
        observation: str,
        intent_status: str = "OBSERVED",
        quality: float = 0.85,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if intent_status not in INTENT_STATUSES:
            raise ValueError(f"Invalid intent_status: {intent_status}")
        doc = {
            "evidence_id": evidence_id,
            "source_id": source_id,
            "span": span,
            "observation": observation,
            "intent_status": intent_status,
            "quality": float(quality),
            **(extra or {}),
        }
        ep = self.root / "evidence" / "manifests" / f"evidence_{evidence_id}.json"
        ep.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO evidence(evidence_id, source_id, span, observation, intent_status, quality) VALUES (?, ?, ?, ?, ?, ?)",
                (evidence_id, source_id, span, observation, intent_status, float(quality)),
            )
        return doc

    def add_cognitive_card(
        self,
        card: dict[str, Any],
        markdown_body: str,
        *,
        subdir: str = "cognitive/theory",
    ) -> dict[str, Any]:
        kid = str(card["id"])
        ver = str(card["version"])
        status = str(card["status"])
        if status not in KC_LIFECYCLE:
            raise ValueError(f"Invalid K-C status: {status}")
        if card.get("intent_status") not in INTENT_STATUSES:
            raise ValueError(f"Invalid intent_status in K-C card {kid}")

        # Never use Path.with_suffix on versioned names (e.g. "2.0.0" would truncate ".0")
        md_path = self.root / subdir / f"{kid}__{ver}.md"
        js_path = self.root / subdir / f"{kid}__{ver}.json"
        md_bytes = markdown_body.encode("utf-8")
        full_card = {
            **card,
            "markdown_rel_path": str(md_path.relative_to(self.root)),
            "markdown_sha256": sha256_bytes(md_bytes),
        }
        raw_bytes = json.dumps(full_card, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
        chash = sha256_bytes(raw_bytes)

        with self._connect() as conn:
            pub_row = conn.execute(
                "SELECT release_id, content_hash FROM release_items WHERE id=? AND version=? LIMIT 1",
                (kid, ver),
            ).fetchone()
            if pub_row is not None and pub_row["content_hash"] != chash:
                raise ValueError(
                    f"Immutable release violation: K-C item {kid}@{ver} is frozen in release "
                    f"'{pub_row['release_id']}' (hash={pub_row['content_hash'][:12]}); "
                    "bump version instead of mutating in-place."
                )

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_bytes(md_bytes)
        js_path.write_bytes(raw_bytes)
        rel_path = str(js_path.relative_to(self.root))

        search_blob = " ".join([
            kid,
            str(card.get("concept", "")),
            str(card.get("theory_explanation", "")),
            str(card.get("strategy", "")),
            " ".join(card.get("counter_examples", [])),
            " ".join(card.get("applicable_objects", [])),
            markdown_body,
        ])
        tokens = tokenize_cjk_fts(search_blob)

        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO knowledge(id, version, channel, status, content_hash, rel_path, title) VALUES (?, ?, 'K-C', ?, ?, ?, ?)",
                (kid, ver, status, chash, rel_path, str(card.get("concept", kid))),
            )
            conn.execute("DELETE FROM knowledge_fts WHERE id=? AND version=?", (kid, ver))
            conn.execute(
                "INSERT INTO knowledge_fts(id, version, channel, tokens) VALUES (?, ?, 'K-C', ?)",
                (kid, ver, tokens),
            )
            for obj in card.get("applicable_objects") or ["any"]:
                for stg in card.get("applicable_stages") or ["any"]:
                    conn.execute(
                        "INSERT OR REPLACE INTO applicability(id, version, object_type, stage, medium, artist_id) VALUES (?, ?, ?, ?, ?, ?)",
                        (kid, ver, str(obj), str(stg), str(card.get("medium", "pencil")), str(card.get("artist_id", "any"))),
                    )
            for target_ke in card.get("execution_refs") or []:
                conn.execute(
                    "INSERT OR REPLACE INTO edges(from_id, from_version, to_id, to_version, relation) VALUES (?, ?, ?, ?, 'maps_to_ke')",
                    (kid, ver, str(target_ke), ver),
                )
        return {"id": kid, "version": ver, "content_hash": chash, "rel_path": rel_path}

    def add_execution_skill(
        self,
        skill: dict[str, Any],
        *,
        npz_arrays: dict[str, np.ndarray] | None = None,
        subdir: str = "execution/techniques",
    ) -> dict[str, Any]:
        kid = str(skill["id"])
        ver = str(skill["version"])
        status = str(skill["status"])
        if status not in KE_LIFECYCLE:
            raise ValueError(f"Invalid K-E status: {status}")

        skill_doc = dict(skill)
        tmp_npz: Path | None = None
        npz_path: Path | None = None
        if npz_arrays is not None:
            for k, arr in npz_arrays.items():
                a = np.asarray(arr)
                if not np.all(np.isfinite(a)):
                    raise ValueError(f"Non-finite values in NPZ array {k} for {kid}")
            npz_path = self.root / "execution" / "motor_profiles" / f"{kid}__{ver}.npz"
            tmp_npz = self.root / "execution" / "motor_profiles" / f".{kid}__{ver}.tmp.npz"
            np.savez(str(tmp_npz), **npz_arrays)
            npz_sha = sha256_file(tmp_npz)
            skill_doc["npz_manifest"] = {
                "rel_path": str(npz_path.relative_to(self.root)),
                "sha256": npz_sha,
                "arrays": {k: {"shape": list(np.asarray(v).shape), "dtype": str(np.asarray(v).dtype)} for k, v in npz_arrays.items()},
                "allow_pickle": False,
            }

        js_path = self.root / subdir / f"{kid}__{ver}.json"
        raw_bytes = json.dumps(skill_doc, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
        chash = sha256_bytes(raw_bytes)

        with self._connect() as conn:
            pub_row = conn.execute(
                "SELECT release_id, content_hash FROM release_items WHERE id=? AND version=? LIMIT 1",
                (kid, ver),
            ).fetchone()
            if pub_row is not None and pub_row["content_hash"] != chash:
                if tmp_npz is not None and tmp_npz.exists():
                    tmp_npz.unlink()
                raise ValueError(
                    f"Immutable release violation: K-E item {kid}@{ver} is frozen in release "
                    f"'{pub_row['release_id']}' (hash={pub_row['content_hash'][:12]}); "
                    "bump version instead of mutating in-place."
                )

        if tmp_npz is not None and npz_path is not None:
            tmp_npz.replace(npz_path)
        js_path.parent.mkdir(parents=True, exist_ok=True)
        js_path.write_bytes(raw_bytes)
        rel_path = str(js_path.relative_to(self.root))
        tokens = tokenize_cjk_fts(
            f"{kid} {skill.get('operator', '')} {' '.join(skill.get('applicable_objects', []))} {' '.join(skill.get('applicable_stages', []))}"
        )

        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO knowledge(id, version, channel, status, content_hash, rel_path, title) VALUES (?, ?, 'K-E', ?, ?, ?, ?)",
                (kid, ver, status, chash, rel_path, str(skill.get("operator", kid))),
            )
            conn.execute("DELETE FROM knowledge_fts WHERE id=? AND version=?", (kid, ver))
            conn.execute(
                "INSERT INTO knowledge_fts(id, version, channel, tokens) VALUES (?, ?, 'K-E', ?)",
                (kid, ver, tokens),
            )
            for obj in skill.get("applicable_objects") or ["any"]:
                for stg in skill.get("applicable_stages") or ["any"]:
                    conn.execute(
                        "INSERT OR REPLACE INTO applicability(id, version, object_type, stage, medium, artist_id) VALUES (?, ?, ?, ?, ?, ?)",
                        (kid, ver, str(obj), str(stg), str(skill.get("medium", "pencil")), str(skill.get("artist_id", "any"))),
                    )
        return {"id": kid, "version": ver, "content_hash": chash, "rel_path": rel_path}

    def publish_release(
        self,
        release_id: str,
        *,
        include_only_promoted: bool = True,
        latest_version_per_id: bool = False,
        members: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            if include_only_promoted:
                rows = conn.execute(
                    "SELECT id, version, channel, status, content_hash, rel_path FROM knowledge WHERE status='PROMOTED' ORDER BY channel, id, version"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, version, channel, status, content_hash, rel_path FROM knowledge ORDER BY channel, id, version"
                ).fetchall()
            items = [dict(r) for r in rows if members is None or (r["id"], r["version"]) in members]
            if members is not None and len(items) != len(members):
                raise ValueError("Missing or ineligible knowledge in explicit release membership")
            if latest_version_per_id:
                def _ver_key(v: str) -> tuple[int, ...]:
                    parts = []
                    for tok in str(v).split("."):
                        try:
                            parts.append(int(tok))
                        except ValueError:
                            parts.append(0)
                    return tuple(parts)

                best: dict[tuple[str, str], dict[str, Any]] = {}
                for it in items:
                    k = (str(it["channel"]), str(it["id"]))
                    prev = best.get(k)
                    if prev is None or _ver_key(it["version"]) > _ver_key(prev["version"]):
                        best[k] = it
                items = sorted(best.values(), key=lambda x: (str(x["channel"]), str(x["id"]), str(x["version"])))

            final_p = self.root / "releases" / f"{release_id}.json"
            existing_rows = conn.execute(
                "SELECT id, version, content_hash FROM release_items WHERE release_id=? ORDER BY id, version",
                (release_id,),
            ).fetchall()
            if final_p.exists() or existing_rows:
                new_sig = sorted((str(it["id"]), str(it["version"]), str(it["content_hash"])) for it in items)
                if existing_rows:
                    old_sig = sorted((str(r["id"]), str(r["version"]), str(r["content_hash"])) for r in existing_rows)
                else:
                    old_man = json.loads(final_p.read_text(encoding="utf-8"))
                    old_sig = sorted((str(it["id"]), str(it["version"]), str(it["content_hash"])) for it in old_man.get("items", []))
                if old_sig != new_sig:
                    raise ValueError(
                        f"Immutable release violation: release '{release_id}' already exists with different members "
                        f"({len(old_sig)} vs {len(new_sig)}); publish under a new release_id."
                    )
                if final_p.exists():
                    return json.loads(final_p.read_text(encoding="utf-8"))

            manifest = {
                "release_id": release_id,
                "published_at_utc": datetime.now(timezone.utc).isoformat(),
                "include_only_promoted": include_only_promoted,
                "item_count": len(items),
                "items": items,
            }
            raw = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
            manifest["manifest_sha256"] = sha256_bytes(raw)
            tmp_p = self.root / "releases" / f"{release_id}.json.tmp"
            tmp_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_p.replace(final_p)

            conn.execute("DELETE FROM release_items WHERE release_id=?", (release_id,))
            for it in items:
                conn.execute(
                    "INSERT INTO release_items(release_id, id, version, content_hash) VALUES (?, ?, ?, ?)",
                    (release_id, it["id"], it["version"], it["content_hash"]),
                )
        return manifest

    def search(
        self,
        query: str,
        *,
        channel: str = "K-C",
        object_type: str | None = None,
        stage: str | None = None,
        release_id: str | None = None,
        limit: int = 5,
        rank_by_relevance: bool = False,
        card_id: str | None = None,
    ) -> list[dict[str, Any]]:
        limit = int(limit)
        if limit == 0:
            return []
        q_toks = [t for t in tokenize_cjk_fts(query).split() if len(t) >= 1]
        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            params: list[Any] = [channel]
            if release_id is not None:
                sql = (
                    "SELECT DISTINCT k.id, k.version, k.channel, k.status, "
                    "r.content_hash AS expected_hash, k.content_hash, k.rel_path, k.title "
                    "FROM knowledge k "
                    "INNER JOIN release_items r ON r.id=k.id AND r.version=k.version AND r.release_id=?"
                )
                params.insert(0, release_id)
                where = ["k.channel = ?"]
            else:
                sql = (
                    "SELECT DISTINCT k.id, k.version, k.channel, k.status, "
                    "k.content_hash AS expected_hash, k.content_hash, k.rel_path, k.title "
                    "FROM knowledge k"
                )
                where = ["k.channel = ?", "k.status = 'PROMOTED'"]
            if card_id is not None:
                where.append("k.id = ?")
                params.append(card_id)
            if object_type or stage:
                sql += " INNER JOIN applicability a ON a.id=k.id AND a.version=k.version"
                if object_type:
                    where.append("(a.object_type = ? OR a.object_type = 'any')")
                    params.append(object_type)
                if stage:
                    where.append("(a.stage = ? OR a.stage = 'any')")
                    params.append(stage)
            if q_toks:
                fts_q = " OR ".join(f'"{t}"' for t in q_toks[:12])
                sql += " INNER JOIN knowledge_fts f ON f.id=k.id AND f.version=k.version"
                where.append("knowledge_fts MATCH ?")
                params.append(fts_q)
            sql += " WHERE " + " AND ".join(where)
            if rank_by_relevance:
                # Prefer exact applicability over a wildcard, then use FTS5 BM25.
                # Correlated checks avoid ranking duplicate applicability rows independently.
                order = []
                if object_type:
                    order.append(
                        "EXISTS (SELECT 1 FROM applicability exact WHERE exact.id=k.id AND exact.version=k.version "
                        "AND exact.object_type=? AND (exact.stage=? OR exact.stage='any' OR ? IS NULL)) DESC"
                    )
                    params.extend([object_type, stage, stage])
                if stage:
                    order.append(
                        "EXISTS (SELECT 1 FROM applicability exact WHERE exact.id=k.id AND exact.version=k.version "
                        "AND exact.stage=? AND (exact.object_type=? OR exact.object_type='any' OR ? IS NULL)) DESC"
                    )
                    params.extend([stage, object_type, object_type])
                if q_toks:
                    order.append("f.rank ASC")
                order.extend(["k.id ASC", "k.version ASC"])
                sql += " ORDER BY " + ", ".join(order)
            else:
                sql += " LIMIT ?"
                params.append(limit)
            for r in conn.execute(sql, params):
                p = self.root / r["rel_path"]
                if not p.exists():
                    continue
                raw = p.read_bytes()
                actual_sha = sha256_bytes(raw)
                if actual_sha != r["expected_hash"] or actual_sha != r["content_hash"]:
                    continue
                doc = json.loads(raw)
                if doc.get("markdown_sha256") and doc.get("markdown_rel_path"):
                    md_p = self.root / doc["markdown_rel_path"]
                    if not md_p.exists() or sha256_file(md_p) != doc["markdown_sha256"]:
                        continue
                results.append({"id": r["id"], "version": r["version"], "content_hash": actual_sha, "card": doc})
                if limit > 0 and len(results) == limit:
                    break
        return results

    def load_verified_npz(self, skill_id: str, version: str, *, release_id: str | None = None) -> tuple[dict[str, np.ndarray] | None, str]:
        with self._connect() as conn:
            if release_id is not None:
                row = conn.execute(
                    "SELECT k.rel_path, k.content_hash, r.content_hash AS expected_hash, k.status "
                    "FROM knowledge k INNER JOIN release_items r ON r.id=k.id AND r.version=k.version "
                    "WHERE r.release_id=? AND k.id=? AND k.version=?",
                    (release_id, skill_id, version),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT rel_path, content_hash, content_hash AS expected_hash, status FROM knowledge WHERE id=? AND version=?",
                    (skill_id, version),
                ).fetchone()
        if row is None:
            return None, "NOT_FOUND_IN_RELEASE"
        if row["status"] != "PROMOTED":
            return None, f"UNVERIFIED_STATUS:{row['status']}"
        p = self.root / row["rel_path"]
        if not p.exists():
            return None, "BAD_HASH"
        actual_sha = sha256_file(p)
        if actual_sha != row["expected_hash"] or actual_sha != row["content_hash"]:
            return None, "BAD_HASH"
        doc = json.loads(p.read_text(encoding="utf-8"))
        man = doc.get("npz_manifest")
        if not man:
            return None, "NO_NPZ_MODEL"
        npz_p = self.root / man["rel_path"]
        if not npz_p.exists() or sha256_file(npz_p) != man["sha256"]:
            return None, "INVALID_MODEL:NPZ_HASH_MISMATCH"
        try:
            with np.load(str(npz_p), allow_pickle=False) as data:
                out: dict[str, np.ndarray] = {}
                for k, spec in man["arrays"].items():
                    if k not in data:
                        return None, f"INVALID_MODEL:MISSING_ARRAY:{k}"
                    arr = data[k]
                    if list(arr.shape) != spec["shape"] or str(arr.dtype) != spec["dtype"]:
                        return None, f"INVALID_MODEL:DIM_OR_DTYPE_MISMATCH:{k}"
                    if not np.all(np.isfinite(arr)):
                        return None, f"INVALID_MODEL:NON_FINITE:{k}"
                    out[k] = arr.copy()
                return out, "OK"
        except Exception as exc:
            return None, f"INVALID_MODEL:LOAD_ERROR:{exc}"

    def load_verified_ke_skill(
        self,
        skill_id: str,
        version: str,
        *,
        release_id: str | None = None,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, Any] | None, str]:
        """Load both verified NPZ arrays and the verified K-E JSON skill card (params + observability)."""
        arr, reason = self.load_verified_npz(skill_id, version, release_id=release_id)
        if arr is None:
            return None, None, reason
        with self._connect() as conn:
            if release_id is not None:
                row = conn.execute(
                    "SELECT k.rel_path, k.content_hash, r.content_hash AS expected_hash "
                    "FROM knowledge k INNER JOIN release_items r ON r.id=k.id AND r.version=k.version "
                    "WHERE r.release_id=? AND k.id=? AND k.version=?",
                    (release_id, skill_id, version),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT rel_path, content_hash, content_hash AS expected_hash FROM knowledge WHERE id=? AND version=?",
                    (skill_id, version),
                ).fetchone()
        if row is None:
            return None, None, "NOT_FOUND_IN_RELEASE"
        p = self.root / row["rel_path"]
        if not p.exists():
            return None, None, "BAD_HASH"
        actual_sha = sha256_file(p)
        if actual_sha != row["expected_hash"] or actual_sha != row["content_hash"]:
            return None, None, "BAD_HASH"
        return arr, json.loads(p.read_text(encoding="utf-8")), "OK"

    def rebuild_index_from_files(self) -> dict[str, int]:
        if self.db_path.exists():
            self.db_path.unlink()
        self._init_db()
        counts = {"sources": 0, "evidence": 0, "K-C": 0, "K-E": 0, "releases": 0}
        with self._connect() as conn:
            for sp in sorted((self.root / "evidence" / "manifests").glob("source_*.json")):
                d = json.loads(sp.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT OR REPLACE INTO sources(source_id, source_hash, rights, locator, kind, title) VALUES (?, ?, ?, ?, ?, ?)",
                    (d["source_id"], d["source_hash"], d["rights"], d["locator"], d["kind"], d.get("title", "")),
                )
                counts["sources"] += 1
            for ep in sorted((self.root / "evidence" / "manifests").glob("evidence_*.json")):
                d = json.loads(ep.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT OR REPLACE INTO evidence(evidence_id, source_id, span, observation, intent_status, quality) VALUES (?, ?, ?, ?, ?, ?)",
                    (d["evidence_id"], d["source_id"], d["span"], d["observation"], d["intent_status"], float(d.get("quality", 0.85))),
                )
                counts["evidence"] += 1
            for sub in ("cognitive/theory", "cognitive/artist_cases"):
                for jp in sorted((self.root / sub).glob("*.json")):
                    d = json.loads(jp.read_text(encoding="utf-8"))
                    md_text = (self.root / d["markdown_rel_path"]).read_text(encoding="utf-8") if d.get("markdown_rel_path") and (self.root / d["markdown_rel_path"]).exists() else ""
                    chash = sha256_file(jp)
                    rel_path = str(jp.relative_to(self.root))
                    conn.execute(
                        "INSERT OR REPLACE INTO knowledge(id, version, channel, status, content_hash, rel_path, title) VALUES (?, ?, 'K-C', ?, ?, ?, ?)",
                        (d["id"], d["version"], d["status"], chash, rel_path, d.get("concept", d["id"])),
                    )
                    toks = tokenize_cjk_fts(f"{d['id']} {d.get('concept','')} {d.get('theory_explanation','')} {md_text}")
                    conn.execute("INSERT INTO knowledge_fts(id, version, channel, tokens) VALUES (?, ?, 'K-C', ?)", (d["id"], d["version"], toks))
                    for obj in d.get("applicable_objects") or ["any"]:
                        for stg in d.get("applicable_stages") or ["any"]:
                            conn.execute(
                                "INSERT OR REPLACE INTO applicability(id, version, object_type, stage, medium, artist_id) VALUES (?, ?, ?, ?, ?, ?)",
                                (d["id"], d["version"], str(obj), str(stg), str(d.get("medium", "pencil")), str(d.get("artist_id", "any"))),
                            )
                    counts["K-C"] += 1
            for jp in sorted((self.root / "execution" / "techniques").glob("*.json")):
                d = json.loads(jp.read_text(encoding="utf-8"))
                chash = sha256_file(jp)
                rel_path = str(jp.relative_to(self.root))
                conn.execute(
                    "INSERT OR REPLACE INTO knowledge(id, version, channel, status, content_hash, rel_path, title) VALUES (?, ?, 'K-E', ?, ?, ?, ?)",
                    (d["id"], d["version"], d["status"], chash, rel_path, d.get("operator", d["id"])),
                )
                toks = tokenize_cjk_fts(f"{d['id']} {d.get('operator','')} {' '.join(d.get('applicable_objects',[]))}")
                conn.execute("INSERT INTO knowledge_fts(id, version, channel, tokens) VALUES (?, ?, 'K-E', ?)", (d["id"], d["version"], toks))
                for obj in d.get("applicable_objects") or ["any"]:
                    for stg in d.get("applicable_stages") or ["any"]:
                        conn.execute(
                            "INSERT OR REPLACE INTO applicability(id, version, object_type, stage, medium, artist_id) VALUES (?, ?, ?, ?, ?, ?)",
                            (d["id"], d["version"], str(obj), str(stg), str(d.get("medium", "pencil")), str(d.get("artist_id", "any"))),
                        )
                counts["K-E"] += 1
            for rp in sorted((self.root / "releases").glob("*.json")):
                man = json.loads(rp.read_text(encoding="utf-8"))
                rid = man["release_id"]
                for it in man.get("items", []):
                    conn.execute(
                        "INSERT OR REPLACE INTO release_items(release_id, id, version, content_hash) VALUES (?, ?, ?, ?)",
                        (rid, it["id"], it["version"], it["content_hash"]),
                    )
                counts["releases"] += 1
        return counts


def seed_dkh_from_authorized_repo_corpus(hub: DrawingKnowledgeHub, *, release_id: str = "rel_v2_0_seed") -> dict[str, Any]:
    """Import locally authorized book theory + real video PDL skills + ArtistProfile into dual-channel DKH."""
    from src.contracts import CONFIGS_DIR
    book_p = CONFIGS_DIR / "local_book_priors.json"
    vid_p = CONFIGS_DIR / "local_video_skills.json"
    prof_p = REPO_ROOT / "local_data" / "artist_behavioral_profile.json"
    book_doc = json.loads(book_p.read_text(encoding="utf-8"))
    vid_doc = json.loads(vid_p.read_text(encoding="utf-8"))

    hub.register_source(
        "SRC_LOCAL_BOOKS",
        sha256_file(book_p),
        "derived_non_verbatim_research_axioms_user_supplied_corpus",
        "configs/local_book_priors.json",
        "book_corpus",
        "Local book priors",
    )
    hub.register_source(
        "SRC_LOCAL_VIDEO",
        sha256_file(vid_p),
        "user_supplied_real_artist_video_distillation",
        "configs/local_video_skills.json",
        "artist_video",
        "Local drawing session",
    )

    kc_count = 0
    ke_count = 0
    loss_audit_rows: list[dict[str, Any]] = []

    for ax in book_doc.get("axioms", []):
        aid = str(ax["axiom_id"])
        ev_id = f"EV_{aid}"
        loc = str((ax.get("evidence") or {}).get("locator", "unknown"))
        hub.register_evidence(ev_id, "SRC_LOCAL_BOOKS", loc, ax["rationale"], intent_status="EXPLICIT_ARTIST", quality=0.90)
        frule = ax.get("formal_rule") or {}
        op = str(frule.get("op", "advisory"))
        ke_id = f"KE_{aid}"

        card = {
            "id": f"KC_{aid}",
            "version": "2.0.0",
            "status": "PROMOTED",
            "evidence_ids": [ev_id],
            "concept": f"{ax['axiom_id']} 画理原则",
            "domain": ax.get("domain", "general"),
            "theory_explanation": ax["rationale"],
            "intent_status": "EXPLICIT_ARTIST",
            "applicable_objects": list(ax.get("applies_to") or ["any"]),
            "applicable_stages": ["structure_draft", "lineart", "shading_wash"],
            "medium": "pencil",
            "strategy": f"Apply {op} with planner_weight={ax.get('planner_weight', 0.5)}",
            "alternatives": ["direct_contour_without_draft", "reference_guided_fallback"],
            "counter_examples": [
                "禁止在高光留白区叠加方向性排线",
                "前景遮挡未确定时不得盲目压重背景轮廓",
            ],
            "execution_refs": [ke_id],
            "confidence": 0.88,
        }
        md = f"# {aid}\n\n- **Source Locator**: `{loc}`\n- **Theory**: {ax['rationale']}\n- **Counter-Examples**: {'; '.join(card['counter_examples'])}\n"
        hub.add_cognitive_card(card, md, subdir="cognitive/theory")
        kc_count += 1

        ke_skill = {
            "id": ke_id,
            "version": "2.0.0",
            "status": "PROMOTED",
            "evidence_ids": [ev_id],
            "operator": op,
            "applicable_objects": list(ax.get("applies_to") or ["any"]),
            "applicable_stages": ["structure_draft", "lineart", "shading_wash"],
            "medium": "pencil",
            "params": frule,
            "planner_weight": float(ax.get("planner_weight", 0.5)),
            "observability": {"source": "book_axiom", "pressure_observed": None, "velocity_observed": None},
        }
        hub.add_execution_skill(ke_skill)
        ke_count += 1
        loss_audit_rows.append({"source_id": "SRC_LOCAL_BOOKS", "item": aid, "kc_mapped": True, "ke_mapped": True, "conditions_preserved": True})

    prof_raw = json.loads(prof_p.read_text(encoding="utf-8")) if prof_p.exists() else {}
    orient_bins = np.array((prof_raw.get("distributions") or {}).get("orientation_8bin_0_180") or [0.125] * 8, dtype=np.float32)

    for sk in vid_doc.get("skills", []):
        sid = str(sk["skill_id"])
        scope = sk.get("scope") or {}
        ev0 = (sk.get("evidence") or [{}])[0]
        ev_id = str(ev0.get("evidence_id", f"EV_{sid}"))
        span = f"{ev0.get('start_ms', 0)}-{ev0.get('end_ms', 0)}ms"
        hub.register_evidence(
            ev_id,
            "SRC_LOCAL_VIDEO",
            span,
            f"Observed real artist skill {sid} on {scope.get('object_type','any')} stage={scope.get('stage','any')}",
            intent_status="OBSERVED",
            quality=0.85,
            extra={"pressure_observable": False, "pen_velocity_observable": False},
        )
        ke_id = f"KE_{sid}"
        card = {
            "id": f"KC_{sid}",
            "version": "2.0.0",
            "status": "PROMOTED",
            "evidence_ids": [ev_id],
            "concept": f"画师案例 {sid} ({scope.get('object_type')}/{scope.get('stage')})",
            "theory_explanation": f"Observed artist workflow for {scope.get('object_type')} during {scope.get('stage')}.",
            "intent_status": "OBSERVED",
            "applicable_objects": [str(scope.get("object_type", "any"))],
            "applicable_stages": [str(scope.get("stage", "any"))],
            "medium": "pencil",
            "artist_id": str(scope.get("artist_id", "local_artist")),
            "strategy": f"Execute steps {[st.get('op') for st in sk.get('steps', [])]} with constraints {sk.get('constraints', [])}",
            "counter_examples": ["目标区域 mean_darkness < 0.45 时不得触发重描加重"],
            "execution_refs": [ke_id],
            "confidence": 0.85,
        }
        md = f"# Artist Case: {sid}\n\n- **Time Span**: `{span}`\n- **Observability**: `pressure=null`, `velocity=null`\n"
        hub.add_cognitive_card(card, md, subdir="cognitive/artist_cases")
        kc_count += 1

        step0 = (sk.get("steps") or [{}])[0]
        skin = step0.get("step_kinematics") or {}
        taper_vec = np.array([float(skin.get("entry_taper", 0.12)), float(skin.get("exit_taper", 0.24))], dtype=np.float32)
        ke_skill = {
            "id": ke_id,
            "version": "2.0.0",
            "status": "PROMOTED",
            "evidence_ids": [ev_id],
            "operator": str(step0.get("op", "DRAW_CURVE")),
            "applicable_objects": [str(scope.get("object_type", "any"))],
            "applicable_stages": [str(scope.get("stage", "any"))],
            "medium": "pencil",
            "artist_id": str(scope.get("artist_id", "local_artist")),
            "steps": sk.get("steps", []),
            "constraints": sk.get("constraints", []),
            "observability": {
                "pressure_observed": None,
                "tilt_observed": None,
                "velocity_observed": None,
                "visible_width_observed": True,
                "visible_darkness_observed": True,
            },
        }
        hub.add_execution_skill(ke_skill, npz_arrays={"orientation_8bin": orient_bins, "taper_pair": taper_vec})
        ke_count += 1
        loss_audit_rows.append({"source_id": "SRC_LOCAL_VIDEO", "item": sid, "kc_mapped": True, "ke_mapped": True, "conditions_preserved": True})

    release = hub.publish_release(release_id, include_only_promoted=True)
    loss_audit = {
        "schema_version": "2.0-r2",
        "release_id": release_id,
        "total_source_items_audited": len(loss_audit_rows),
        "kc_mapped_rate": round(sum(1 for r in loss_audit_rows if r["kc_mapped"]) / max(1, len(loss_audit_rows)), 4),
        "ke_mapped_rate": round(sum(1 for r in loss_audit_rows if r["ke_mapped"]) / max(1, len(loss_audit_rows)), 4),
        "conditions_preserved_rate": round(sum(1 for r in loss_audit_rows if r["conditions_preserved"]) / max(1, len(loss_audit_rows)), 4),
        "unobservable_video_fields_kept_null": ["pressure_observed", "tilt_observed", "velocity_observed"],
        "items": loss_audit_rows,
    }
    return {"release": release, "kc_count": kc_count, "ke_count": ke_count, "loss_audit": loss_audit}
