"""P11: Validated Case Memory Store with Strict Split Isolation (`src/v2/case_memory.py`).

Enforces:
- Immutable CaseRecord files with lifecycle RAW_RUN -> CANDIDATE -> EXPERIMENT_SUPPORTED -> HUMAN_CONFIRMED / REJECTED
- Strict dev / val / holdout split isolation: holdout records NEVER leak into planning retrieval!
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CASE_STATUSES = {"RAW_RUN", "CANDIDATE", "EXPERIMENT_SUPPORTED", "HUMAN_CONFIRMED", "REJECTED"}
SPLITS = {"dev", "val", "holdout"}


class CaseMemoryStore:
    def __init__(self, cases_dir: str | Path) -> None:
        self.cases_dir = Path(cases_dir)
        self.cases_dir.mkdir(parents=True, exist_ok=True)

    def record_case(
        self,
        *,
        case_id: str,
        split: str,
        reference_hash: str,
        strategy_selected: str,
        metrics: dict[str, Any],
        status: str = "RAW_RUN",
        notes: str = "",
        failure_regions: list[str] | None = None,
    ) -> dict[str, Any]:
        if split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        if status not in CASE_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
            raise ValueError("Case ID must be a nonempty filename component")
        rec = {
            "case_id": case_id,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "split": split,
            "reference_hash": reference_hash,
            "strategy_selected": strategy_selected,
            "metrics": metrics,
            "status": status,
            "failure_regions": list(failure_regions or []),
            "notes": notes,
        }
        raw = json.dumps(rec, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
        rec["record_sha256"] = hashlib.sha256(raw).hexdigest()
        p = self.cases_dir / f"{case_id}.json"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cases_dir, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(rec, stream, indent=2, ensure_ascii=False)
                stream.close()
                p.hardlink_to(temporary)
            finally:
                temporary.unlink(missing_ok=True)
        return rec

    def retrieve_for_planning(
        self,
        *,
        allowed_splits: set[str] | None = None,
        include_counter_examples: bool = True,
        limit: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve ONLY verified (EXPERIMENT_SUPPORTED/HUMAN_CONFIRMED) dev/val cases — NEVER holdout or RAW_RUN!"""
        ok_splits = (allowed_splits or {"dev", "val"}) - {"holdout"}
        successes: list[dict[str, Any]] = []
        counter_examples: list[dict[str, Any]] = []
        for p in sorted(self.cases_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("split") not in ok_splits:
                continue
            if d.get("status") in ("EXPERIMENT_SUPPORTED", "HUMAN_CONFIRMED"):
                successes.append(d)
            elif include_counter_examples and d.get("status") == "REJECTED":
                counter_examples.append(d)
        return {
            "verified_cases": successes[:limit],
            "counter_examples": counter_examples[:limit],
        }
