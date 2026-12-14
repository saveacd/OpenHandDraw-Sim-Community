"""D07: Long-Horizon Distillation Budget, Checkpoint & Ledger Manager (`src/distillation/deep_budget_manager.py`).

Implements V3.1 Deep Distillation Task D07 (used across D01-D06):
- Persistent stage/round checkpointing so completed phases are NEVER recomputed or re-billed.
- Explicit ledger recording real API requests, prompt/completion/total tokens, visual frames
  analyzed, wall time, and failure reasons.
- Retry wrapper with bounded exponential backoff.
- Semantic-hash knowledge deduplication / merging.
- Strict budget guard: when token/request/frame budget is exhausted, saves checkpoint and
  raises `BudgetExhaustedCheckpoint` (returns `BUDGET_EXHAUSTED_CHECKPOINTED`) — NEVER
  silently downgrades sampling quality or fabricates a completed status!
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.distillation.deep_cache import publish_checkpoint


class BudgetExhaustedCheckpoint(RuntimeError):
    """Raised when a configured API/token/frame budget is exhausted; checkpoint is already saved."""

    def __init__(self, reason: str, ledger: dict[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.ledger = ledger


@dataclass
class BudgetLimits:
    max_api_requests: int | None = None
    max_total_tokens: int | None = None
    max_visual_frames: int | None = 12000
    max_visual_frames_hard_ceiling: int | None = 30000
    max_retries_per_call: int = 3
    input_cost_per_1m_usd: float = 0.30
    output_cost_per_1m_usd: float = 2.50


@dataclass
class DistillationLedger:
    run_id: str
    source_sha256: str
    mode: str = "deep"
    status: str = "IN_PROGRESS"  # IN_PROGRESS | COMPLETED | BUDGET_EXHAUSTED_CHECKPOINTED | FAILED
    completed_stages: list[str] = field(default_factory=list)
    api_requests: int = 0
    api_failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    visual_frames_analyzed: int = 0  # Deduplicated unique video frames analyzed
    visual_frame_exposures: int = 0  # Total frame exposures including Round 3/4 re-invocations
    unique_frame_indices: list[int] = field(default_factory=list)
    wall_time_s: float = 0.0
    failure_reasons: list[str] = field(default_factory=list)
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    dedup_merged_count: int = 0


class DeepBudgetManager:
    """Manages persistent checkpoints, API/token/frame budgets, retries, and deduplication."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        run_id: str,
        source_sha256: str,
        limits: BudgetLimits | None = None,
        mode: str = "deep",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.checkpoint_dir / "ledger.json"
        self.limits = limits or BudgetLimits()
        self._t0 = time.monotonic()

        if self.ledger_path.exists():
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if raw.get("source_sha256") == source_sha256:
                self.ledger = DistillationLedger(**{
                    k: raw[k] for k in DistillationLedger.__dataclass_fields__ if k in raw
                })
                self.ledger.status = "IN_PROGRESS"
                self._unique_frame_set: set[int] = set(int(x) for x in self.ledger.unique_frame_indices)
                return
        self.ledger = DistillationLedger(run_id=run_id, source_sha256=source_sha256, mode=mode)
        self._unique_frame_set = set()
        self.save_ledger()

    def save_ledger(self) -> None:
        self.ledger.wall_time_s = round(self.ledger.wall_time_s + (time.monotonic() - self._t0), 3)
        self._t0 = time.monotonic()
        self.ledger.unique_frame_indices = sorted(self._unique_frame_set)
        self.ledger.visual_frames_analyzed = len(self._unique_frame_set)
        publish_checkpoint(self.ledger_path, asdict(self.ledger))

    def stage_checkpoint_path(self, stage_name: str) -> Path:
        return self.checkpoint_dir / f"stage_{stage_name}.json"

    def load_stage_checkpoint(self, stage_name: str) -> dict[str, Any] | None:
        p = self.stage_checkpoint_path(stage_name)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("source_sha256") == self.ledger.source_sha256 and data.get("completed") is True:
                return data
        except Exception:
            return None
        return None

    def save_stage_checkpoint(self, stage_name: str, payload: dict[str, Any], *, elapsed_s: float = 0.0) -> None:
        data = dict(payload)
        data["source_sha256"] = self.ledger.source_sha256
        data["completed"] = True
        publish_checkpoint(self.stage_checkpoint_path(stage_name), data)
        if stage_name not in self.ledger.completed_stages:
            self.ledger.completed_stages.append(stage_name)
        self.ledger.stage_timings_s[stage_name] = round(float(elapsed_s), 3)
        self.save_ledger()

    def expand_visual_frame_budget(self, extra_frames: int) -> int:
        """Dynamically expand visual frame budget up to hard ceiling when coverage is incomplete."""
        if self.limits.max_visual_frames is None:
            return 0
        ceiling = self.limits.max_visual_frames_hard_ceiling
        if ceiling is None:
            ceiling = self.limits.max_visual_frames + max(0, int(extra_frames))
        new_cap = min(ceiling, int(self.limits.max_visual_frames) + max(0, int(extra_frames)))
        delta = max(0, new_cap - int(self.limits.max_visual_frames))
        self.limits.max_visual_frames = new_cap
        return delta

    def check_budget_before_call(self, *, planned_frames: int = 0, planned_frame_indices: list[int] | None = None) -> None:
        """Enforce hard budget caps BEFORE issuing a call; checkpoint cleanly on exhaustion."""
        lim = self.limits
        if lim.max_api_requests is not None and self.ledger.api_requests >= lim.max_api_requests:
            self.ledger.status = "BUDGET_EXHAUSTED_CHECKPOINTED"
            self.ledger.failure_reasons.append(
                f"API request budget exhausted ({self.ledger.api_requests}/{lim.max_api_requests})"
            )
            self.save_ledger()
            raise BudgetExhaustedCheckpoint("API request budget exhausted", asdict(self.ledger))

        if lim.max_total_tokens is not None and self.ledger.total_tokens >= lim.max_total_tokens:
            self.ledger.status = "BUDGET_EXHAUSTED_CHECKPOINTED"
            self.ledger.failure_reasons.append(
                f"Token budget exhausted ({self.ledger.total_tokens}/{lim.max_total_tokens})"
            )
            self.save_ledger()
            raise BudgetExhaustedCheckpoint("Token budget exhausted", asdict(self.ledger))

        new_unique = (
            len(set(int(x) for x in planned_frame_indices) - self._unique_frame_set)
            if planned_frame_indices
            else max(0, int(planned_frames))
        )
        caps = [c for c in (lim.max_visual_frames, lim.max_visual_frames_hard_ceiling) if c is not None]
        if caps and new_unique > 0 and len(self._unique_frame_set) + new_unique > min(caps):
            self.ledger.status = "BUDGET_EXHAUSTED_CHECKPOINTED"
            self.ledger.failure_reasons.append(
                f"Visual frame budget exhausted ({len(self._unique_frame_set)}+{new_unique}/{min(caps)})"
            )
            self.save_ledger()
            raise BudgetExhaustedCheckpoint("Visual frame budget exhausted", asdict(self.ledger))

    def record_api_call(
        self,
        *,
        frames_count: int,
        frame_indices: list[int] | None = None,
        meta: dict[str, Any] | None = None,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        self.ledger.api_requests += 1
        self.ledger.visual_frame_exposures += max(0, int(frames_count))
        if frame_indices:
            self._unique_frame_set.update(int(x) for x in frame_indices)
        elif frames_count > 0:
            # Synthetic unique indices when caller didn't provide explicit indices
            base = len(self._unique_frame_set)
            self._unique_frame_set.update(range(-(base + frames_count), -base))
        self.ledger.visual_frames_analyzed = len(self._unique_frame_set)
        m = meta or {}
        usage = m.get("usage") if isinstance(m.get("usage"), dict) else m
        p_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        c_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        t_tok = int(usage.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
        self.ledger.prompt_tokens += p_tok
        self.ledger.completion_tokens += c_tok
        self.ledger.total_tokens += t_tok
        if isinstance(m.get("cost_usd"), (int, float)):
            call_cost = float(m["cost_usd"])
        else:
            call_cost = (
                (p_tok / 1_000_000.0) * self.limits.input_cost_per_1m_usd
                + (c_tok / 1_000_000.0) * self.limits.output_cost_per_1m_usd
            )
        self.ledger.estimated_cost_usd = round(self.ledger.estimated_cost_usd + call_cost, 6)
        if not ok:
            self.ledger.api_failures += 1
            if error:
                self.ledger.failure_reasons.append(str(error)[:240])
        self.save_ledger()

    def call_with_retry(
        self,
        fn: Callable[[], tuple[Any, dict[str, Any]]],
        *,
        planned_frames: int = 0,
        planned_frame_indices: list[int] | None = None,
        backoff_s: float = 0.5,
    ) -> tuple[Any, dict[str, Any]]:
        last_err = ""
        retries = max(1, int(self.limits.max_retries_per_call))
        indices = planned_frame_indices
        exposures = max(planned_frames, len(indices or []))
        if not indices and exposures > 0:
            # An anonymous batch has stable identity across its own retries.
            base = len(self._unique_frame_set)
            indices = list(range(-(base + exposures), -base))
        for attempt in range(retries):
            self.check_budget_before_call(planned_frames=exposures, planned_frame_indices=indices)
            try:
                parsed, meta = fn()
            except BudgetExhaustedCheckpoint:
                raise
            except Exception as exc:
                parsed, meta = None, {"error": repr(exc)}
            if not isinstance(meta, dict):
                meta = {}
            ok = parsed is not None
            last_err = str(meta.get("error") or meta.get("status") or "empty_response")
            # Persistence failures must not reissue a paid request.
            self.record_api_call(frames_count=exposures, frame_indices=indices, meta=meta,
                                 ok=ok, error=None if ok else last_err)
            if ok:
                return parsed, meta
            if attempt + 1 < retries:
                time.sleep(backoff_s * (attempt + 1))
        return None, {"error": last_err, "retries_exhausted": True}

    def mark_completed(self) -> dict[str, Any]:
        self.ledger.status = "COMPLETED"
        self.save_ledger()
        return asdict(self.ledger)


def semantic_card_hash(card: dict[str, Any]) -> str:
    """Compute canonical semantic hash for deduplicating equivalent cognitive cards."""
    objs = sorted(str(x).strip().lower() for x in (card.get("applicable_objects") or []))
    stages = sorted(str(x).strip().lower() for x in (card.get("applicable_stages") or []))
    concept = " ".join(str(card.get("concept") or "").strip().lower().split())
    strategy = " ".join(str(card.get("strategy") or "").strip().lower().split())[:160]
    raw = f"{'|'.join(objs)}::{('|'.join(stages))}::{concept}::{strategy}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def deduplicate_and_merge_cards(cards: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge semantically duplicate cards while accumulating evidence, counter-examples, and confidence."""
    by_hash: dict[str, dict[str, Any]] = {}
    merged_count = 0
    for c in cards:
        h = semantic_card_hash(c)
        if h not in by_hash:
            copy = dict(c)
            copy["semantic_hash"] = h
            copy["merged_evidence_count"] = int(copy.get("merged_evidence_count", 1))
            by_hash[h] = copy
        else:
            merged_count += 1
            dst = by_hash[h]
            dst["merged_evidence_count"] = int(dst.get("merged_evidence_count", 1)) + 1
            dst["confidence"] = round(min(0.95, max(float(dst.get("confidence", 0.7)), float(c.get("confidence", 0.7))) + 0.03), 4)
            # Union counter_examples and evidence_ids
            ce = list(dict.fromkeys(list(dst.get("counter_examples") or []) + list(c.get("counter_examples") or [])))
            dst["counter_examples"] = ce
            ev_ids = list(dict.fromkeys(list(dst.get("evidence_ids") or []) + list(c.get("evidence_ids") or [])))
            if ev_ids:
                dst["evidence_ids"] = ev_ids
    return list(by_hash.values()), merged_count
