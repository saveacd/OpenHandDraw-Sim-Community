"""Ch. 7 & Ch. 3.8: Artist Cognitive Decision Distillation (`src/distillation/cognitive_learning.py`).

Implements:
  - 6-tier evidence provenance grading (OBSERVED, MEASURED, INFERRED, HYPOTHESIS, VALIDATED, REJECTED)
  - Multi-hypothesis preservation (never fabricating a single ground-truth artist intent)
  - Lightweight linear reward & Bayesian conditional candidate ranker:
      R(s, a) = w_struct * struct_gain + w_expr * expr_gain + w_style * style_gain
                + w_eff * eff_gain - w_err * error_cost - w_mod * mod_cost
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

EVIDENCE_LEVELS: tuple[str, ...] = (
    "OBSERVED",
    "MEASURED",
    "INFERRED",
    "HYPOTHESIS",
    "VALIDATED",
    "REJECTED",
)


@dataclass
class DecisionHypothesis:
    hypothesis_id: str
    decision_label: str
    applicable_objects: list[str]
    applicable_stages: list[str]
    preconditions: list[str]
    trigger: str
    possible_goals: list[str]
    candidate_techniques: list[str]
    taboos: list[str]
    counterexamples: list[str] = field(default_factory=list)
    evidence_level: str = "HYPOTHESIS"
    evidence_refs: list[str] = field(default_factory=list)
    prior_prob: float = 0.5
    cross_video_support: int = 0
    cross_video_total: int = 0

    def __post_init__(self) -> None:
        if self.evidence_level not in EVIDENCE_LEVELS:
            raise ValueError(f"Invalid evidence_level: {self.evidence_level}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LinearRewardWeights:
    structure_gain: float = 0.35
    expression_gain: float = 0.20
    style_gain: float = 0.15
    efficiency_gain: float = 0.10
    error_cost: float = 0.45
    unnecessary_mod_cost: float = 0.20


def score_decision_candidate(
    features: dict[str, float],
    *,
    weights: LinearRewardWeights | None = None,
) -> float:
    """Compute candidate reward R(s, a) per Ch. 7."""
    w = weights or LinearRewardWeights()
    return round(
        w.structure_gain * float(features.get("structure_gain", 0.0))
        + w.expression_gain * float(features.get("expression_gain", 0.0))
        + w.style_gain * float(features.get("style_gain", 0.0))
        + w.efficiency_gain * float(features.get("efficiency_gain", 0.0))
        - w.error_cost * float(features.get("error_cost", 0.0))
        - w.unnecessary_mod_cost * float(features.get("unnecessary_mod_cost", 0.0)),
        6,
    )


def rank_decision_hypotheses(
    hypotheses: list[DecisionHypothesis],
    context: dict[str, Any],
    *,
    temperature: float = 0.5,
) -> list[dict[str, Any]]:
    """Bayesian + softmax multi-hypothesis ranking preserving competing explanations."""
    if not hypotheses:
        return []
    temp = max(1e-3, float(temperature))
    raw_scores: list[tuple[DecisionHypothesis, float]] = []
    obj_type = str(context.get("object_type", ""))
    stage = str(context.get("stage", ""))
    ctx_features = context.get("reward_features", {})

    for hyp in hypotheses:
        if hyp.evidence_level == "REJECTED":
            continue
        match_bonus = 0.0
        if obj_type and obj_type in hyp.applicable_objects:
            match_bonus += 0.25
        if stage and stage in hyp.applicable_stages:
            match_bonus += 0.25
        # Laplace-smoothed cross-video likelihood
        empirical = (hyp.cross_video_support + 1.0) / (hyp.cross_video_total + 2.0)
        reward = score_decision_candidate(ctx_features.get(hyp.hypothesis_id, {}))
        score = math.log(max(1e-4, hyp.prior_prob * empirical)) + match_bonus + reward
        raw_scores.append((hyp, score))

    if not raw_scores:
        return []
    max_s = max(s for _, s in raw_scores)
    exps = [math.exp((s - max_s) / temp) for _, s in raw_scores]
    z = sum(exps) or 1.0
    ranked = [
        {
            "hypothesis_id": hyp.hypothesis_id,
            "decision_label": hyp.decision_label,
            "evidence_level": hyp.evidence_level,
            "posterior_prob": round(e / z, 5),
            "raw_score": round(s, 5),
            "candidate_techniques": list(hyp.candidate_techniques),
        }
        for (hyp, s), e in zip(raw_scores, exps)
    ]
    ranked.sort(key=lambda item: item["posterior_prob"], reverse=True)
    return ranked
