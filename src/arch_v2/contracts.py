"""Canonical data contracts for OpenHandDraw-Sim Architecture Repair V1.0 (Section 2.1)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CoordinateFrame:
    width_px: int
    height_px: int
    dpi: float = 96.0
    zoom: float = 1.0
    rotation_deg: float = 0.0
    pan_xy: tuple[float, float] = (0.0, 0.0)


@dataclass
class SceneObject:
    object_id: str
    object_type: str
    bbox_xywh: list[float]
    keypoints: dict[str, list[float] | None]
    keypoint_confidence: dict[str, float]
    confidence: float
    visible_bbox_xywh: list[float]
    parent_id: str | None = None
    occluded_by: list[str] = field(default_factory=list)
    source: str = "cpu_image_observation"
    degraded: bool = False
    degradation_reason: str | None = None


@dataclass
class SceneGraph:
    image_id: str
    source_sha256: str
    coord_frame: CoordinateFrame
    objects: list[SceneObject]
    occlusion_edges: list[tuple[str, str]]
    occlusion_conflicts_resolved: list[dict[str, Any]] = field(default_factory=list)
    domain_status: str = "IN_DOMAIN"
    degradation_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectStructureModel:
    object_id: str
    object_type: str
    model_kind: str
    local_origin_xy: list[float]
    local_scale_xy: list[float]
    local_axis_deg: float
    anchors: dict[str, Any]
    params: dict[str, Any]
    constraints: dict[str, Any]
    residual_px: float
    confidence: float
    reference_version: str


@dataclass
class StructureState:
    revision: int
    reference_version: str
    canvas_wh: tuple[int, int]
    models: dict[str, ObjectStructureModel]
    calibration_history: list[dict[str, Any]] = field(default_factory=list)
    draft_layer_visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeRule:
    rule_id: str
    version: str
    source: str
    applicable_objects: list[str]
    applicable_stages: list[str]
    applicable_media: list[str]
    preconditions: list[str]
    effect_type: str
    params: dict[str, Any]
    param_units: dict[str, str]
    param_ranges: dict[str, list[float]]
    conflict_priority: int
    confidence: float
    handler_name: str | None
    test_id: str | None = None
    unsupported_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DrawingTask:
    task_id: str
    goal: str
    region_id: str
    object_type: str
    stage: str
    dependencies: list[str]
    preconditions: list[str]
    completion_predicate: dict[str, float]
    max_retries: int = 3
    max_batch_strokes: int = 128
    status: str = "PENDING"
    retries_used: int = 0
    knowledge_refs: list[str] = field(default_factory=list)
    state_revision: int = 0
    priority_breakdown: dict[str, float] = field(default_factory=dict)
    pdl: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def feedback_patch_violation(current: dict[str, Any], proposed: dict[str, Any]) -> str | None:
    """Preserve the binding and mandatory constraints of an existing task."""
    for field in ("id", "region_refs", "authority"):
        if field in current and proposed.get(field) != current[field]:
            return f"CHANGED_{field.upper()}"
    if current.get("authority") == "REQUIRED" and "stage" in current and proposed.get("stage") != current["stage"]:
        return "CHANGED_REQUIRED_STAGE"
    constraints = proposed.get("constraints", {})
    if not isinstance(constraints, dict) or not isinstance(constraints.get("hard", []), list):
        return "INVALID_CONSTRAINTS"
    original_hard = (current.get("constraints") or {}).get("hard", [])
    if any(constraint not in constraints.get("hard", []) for constraint in original_hard):
        return "REMOVED_HARD_CONSTRAINT"
    return None


@dataclass
class StrokePlan:
    stroke_id: str
    task_id: str
    object_id: str
    stage: str
    layer: str
    geometry_source: str
    structure_revision: int
    points: list[dict[str, float]]
    brush_ref: str
    size_px: float
    color_srgb_u8: list[int]
    planned_duration_ms: float
    knowledge_refs: list[str] = field(default_factory=list)
    fallback_reason: str | None = None
    provenance_params: dict[str, Any] = field(default_factory=dict)
    opacity: float = 1.0
    op: str = "DRAW_STROKE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CanvasObservation:
    revision: int
    frame_hash: str
    coord_frame: CoordinateFrame
    region_metrics: dict[str, dict[str, float]]
    receipt: dict[str, Any]
    observed_monotonic_s: float
    valid: bool = True
    confidence: float = 1.0
    error_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionTrace:
    step_seq: int
    state_revision: int
    task_id: str | None
    candidate_ids: list[str]
    selected_id: str | None
    rejection_reasons: dict[str, str]
    params_before: dict[str, Any]
    params_after: dict[str, Any]
    action_ids: list[str]
    feedback_outcome: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
