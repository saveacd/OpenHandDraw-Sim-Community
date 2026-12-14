"""P02: Visual Anchor Map (VAM) & Bidirectional Spatial Binding (`src/v2/vam.py`).

Provides Set-of-Mark region indexing, exact forward/inverse coordinate transforms (mirror/scale/rotate/viewport),
100% M2 reference geometry conservation (UNKNOWN residual pool), and versioned RegionPatch binding.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.arch_v2.contracts import SceneGraph
from src.arch_v2.coverage_conserver import conserve_reference_geometry
from src.arch_v2.scene_parser import parse_reference_scene


@dataclass
class ReferenceManifest:
    image_hash: str
    width: int
    height: int
    orientation: str = "landscape"
    pixel_origin: str = "top_left"
    coordinate_version: str = "v2.0"


@dataclass
class VAMRegion:
    region_id: str
    revision: int
    semantic_type: str
    mask_hash: str
    bbox: list[float]  # [x, y, w, h] in doc pixels
    geometry_ids: list[str]
    parent_ids: list[str]
    confidence: float
    visible_status: str = "VISIBLE"
    source_object_id: str | None = None


@dataclass
class VAMAnchor:
    anchor_id: str
    region_id: str
    position_doc_px: list[float]
    uncertainty_px: float
    source: str
    revision: int


@dataclass
class VAMRelation:
    subject: str
    object: str
    type: str  # parent | adjacency | occludes
    evidence: str
    confidence: float


@dataclass
class RegionPatch:
    base_revision: int
    image_hash: str
    op: str  # RENAME | MERGE | SPLIT
    input_ids: list[str]
    new_semantic_type: str | None = None
    proposed_split_hint: str | None = None  # horizontal | vertical


@dataclass
class VisualAnchorMap:
    manifest: ReferenceManifest
    revision: int
    regions: dict[str, VAMRegion]
    anchors: dict[str, VAMAnchor]
    relations: list[VAMRelation]
    coverage_counts: dict[str, int]
    id_history: dict[str, list[str]] = field(default_factory=dict)
    _packed_region_masks: dict[str, bytes] = field(default_factory=dict, repr=False)
    _reference_paths: dict[str, list[list[float]]] = field(default_factory=dict, repr=False)

    def _region_mask(self, region_id: str) -> np.ndarray:
        pixels = self.manifest.height * self.manifest.width
        packed = np.frombuffer(self._packed_region_masks[region_id], dtype=np.uint8)
        return np.unpackbits(packed, count=pixels).reshape(self.manifest.height, self.manifest.width)

    def _set_region_mask(self, region_id: str, mask: np.ndarray) -> None:
        self._packed_region_masks[region_id] = np.packbits(mask).tobytes()
        self.regions[region_id].mask_hash = hashlib.sha256(mask.tobytes()).hexdigest()

    def binding_hash(self) -> str:
        binding = [(key, r.revision, r.source_object_id, r.mask_hash, r.geometry_ids)
                   for key, r in sorted(self.regions.items())]
        return hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": asdict(self.manifest),
            "revision": self.revision,
            "regions": {k: asdict(v) for k, v in self.regions.items()},
            "anchors": {k: asdict(v) for k, v in self.anchors.items()},
            "relations": [asdict(r) for r in self.relations],
            "coverage_counts": dict(self.coverage_counts),
            "id_history": dict(self.id_history),
        }


def transform_point_forward(
    xy: tuple[float, float],
    width: int,
    height: int,
    *,
    mirror_x: bool = False,
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    pan_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Exact document-pixel -> transformed/viewport-pixel forward transform."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Viewport scale must be positive and finite")
    x, y = float(xy[0]), float(xy[1])
    if mirror_x:
        x = (width - 1.0) - x
    cx, cy = 0.5 * width, 0.5 * height
    dx, dy = (x - cx) * scale, (y - cy) * scale
    rad = math.radians(rotation_deg)
    c, s = math.cos(rad), math.sin(rad)
    rx = dx * c - dy * s + cx * scale + pan_xy[0]
    ry = dx * s + dy * c + cy * scale + pan_xy[1]
    return (rx, ry)


def transform_point_inverse(
    xy_t: tuple[float, float],
    width: int,
    height: int,
    *,
    mirror_x: bool = False,
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    pan_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Exact inverse transform returning canonical document-pixel coordinates."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Viewport scale must be positive and finite")
    cx, cy = 0.5 * width, 0.5 * height
    rx = float(xy_t[0]) - pan_xy[0] - cx * scale
    ry = float(xy_t[1]) - pan_xy[1] - cy * scale
    rad = math.radians(-rotation_deg)
    c, s = math.cos(rad), math.sin(rad)
    dx = (rx * c - ry * s) / scale
    dy = (rx * s + ry * c) / scale
    x, y = dx + cx, dy + cy
    if mirror_x:
        x = (width - 1.0) - x
    return (x, y)


def _has_occlusion_cycle(relations: list[VAMRelation]) -> bool:
    adj: dict[str, list[str]] = {}
    for r in relations:
        if r.type == "occludes":
            adj.setdefault(r.subject, []).append(r.object)
    vis: dict[str, int] = {}

    def dfs(u: str) -> bool:
        vis[u] = 1
        for v in adj.get(u, []):
            if vis.get(v, 0) == 1:
                return True
            if vis.get(v, 0) == 0 and dfs(v):
                return True
        vis[u] = 2
        return False

    return any(vis.get(n, 0) == 0 and dfs(n) for n in list(adj.keys()))


def build_visual_anchor_map(
    image_input: str | Path | np.ndarray,
    *,
    m2_primitives: list[dict[str, Any]] | None = None,
    image_id: str | None = None,
    revision: int = 1,
    scene: SceneGraph | None = None,
    coverage: dict[str, Any] | None = None,
) -> tuple[VisualAnchorMap, np.ndarray]:
    """Build versioned VAM with stable R01..Rnn IDs, 100% M2 coverage conservation & anchor table."""
    if isinstance(image_input, np.ndarray):
        bgr = image_input.copy()
        img_hash = hashlib.sha256(bgr.tobytes()).hexdigest()
    else:
        p = Path(image_input)
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {p}")
        img_hash = hashlib.sha256(p.read_bytes()).hexdigest()

    h, w = bgr.shape[:2]
    manifest = ReferenceManifest(
        image_hash=img_hash,
        width=w,
        height=h,
        orientation=("landscape" if w >= h else "portrait"),
    )
    if scene is None:
        scene = parse_reference_scene(bgr, image_id=image_id or img_hash[:10])
    cov = coverage if coverage is not None else conserve_reference_geometry(scene, m2_primitives or [])
    foreground = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    foreground = foreground < max(0, float(np.percentile(foreground, 96)) - 18)

    def geometry_mask(primitives: list[dict[str, Any]], bbox: list[float]) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        if primitives:
            for primitive in primitives:
                points = np.rint(primitive["points_xy"]).astype(np.int32)
                cv2.polylines(mask, [points], False, 1, thickness=1, lineType=cv2.LINE_8)
        else:
            x, y, bw, bh = bbox
            x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
            x1, y1 = min(w, math.ceil(x + bw)), min(h, math.ceil(y + bh))
            if x0 < x1 and y0 < y1:
                mask[y0:y1, x0:x1] = foreground[y0:y1, x0:x1]
        return mask

    packed_masks: dict[str, bytes] = {}
    regions: dict[str, VAMRegion] = {}
    anchors: dict[str, VAMAnchor] = {}
    relations: list[VAMRelation] = []
    obj_to_rid: dict[str, str] = {}

    idx = 1
    for obj in scene.objects:
        rid = f"R{idx:02d}"
        idx += 1
        obj_to_rid[obj.object_id] = rid
        bx, by, bw, bh = [float(v) for v in obj.bbox_xywh]
        mask = geometry_mask(cov["by_region"].get(obj.object_id, []), [bx, by, bw, bh])
        packed_masks[rid] = np.packbits(mask).tobytes()
        mask_sig = hashlib.sha256(mask.tobytes()).hexdigest()
        gids = [str(p.get("stroke_id", "")) for p in cov["by_region"].get(obj.object_id, [])]
        regions[rid] = VAMRegion(
            region_id=rid,
            revision=revision,
            semantic_type=obj.object_type,
            mask_hash=mask_sig,
            bbox=[round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            geometry_ids=gids,
            parent_ids=[],
            confidence=round(float(obj.confidence), 4),
            visible_status=("DEGRADED" if obj.degraded else "VISIBLE"),
            source_object_id=obj.object_id,
        )
        for kp_name, kp_xy in (obj.keypoints or {}).items():
            if kp_xy is None or len(kp_xy) < 2:
                continue
            aid = f"A_{rid}_{kp_name}"
            anchors[aid] = VAMAnchor(
                anchor_id=aid,
                region_id=rid,
                position_doc_px=[round(float(kp_xy[0]), 2), round(float(kp_xy[1]), 2)],
                uncertainty_px=round(max(1.5, (1.0 - float(obj.keypoint_confidence.get(kp_name, 0.75))) * 12.0), 2),
                source="cpu_scene_observation",
                revision=revision,
            )

    # Bind parent & occlusion relations using stable VAM region IDs
    for obj in scene.objects:
        rid = obj_to_rid[obj.object_id]
        if obj.parent_id and obj.parent_id in obj_to_rid:
            pid = obj_to_rid[obj.parent_id]
            regions[rid].parent_ids.append(pid)
            relations.append(VAMRelation(subject=pid, object=rid, type="parent", evidence="scene_hierarchy", confidence=0.9))
    for u, v in scene.occlusion_edges:
        if u in obj_to_rid and v in obj_to_rid:
            relations.append(VAMRelation(subject=obj_to_rid[u], object=obj_to_rid[v], type="occludes", evidence="scene_overlap", confidence=0.85))

    # Conserve all unmatched M2 residual clusters into explicit UNKNOWN regions (never dropped!)
    for cid, plist in sorted(cov["residual_clusters"].items()):
        rid = f"R{idx:02d}"
        idx += 1
        bx, by, bw, bh = [float(v) for v in cov["residual_bboxes"][cid]]
        mask = geometry_mask(plist, [bx, by, bw, bh])
        packed_masks[rid] = np.packbits(mask).tobytes()
        mask_sig = hashlib.sha256(mask.tobytes()).hexdigest()
        regions[rid] = VAMRegion(
            region_id=rid,
            revision=revision,
            semantic_type="UNKNOWN_RESIDUAL",
            mask_hash=mask_sig,
            bbox=[round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            geometry_ids=[str(p.get("stroke_id", "")) for p in plist],
            parent_ids=[],
            confidence=0.50,
            visible_status="VISIBLE",
            source_object_id=cid,
        )

    vam = VisualAnchorMap(
        manifest=manifest,
        revision=revision,
        regions=regions,
        anchors=anchors,
        relations=relations,
        coverage_counts=cov["counts"],
        _packed_region_masks=packed_masks,
        _reference_paths={
            str(primitive["stroke_id"]): primitive["points_xy"]
            for groups in (cov["by_region"], cov["residual_clusters"])
            for primitives in groups.values() for primitive in primitives
        },
    )
    return vam, bgr


def apply_region_patch(vam: VisualAnchorMap, patch: RegionPatch) -> tuple[VisualAnchorMap | None, dict[str, Any]]:
    """Apply versioned RENAME / MERGE / SPLIT patch; reject stale revision, bad image_hash, or unknown IDs."""
    if patch.image_hash != vam.manifest.image_hash:
        return None, {"ok": False, "code": "IMAGE_HASH_MISMATCH"}
    if patch.base_revision != vam.revision:
        return None, {"ok": False, "code": "STALE_REGION", "expected_revision": vam.revision, "got": patch.base_revision}
    for rid in patch.input_ids:
        if rid not in vam.regions:
            return None, {"ok": False, "code": "UNKNOWN_REGION_ID", "region_id": rid}

    if not patch.input_ids or len(set(patch.input_ids)) != len(patch.input_ids):
        return None, {"ok": False, "code": "INVALID_PATCH_INPUT"}
    if patch.op in {"MERGE", "SPLIT"} and any(rid not in vam._packed_region_masks for rid in patch.input_ids):
        return None, {"ok": False, "code": "CAPABILITY_GAP_MASK_UNAVAILABLE"}

    new_vam = copy.deepcopy(vam)
    new_rev = vam.revision + 1
    new_vam.revision = new_rev
    mapping: dict[str, list[str]] = {}

    if patch.op == "RENAME":
        rid = patch.input_ids[0]
        new_vam.regions[rid].semantic_type = str(patch.new_semantic_type or new_vam.regions[rid].semantic_type)
        new_vam.regions[rid].revision = new_rev
        mapping[rid] = [rid]
    elif patch.op == "MERGE" and len(patch.input_ids) >= 2:
        regs = [new_vam.regions[r] for r in patch.input_ids]
        x0 = min(r.bbox[0] for r in regs)
        y0 = min(r.bbox[1] for r in regs)
        x1 = max(r.bbox[0] + r.bbox[2] for r in regs)
        y1 = max(r.bbox[1] + r.bbox[3] for r in regs)
        new_id = f"R{len(new_vam.regions) + 1:02d}_M{new_rev}"
        merged_mask = np.bitwise_or.reduce([new_vam._region_mask(rid) for rid in patch.input_ids])
        merged_gids = list(dict.fromkeys(g for r in regs for g in r.geometry_ids))
        for old_id in patch.input_ids:
            del new_vam.regions[old_id]
            del new_vam._packed_region_masks[old_id]
            mapping[old_id] = [new_id]
            new_vam.id_history[old_id] = [new_id]
        new_vam.regions[new_id] = VAMRegion(
            region_id=new_id,
            revision=new_rev,
            semantic_type=str(patch.new_semantic_type or regs[0].semantic_type),
            mask_hash="",
            bbox=[round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
            geometry_ids=merged_gids,
            parent_ids=[],
            confidence=round(float(np.mean([r.confidence for r in regs])), 4),
        )
        new_vam._set_region_mask(new_id, merged_mask)
    elif patch.op == "SPLIT" and len(patch.input_ids) == 1:
        old_id = patch.input_ids[0]
        orig = new_vam.regions.pop(old_id)
        bx, by, bw, bh = orig.bbox
        horiz = (patch.proposed_split_hint == "horizontal")
        id_a, id_b = f"{old_id}A", f"{old_id}B"
        bb_a = [bx, by, bw, round(bh * 0.5, 2)] if horiz else [bx, by, round(bw * 0.5, 2), bh]
        bb_b = [bx, round(by + bh * 0.5, 2), bw, round(bh * 0.5, 2)] if horiz else [round(bx + bw * 0.5, 2), by, round(bw * 0.5, 2), bh]
        axis = int(horiz)
        divider = by + bh * .5 if horiz else bx + bw * .5
        geometry = {id_a: [], id_b: []}
        for gid in orig.geometry_ids:
            points = new_vam._reference_paths.get(gid)
            if not points:
                return None, {"ok": False, "code": "CAPABILITY_GAP_GEOMETRY_UNAVAILABLE", "geometry_id": gid}
            values = [point[axis] for point in points]
            if min(values) < divider <= max(values):
                return None, {"ok": False, "code": "CAPABILITY_GAP_CROSSING_GEOMETRY", "geometry_id": gid}
            geometry[id_a if max(values) < divider else id_b].append(gid)
        left_mask = new_vam._region_mask(old_id)
        right_mask = left_mask.copy()
        divider_px = math.ceil(divider)
        if horiz:
            left_mask[divider_px:] = 0
            right_mask[:divider_px] = 0
        else:
            left_mask[:, divider_px:] = 0
            right_mask[:, :divider_px] = 0
        del new_vam._packed_region_masks[old_id]
        for nid, bb, mask in ((id_a, bb_a, left_mask), (id_b, bb_b, right_mask)):
            new_vam.regions[nid] = VAMRegion(
                region_id=nid,
                revision=new_rev,
                semantic_type=str(patch.new_semantic_type or orig.semantic_type),
                mask_hash="",
                bbox=bb,
                geometry_ids=geometry[nid],
                parent_ids=list(orig.parent_ids),
                confidence=orig.confidence,
            )
            new_vam._set_region_mask(nid, mask)
        mapping[old_id] = [id_a, id_b]
        new_vam.id_history[old_id] = [id_a, id_b]
    else:
        return None, {"ok": False, "code": "INVALID_PATCH_OP"}

    if patch.op in {"MERGE", "SPLIT"}:
        new_vam.relations = [relation for relation in new_vam.relations
                             if relation.subject in new_vam.regions and relation.object in new_vam.regions]
        new_vam.anchors = {key: anchor for key, anchor in new_vam.anchors.items()
                           if anchor.region_id in new_vam.regions}
        for region in new_vam.regions.values():
            region.parent_ids = [parent for parent in region.parent_ids if parent in new_vam.regions]

    if _has_occlusion_cycle(new_vam.relations):
        return None, {"ok": False, "code": "OCCLUSION_CYCLE_DETECTED"}

    return new_vam, {"ok": True, "new_revision": new_rev, "output_id_mapping": mapping}


def render_som_overview(bgr: np.ndarray, vam: VisualAnchorMap, out_path: str | Path | None = None) -> np.ndarray:
    """Render Set-of-Mark numbered region overview image for L1 visual grounding."""
    vis = bgr.copy()
    palette = [(40, 140, 230), (50, 180, 90), (200, 90, 60), (180, 70, 190), (40, 170, 190)]
    for i, (rid, reg) in enumerate(sorted(vam.regions.items())):
        col = palette[i % len(palette)]
        x, y, w, h = [int(round(v)) for v in reg.bbox]
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
        tag = f"{rid}:{reg.semantic_type[:8]}"
        ty = max(16, y + 14)
        cv2.rectangle(vis, (x, ty - 13), (min(vis.shape[1] - 1, x + len(tag) * 7 + 4), ty + 3), col, -1)
        cv2.putText(vis, tag, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), vis)
    return vis


_VLM_ALLOWED_TYPES = {
    "head",
    "eye",
    "nose",
    "mouth",
    "hair_clump",
    "eyewear_glasses",
    "hand",
    "attire_collar",
    "garment",
    "prop",
}


def _bbox_iou_xywh(a: list[float], b: list[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)


def refine_scene_with_vlm_grounding(
    image_path: str | Path,
    bgr: np.ndarray,
    fallback_scene: SceneGraph,
    *,
    mode: str = "economy",
    http_budget=None,
) -> tuple[SceneGraph, dict[str, Any]]:
    """Use multimodal VLM visual grounding to detect true semantic regions & bounding boxes
    on arbitrary artworks, eliminating hardcoded single-image portrait box templates.
    Falls back cleanly to `fallback_scene` if offline or API unavailable."""
    import os
    from src.arch_v2.contracts import SceneObject
    from src.v2.llm_planner import RELAY_AUDIT_FIELDS, call_multimodal_relay_planner, load_local_env

    load_local_env()
    if not (os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL")):
        return fallback_scene, {"used_vlm_grounding": False, "reason": "NO_API_CONFIG"}

    h, w = bgr.shape[:2]
    prompt = (
        "You are a precise visual semantic parser for a hand-drawn illustration/sketch. "
        "Locate ONLY the semantic objects that are ACTUALLY visually present in this image. "
        "Return JSON ONLY with key 'objects': a list of 4 to 14 objects. Each object must have:\n"
        "- 'id': short unique snake_case string (e.g. 'head_0', 'eye_left', 'eye_right', 'nose_0', 'mouth_0', "
        "'hair_clump_0', 'garment_0', 'prop_0')\n"
        "- 'type': one of ['head', 'eye', 'nose', 'mouth', 'hair_clump', 'eyewear_glasses', 'hand', 'attire_collar', 'garment', 'prop']\n"
        "- 'box_2d': [ymin, xmin, ymax, xmax] normalized integers in [0, 1000] tightly bounding that visible object.\n"
        "- 'confidence': float in [0.5, 1.0].\n"
        "STRICT RULES:\n"
        "1. Do NOT hallucinate objects that are NOT in the image.\n"
        "2. Box every object strictly at its ACTUAL visible pixel position.\n"
        "3. If a face has two visible eyes, output BOTH 'eye_left' (viewer-left) and 'eye_right' (viewer-right) tightly around each eye.\n"
        "4. Split large hair into distinct major clumps/braids (e.g. bangs, left braid, right hair) with type 'hair_clump'."
    )
    client = http_budget.call if http_budget else call_multimodal_relay_planner
    parsed, meta = client(prompt, image_paths=[image_path], mode=mode, timeout_s=35)
    relay = {k: meta.get(k) for k in RELAY_AUDIT_FIELDS}
    raw_objs = parsed.get("objects") if isinstance(parsed, dict) else None
    if not isinstance(raw_objs, list) or len(raw_objs) < 2:
        return fallback_scene, {"used_vlm_grounding": False, "relay": relay, "reason": f"VLM_EMPTY:{meta.get('status')}"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink_mask = gray < max(0, float(np.percentile(gray, 96)) - 15)

    objects: list[SceneObject] = []
    used_ids: set[str] = set()
    head_id: str | None = None

    for idx, item in enumerate(raw_objs[:16]):
        if not isinstance(item, dict):
            continue
        otype = str(item.get("type", "")).strip().lower()
        if otype not in _VLM_ALLOWED_TYPES:
            otype = "prop"
        b2d = item.get("box_2d")
        if not isinstance(b2d, list) or len(b2d) != 4:
            continue
        try:
            y0n, x0n, y1n, x1n = [float(v) for v in b2d]
        except (TypeError, ValueError):
            continue
        x0 = max(0.0, min(float(w - 2), x0n / 1000.0 * w))
        y0 = max(0.0, min(float(h - 2), y0n / 1000.0 * h))
        x1 = max(x0 + 6.0, min(float(w), x1n / 1000.0 * w))
        y1 = max(y0 + 6.0, min(float(h), y1n / 1000.0 * h))
        bw, bh = x1 - x0, y1 - y0
        if bw < 8.0 or bh < 8.0:
            continue
        # Verify genuine ink evidence inside box (reject empty-paper hallucinations)
        patch_ink = ink_mask[int(y0):int(math.ceil(y1)), int(x0):int(math.ceil(x1))]
        if patch_ink.size == 0 or float(patch_ink.mean()) < 0.004:
            continue
        oid = str(item.get("id") or f"{otype}_{idx}").strip()
        oid = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in oid) or f"{otype}_{idx}"
        base_oid = oid
        sfx = 1
        while oid in used_ids:
            oid = f"{base_oid}_{sfx}"
            sfx += 1
        used_ids.add(oid)
        conf = float(np.clip(float(item.get("confidence", 0.85)), 0.5, 0.99))
        cx, cy = x0 + 0.5 * bw, y0 + 0.5 * bh
        kps = {"center": [round(cx, 2), round(cy, 2)]}
        kp_conf = {"center": conf}
        if otype == "head" and head_id is None:
            head_id = oid
            kps["chin"] = [round(cx, 2), round(y1 - 0.08 * bh, 2)]
            kps["crown"] = [round(cx, 2), round(y0 + 0.08 * bh, 2)]
            kp_conf["chin"] = conf
            kp_conf["crown"] = conf
        # Gently pad macro non-facial boxes so overhanging hair/glasses/garment tips stay in-region
        # instead of leaking into UNKNOWN_RESIDUAL clusters (Guide Ch. 8).
        if otype in {"hair_clump", "garment", "eyewear_glasses", "hand", "attire_collar", "prop"}:
            pad_x = min(14.0, max(4.0, 0.04 * bw))
            pad_y = min(14.0, max(4.0, 0.04 * bh))
            x0 = max(0.0, x0 - pad_x)
            y0 = max(0.0, y0 - pad_y)
            x1 = min(float(w), x1 + pad_x)
            y1 = min(float(h), y1 + pad_y)
            bw, bh = x1 - x0, y1 - y0
        # Deduplicate heavily overlapping same-type boxes (IoU > 0.72)
        cand_box = [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)]
        if any(o.object_type == otype and _bbox_iou_xywh(o.bbox_xywh, cand_box) > 0.72 for o in objects):
            continue
        objects.append(
            SceneObject(
                object_id=oid,
                object_type=otype,
                bbox_xywh=cand_box,
                keypoints=kps,
                keypoint_confidence=kp_conf,
                visible_bbox_xywh=list(cand_box),
                confidence=conf,
                parent_id=None,
                occluded_by=[],
                degraded=False,
            )
        )

    if len(objects) < 2:
        return fallback_scene, {"used_vlm_grounding": False, "relay": relay, "reason": "VLM_TOO_FEW_VALID_INK_BOXES"}

    # Assign parent_id & genuine spatial occlusion edges ONLY where boxes actually overlap
    occ_edges: list[tuple[str, str]] = []
    for obj in objects:
        if head_id and obj.object_id != head_id and obj.object_type in {"eye", "nose", "mouth"}:
            obj.parent_id = head_id
    for fg in objects:
        if fg.object_type not in {"eyewear_glasses", "hair_clump", "hand"}:
            continue
        for bg in objects:
            if fg.object_id == bg.object_id:
                continue
            if fg.object_type == "eyewear_glasses" and bg.object_type in {"eye", "nose", "head"}:
                if _bbox_iou_xywh(fg.bbox_xywh, bg.bbox_xywh) > 0.08:
                    occ_edges.append((fg.object_id, bg.object_id))
                    if fg.object_id not in bg.occluded_by:
                        bg.occluded_by.append(fg.object_id)
            elif fg.object_type == "hair_clump" and bg.object_type == "head":
                if _bbox_iou_xywh(fg.bbox_xywh, bg.bbox_xywh) > 0.12:
                    occ_edges.append((fg.object_id, bg.object_id))
                    if fg.object_id not in bg.occluded_by:
                        bg.occluded_by.append(fg.object_id)

    refined = SceneGraph(
        image_id=fallback_scene.image_id,
        source_sha256=fallback_scene.source_sha256,
        coord_frame=copy.deepcopy(fallback_scene.coord_frame),
        objects=objects,
        occlusion_edges=occ_edges,
    )
    return refined, {
        "used_vlm_grounding": True, "relay": relay,
        "model": meta.get("model"),
        "latency_s": meta.get("latency_s"),
        "detected_objects": len(objects),
        "occlusion_edges": len(occ_edges),
    }
