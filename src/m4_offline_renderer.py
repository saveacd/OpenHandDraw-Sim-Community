"""M4 Diagnostic Dual-Layer Multiply Upper-Bound Baseline (Spec Section 9.1).

IMPORTANT GOVERNANCE RULE:
This module is STRICTLY a diagnostic upper-bound baseline (`diagnostic_only = True`) used ONLY in
ablation tables to quantify the theoretical decomposition ceiling vs. real brush rendering.
It MUST NEVER be used as a real drawing backend or counted toward 95/90 acceptance criteria.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def render_diagnostic_upper_bound(
    paper_png: str | Path,
    lineart_mul_png: str | Path,
    shading_mul_png: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Recompose M1 separated layers via Multiply solely to measure decomposition ceiling."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    paper_bgr = cv2.imread(str(paper_png), cv2.IMREAD_COLOR)
    line_bgr = cv2.imread(str(lineart_mul_png), cv2.IMREAD_COLOR)
    shade_bgr = cv2.imread(str(shading_mul_png), cv2.IMREAD_COLOR)
    if paper_bgr is None or line_bgr is None or shade_bgr is None:
        raise FileNotFoundError("Missing M1 separated layer PNGs for diagnostic upper-bound check.")

    p = paper_bgr.astype(np.float32) / 255.0
    l = line_bgr.astype(np.float32) / 255.0
    s = shade_bgr.astype(np.float32) / 255.0
    recomp = np.clip(p * l * s, 0.0, 1.0)
    recomp_u8 = np.round(recomp * 255.0).astype(np.uint8)

    diag_png = out_path / "diagnostic_multiply_upper_bound.png"
    cv2.imwrite(str(diag_png), recomp_u8)

    meta = {
        "backend": "diagnostic_multiply_reveal_ceiling",
        "diagnostic_only_excluded_from_acceptance": True,
        "passes_real_brush_gate": False,
        "output_png": str(diag_png),
        "notice": "DIAGNOSTIC CEILING ONLY — NOT A REAL BRUSH EXECUTION",
    }
    (out_path / "diagnostic_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return meta
