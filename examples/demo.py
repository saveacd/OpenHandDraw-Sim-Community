"""Generate a jellyfish, freeze a local plan and execute it on the CPU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.v2.v2_production_runner import run_v2_llm_guided_production as run


def jellyfish():
    canvas = np.full((420, 380), 255, np.uint8)

    def line(x, y, width=1, ink=35):
        pts = np.column_stack([x, y]).round().astype(np.int32)
        cv2.polylines(canvas, [pts], False, ink, width, cv2.LINE_AA)

    t = np.linspace(0, 1, 220)
    a = np.pi * t
    for i, length in enumerate([132, 188, 161, 225, 182, 209, 150, 192, 116]):
        x = 100 + 21*i + 16*np.sin(8*t + 0.46*i)*t + 32*t*t
        y = 151 + length*t
        line(x, y, 1 + (i % 3 == 1))
        if i in (2, 4, 6):
            line(x+5+3*np.sin(39*t), y, ink=80)
    line(184-110*np.cos(a), 149-107*np.sin(a), 2)
    for k in [-0.73, -0.38, 0.38, 0.73]:
        line(184+110*k*np.sin(a/2), 50+95*(1-np.cos(a/2)), ink=88)
    for d in [0, 10]:
        line(74+220*t, 149+d+8*np.sin(7*a)**2-9*np.sin(a), 2 if not d else 1)
    for i in range(12):
        x = 87+3*i
        y = 149-107*np.sqrt(1-((x-184)/110)**2)
        line([x, x-5], [y+10, y+22], ink=95)
    for x, y, r in [(48, 120, 6), (63, 83, 11), (80, 54, 3), (294, 66, 7),
                    (315, 211, 12), (337, 177, 5), (74, 259, 7), (89, 300, 3)]:
        cv2.circle(canvas, (x, y), r, 45, 1, cv2.LINE_AA)
        if r >= 7:
            cv2.ellipse(canvas, (x, y), (r-3, r-3), 0, 192, 250, 80, 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/jellyfish"))
    args = parser.parse_args()
    if args.image and not args.image.is_file():
        parser.error("Image not found")
    out = args.out
    if out.exists():
        parser.error("Choose a new --out directory to preserve previous results")
    out.mkdir(parents=True)
    image = args.image or out / "reference.png"
    if not args.image and not cv2.imwrite(str(image), jellyfish()):
        raise OSError(image)
    options = dict(image_path=image, backend="cpu", reference_scope="geometry_only",
                   strategy_override="direct_contour_focal_first", release_id=None,
                   use_cognitive_knowledge=False, use_execution_knowledge=False,
                   runtime_rescue=False, freeze_grounding=True)
    prep = out / "prepare"
    plan = run(**options, out_dir=prep, planner_mode="plan_only")
    if not plan["ok"]:
        raise RuntimeError(plan["terminal_status"])
    contract = out / "plan.json"
    contract.write_text(json.dumps(plan["plan_result"]["contract"], indent=2), encoding="utf-8")
    result = run(**options, out_dir=out, planner_mode="cached_plan",
                 analysis_dir=prep / "analysis", cached_plan_path=contract)
    if "executed_actions" not in result:
        raise RuntimeError(result.get("terminal_status", "Execution failed"))
    actions = result["executed_actions"]
    (out / "actions.json").write_text(json.dumps(actions), encoding="utf-8")
    print(result["summary"]["terminal_status"], len(actions), "actions", result["rendered_png"])


if __name__ == "__main__":
    main()
