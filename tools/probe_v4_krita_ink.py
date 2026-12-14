"""Run a two-pass factorial ink-response probe on a blank native Krita canvas."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.v2.v2_production_runner import KritaLiveCanvasAdapter


def _conditions(*, crossover=False, validation=False):
    # The default keeps the preset fixed. The crossover arm varies the preset as well.
    widths = (1.62, 1.63) if crossover else (2., 5.)
    if validation:
        rows = list(itertools.product((36, 84), widths, (.45, .75), (160, 280), (.5, .7)))
    else:
        rows = list(itertools.product((24, 96), widths, (.35, .85), (120, 360), (.4, .8)))
    np.random.default_rng(42).shuffle(rows)
    return rows


def _actions(rows, repeat):
    actions = []
    for i, (length, width, opacity, speed, pressure) in enumerate(rows):
        points = [dict(x=32. + dx, y=14. + i * 17, pressure=pressure, t_ms=1000. * dx / speed)
                  for dx in range(0, length + 1, 4)]
        actions.append(dict(action_id=f"probe_{repeat}_{i}", op="DRAW_STROKE", layer="main_lineart",
                            size_px=width, brush_ref="pencil_hb_calibrated", color_srgb_u8=[24] * 3,
                            opacity=opacity, points=points, planned_duration_ms=points[-1]["t_ms"],
                            provenance_params={"native_timing_mode": "stroke_deadlines"}))
    return actions


def run_probe(out: Path, *, crossover=False, validation=False, calibrated=False):
    out.mkdir(parents=True, exist_ok=False)
    rows = _conditions(crossover=crossover, validation=validation)
    adapter = KritaLiveCanvasAdapter(1024, 571, out_dir=out, session_id="native_ink_response",
                                     context={"hb_nib_calibration": "v1"} if calibrated else {})
    try:
        preset = adapter.session.capabilities["brush_presets"]["pencil_hb_calibrated"]
        if preset != "c) Pencil-2":
            raise RuntimeError("Calibration requires the Pencil-2 preset")
        initial = adapter.current_darkness()
        before = initial
        readings = []
        for repeat in (1, 2):
            actions = _actions(rows, repeat)
            receipt = adapter.execute_bounded_batch(actions)
            if receipt["executed_ids"] != [a["action_id"] for a in actions]:
                raise RuntimeError("Incomplete calibration batch")
            after = adapter.current_darkness()
            native = adapter.krita_receipts[-1]
            for row, action in zip(rows, actions):
                length, width, opacity, speed, pressure = row
                y = int(action["points"][0]["y"])
                roi = np.s_[y-8:y+9, 24:41+length]
                timing = native["stylus_timing"][action["action_id"]]
                if timing.get("timing_mode") != "stroke_deadlines" or timing["elapsed_ms"] <= 0:
                    raise RuntimeError("Missing measured pen interval")
                brush, = timing["brush_readbacks"]
                expected = "b) Basic-1" if width <= 1.62 else preset
                if brush["preset"] != expected:
                    raise RuntimeError(f"Expected {expected}, got {brush}")
                ink = after[roi] - initial[roi]
                readings.append(dict(brush=brush, length_px=length, width_px=width, opacity=opacity, pressure=pressure,
                                     speed_px_s=speed, pass_no=repeat, action_id=action["action_id"],
                                     observed_px_s=1000 * length / timing["elapsed_ms"],
                                     cumulative_ink_per_px=float(ink.sum(dtype=np.float64) / length),
                                     delta_ink_per_px=float((after[roi]-before[roi]).sum(dtype=np.float64) / length),
                                     visible_area_per_px=float(np.count_nonzero(ink > .06) / length),
                                     canvas_sha256=native["canvas_png_sha256"]))
            before = after
        result = adapter.close()
        evidence = dict(nominal_preset=preset, crossover=crossover, calibrated=calibrated,
                        validation=validation, layer="main_lineart", canvas_wh=[1024, 571],
                        pressure_mode=result["pressure_delivery_mode"],
                        kernel_pressure=result["real_kernel_stylus_pressure_verified"],
                        version=result["krita_version"], trace_sha256=result["execution_trace_sha256"],
                        readings=readings)
        (out / "ink_response.json").write_text(json.dumps(evidence, indent=2))
        return evidence
    finally:
        adapter.session.abort()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--crossover", action="store_true", help="Probe Basic-1 to Pencil-2 at 1.62/1.63px")
    parser.add_argument("--validation", action="store_true", help="Use disjoint length, pressure, speed and opacity")
    parser.add_argument("--calibrated", action="store_true", help="Apply the experimental HB fine-nib calibration")
    args = parser.parse_args()
    run_probe(args.directory, crossover=args.crossover, validation=args.validation, calibrated=args.calibrated)
