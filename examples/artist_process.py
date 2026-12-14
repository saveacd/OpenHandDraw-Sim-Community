"""Compare two synthetic drawing sessions with identical final pixels, offline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.v2_deep_distiller_v3_1 import run_deep_distillation_v3_1


def recording(path, order):
    canvas = np.full((224, 384, 3), 255, np.uint8)
    t = np.linspace(0, 1, 41)
    x = 52 + 280*t
    strokes = [
        (x, 124-62*np.sin(np.pi*t), 5),
        (x, 124+32*np.sin(np.pi*t), 2),
        (192+46*np.cos(2*np.pi*t), 109+46*np.sin(2*np.pi*t), 3),
        (192+19*np.cos(2*np.pi*t), 109+19*np.sin(2*np.pi*t), 6),
    ]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (384, 224))
    if not writer.isOpened():
        raise RuntimeError("OpenCV MJPG video writer unavailable")
    frames = []
    try:
        for index in order:
            for _ in range(10):
                writer.write(canvas)
                frames.append(canvas.copy())
            xs, ys, width = strokes[index]
            points = np.column_stack([xs, ys]).round().astype(int)
            for a, b in zip(points, points[1:]):
                cv2.line(canvas, a, b, (29, 29, 29), width)
                writer.write(canvas)
                frames.append(canvas.copy())
    finally:
        writer.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/artist-process"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    sessions = []
    comparison = {}
    for name, order in [('lids', [0, 1, 2, 3]), ('iris', [2, 3, 0, 1])]:
        folder = out / name
        folder.mkdir()
        path = folder / "eye.avi"
        sessions.append(recording(path, order))
        report = run_deep_distillation_v3_1(
            video_path=path, artist_id=name, release_id="demo_" + name,
            knowledge_root=folder / "knowledge", checkpoint_dir=folder / "cache",
            report_out=folder / "report.json", use_vlm=False,
        )
        if report["status"] != "COMPLETED":
            raise RuntimeError(report["status"])
        manifest, = (folder / "cache").glob("d02_*/d02_manifest.json")
        strokes = json.loads(manifest.read_text(encoding="utf-8"))["strokes_summary"]
        comparison[name] = {
            "arc_lengths_px": [s["arc_length_px"] for s in sorted(strokes, key=lambda s: s["start_frame"])],
            "drafting_order": report["d03_summary"]["drafting_order"],
            "promoted_models": report["d05_summary"]["promoted_models_count"],
        }
    if not np.array_equal(sessions[0][-1], sessions[1][-1]):
        raise RuntimeError("Final input canvases differ")
    summary = json.dumps(comparison, indent=2)
    print(summary)
    (out / "comparison.json").write_text(summary + "\n", encoding="utf-8")
    frames = []
    for left, right in zip(*sessions):
        strip = np.full((224, 4, 3), (43, 125, 136), np.uint8)
        frames.append(Image.fromarray(np.hstack([left, strip, right])))
    frames[0].save(out / "process.gif", save_all=True, append_images=frames[1:],
                   duration=[50]*(len(frames)-1)+[1800], loop=0)


if __name__ == "__main__":
    main()
