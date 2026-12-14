"""Export a condensed replay of the default CPU demo. Requires DejaVu Sans."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter


def replay(folder):
    actions = json.loads((folder / "actions.json").read_text(encoding="utf-8"))
    reference = Image.open(folder / "reference.png").convert("RGB")
    adapter = CpuPurePencilAdapter(*reference.size)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    small = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    frames = []
    mint = "#69efce"
    for i in range(0, len(actions), 4):
        batch = actions[i:i+4]
        adapter.execute_bounded_batch(batch)
        count = i + len(batch)
        frame = Image.new("RGB", (820, 536), "#10202c")
        draw = ImageDraw.Draw(frame)
        draw.text((22, 16), "OpenHandDraw-Sim", font=bold, fill="white")
        draw.text((798, 20), f"{count:03d}  /  {len(actions)}   ACTIONS", anchor="ra", font=small, fill=mint)
        draw.text((22, 53), "01    REFERENCE", font=small, fill="#bcced6")
        draw.text((418, 53), "02    CPU REPLAY", font=small, fill=mint)
        frame.paste(reference, (22, 80))
        frame.paste(Image.fromarray(adapter.render_rgb_u8()), (418, 80))
        draw.rectangle((22, 515, 798, 519), fill="#344754")
        draw.rectangle((22, 515, 22+round(776*count/len(actions)), 519), fill=mint)
        frames.append(frame)
    if not np.array_equal(adapter.render_rgb_u8(), np.asarray(Image.open(folder / "rendered_final.png").convert("RGB"))):
        raise ValueError("Replay diverged from the original canvas")
    frames[0].save(folder / "replay.gif", save_all=True, append_images=frames[1:],
                   duration=[100]*(len(frames)-1)+[2200], loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("outputs/jellyfish"))
    replay(parser.parse_args().folder)
