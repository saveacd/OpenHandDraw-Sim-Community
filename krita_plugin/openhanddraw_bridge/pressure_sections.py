"""Spatial pressure approximation for deadline-timed mouse strokes in Krita."""
from __future__ import annotations

import math


def spatial_sections(points: list[dict]) -> list[tuple[list[dict], float]]:
    """Split at equal arc lengths, integrating piecewise-linear pressure exactly."""
    if len(points) < 2:
        raise ValueError("Pressure sections need a path")
    lengths = [math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(points, points[1:])]
    total = math.fsum(lengths)
    pressures = [float(p.get("pressure", .5)) for p in points]
    if total <= 1e-9:
        return [(points, pressures[-1])]
    # Preserve the previous 5px move / 9 sample scale without depending on
    # how many vertices happen to describe the same path.
    count = 1 if max(pressures) - min(pressures) < .18 else min(4, max(2, (math.ceil(total / 5.) + 1) // 9))
    parts = []
    current = [points[0]]
    arc = area = 0.
    for i, length in enumerate(lengths):
        a, b = points[i], points[i + 1]
        start = arc
        end = arc + length
        pressure = pressures[i]
        while length > 0 and len(parts) < count - 1:
            boundary = total * (len(parts) + 1) / count
            if boundary > end:
                break
            u = min(1., max(0., (boundary - start) / length))
            mid = pressures[i] + u * (pressures[i + 1] - pressures[i])
            split = {k: a[k] + u * (b[k] - a[k]) for k in ("x", "y", "t_ms")}
            split["pressure"] = mid
            area += (boundary - arc) * (pressure + mid) * .5
            current.append(split)
            parts.append((current, area * count / total))
            current = [split]
            area, arc, pressure = 0., boundary, mid
        area += (end - arc) * (pressure + pressures[i + 1]) * .5
        if end > arc or length == 0:
            current.append(b)
        arc = end
    parts.append((current, area * count / total))
    return parts
