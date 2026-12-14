"""Optional FFmpeg 7 x11grab diagnostics. Never substitutes for ffprobe verification."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path


def sample_clock() -> tuple[float, float]:
    """Unix minus monotonic time in seconds, and width of the sampling bracket."""
    before = time.monotonic_ns()
    wall = time.time_ns()
    after = time.monotonic_ns()
    return (wall - (before + after) // 2) / 1e9, (after - before) / 1e9


def capture_trace(log: Path, packets: list[dict], receipts: list[dict], clocks, limit_us: int) -> dict:
    """Match X11, encoder and container PTS. Clock alignment is an estimate only."""
    raw, encoded, latencies = [], [], []
    warnings = 0
    with log.open(errors="replace") as stream:
        for line in stream:
            if match := re.search(r"demuxer -> .*?type:video pkt_pts:(\d+)", line):
                raw.append(int(match[1]))
            elif match := re.search(r"encoder <- type:video frame_pts:(-?\d+) .*?time_base:1/1000000", line):
                encoded.append(int(match[1]))
            elif "muxer <-" in line:
                if match := re.search(r"latency\(total:([\d.]+)ms", line):
                    latencies.append(float(match[1]))
            if "queue blocking" in line.lower():
                warnings += 1
    pts = sorted(round(float(packet["pts_time"]) * 1e6) for packet in packets)
    counts = dict(input_frames=len(raw), encoder_frames=len(encoded), packets=len(pts),
                  queue_blocking_warnings=warnings)
    if not raw or not pts or len(raw) < len(pts) or len(encoded) != len(pts):
        return dict(counts, status="INCOMPLETE_TRACE")
    relative = [t - raw[0] for t in raw[:len(pts)]]
    if relative != encoded or relative != [t - pts[0] for t in pts]:
        return dict(counts, status="PTS_MISMATCH")
    (start, w1), (end, w2) = clocks
    aligned = (all(math.isfinite(v) for v in (start, end, w1, w2))
               and abs(end - start) <= .001 and 0 <= w1 <= .001 and 0 <= w2 <= .001)
    events = [(value["first_down_s"], value["last_up_s"], action)
              for receipt in receipts for action, value in receipt.get("stylus_timing", {}).items()]
    # A long enough movie can still start late or finish before pen-up.
    # Only matched packets count. The final captured but unencoded frame
    # must never be used to claim coverage. Clock drift is estimated only.
    coverage = {"status": "UNVERIFIED"}
    if aligned and events and all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b, _ in events):
        first = raw[0] / 1e6 - (start + end) / 2
        last = first + relative[-1] / 1e6
        lead = min(a for a, _, _ in events) - first
        tail = last - max(b for _, b, _ in events)
        uncertainty = (abs(end - start) + max(w1, w2)) / 2 + 1.e-6
        margin = min(lead, tail)
        coverage = dict(status=("OUTSIDE_MATCHED_PTS" if margin < -uncertainty else
                                "BRACKETED" if margin > uncertainty else "BOUNDARY_UNCERTAIN"),
                        first_down_lead_s=round(lead, 6), last_up_tail_s=round(tail, 6),
                        estimated_uncertainty_us=math.ceil(uncertainty * 1e6))
    gaps = []
    for i, (a, b) in enumerate(zip(relative, relative[1:])):
        if b - a <= limit_us:
            continue
        entry = {"from_packet": i, "gap_us": b - a}
        if aligned:
            base = raw[0] / 1e6 - (start + end) / 2
            lo, hi = base + a / 1e6, base + b / 1e6
            entry["overlapping_strokes"] = [key for down, up, key in events if down < hi and up > lo]
        gaps.append(entry)
    return dict(counts, status="MATCHED_INPUT_PREFIX" if len(raw) > len(pts) else "MATCHED_INPUT_PTS",
                unmatched_input_tail=len(raw) - len(pts), estimated_clock_alignment=aligned,
                mux_latency_samples=len(latencies), max_mux_latency_ms=max(latencies, default=None),
                estimated_pen_coverage=coverage, input_gaps=len(gaps), examples=gaps[:32])
