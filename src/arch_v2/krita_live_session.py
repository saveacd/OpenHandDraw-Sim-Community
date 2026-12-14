"""S07 & S09: Real Krita 5.1.5 Bidirectional Live-Batch IPC Controller (`src/arch_v2/krita_live_session.py`)."""
from __future__ import annotations

import hashlib
import json
import math
import shlex
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from src.arch_v2.capture_trace import capture_trace, sample_clock
from src.backends.krita_backend import ensure_krita_plugin_installed


_CAPTURE_FPS = 15


def validate_brush_readbacks(event: dict[str, Any]) -> None:
    readings = event.get("brush_readbacks")
    if not isinstance(readings, list) or len(readings) != event["down_count"]:
        raise RuntimeError("Missing Krita brush readbacks")
    for brush in readings:
        if (not isinstance(brush, dict) or not isinstance(brush.get("preset"), str)
                or not brush["preset"].strip()
                or any(type(brush.get(key)) not in (int, float) or not math.isfinite(brush[key])
                       for key in ("size_px", "opacity"))
                or brush["size_px"] <= 0 or not 0 <= brush["opacity"] <= 1):
            raise RuntimeError("Invalid Krita brush readback")


def _session_command(width: int, height: int, video: Path | None, *, trace: bool = False) -> str:
    commands = ["openbox >/dev/null 2>&1 & WMPID=$!", "sleep 0.3"]
    if video is not None:
        # Preserve actual X11 capture times. CFR conversion can hide lost frames
        # or turn ordinary scheduling jitter into an apparent two-frame gap.
        logging = "verbose -nostats -debug_ts" if trace else "error"
        commands.append(
            f"ffmpeg -nostdin -loglevel {logging} -n -thread_queue_size 8 -f x11grab "
            f'-framerate {_CAPTURE_FPS} -video_size {width}x{height} -i "$DISPLAY" '
            "-fps_mode passthrough -enc_time_base 1:1000000 -c:v libx264 -threads 2 "
            "-preset ultrafast -pix_fmt yuv420p -g 30 -movflags +frag_keyframe+empty_moov+default_base_moof "
            f"{shlex.quote(str(video))} & FFPID=$!"
        )
    commands.extend(["krita --nosplash", "status=$?"])
    if video is not None:
        # ffmpeg commonly exits 255 on the requested SIGINT. An encoder
        # that already terminated cannot attest the entire session.
        commands.extend(["kill -INT $FFPID 2>/dev/null || status=1", "wait $FFPID",
                         "capture=$?", 'case "$capture" in 0|255) ;; *) status=1 ;; esac'])
    commands.extend(["kill $WMPID 2>/dev/null || true", 'exit "$status"'])
    return "; ".join(commands)


class RecordingDiscontinuity(RuntimeError):
    """Failure details use presentation order, not codec packet order."""

    def __init__(self, details: dict):
        super().__init__("Krita video has duplicate timestamps or a missing capture interval")
        self.details = details


def verify_recording_timeline(probe: dict[str, Any], ipc_log: list[dict[str, Any]]) -> dict[str, Any]:
    """Check the captured packet timeline against the dispatched pen interval.

    This verifies timing only. Continuous timestamps cannot prove image content.
    """
    try:
        stream, = probe["streams"]
        duration = float(stream["duration"])
        count = int(stream["nb_read_packets"])
        pts = sorted(float(packet["pts_time"]) for packet in probe["packets"])
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise RuntimeError("Krita recording lacks a valid packet timeline") from exc
    if (not math.isfinite(duration) or duration <= 0 or count < 2 or count != len(pts)
            or not all(math.isfinite(t) for t in pts)):
        raise RuntimeError("Invalid Krita recording packet count or duration")
    period = 1. / _CAPTURE_FPS
    gaps = np.diff(pts)
    # ffprobe reports decimal timestamps to microseconds. Compare integer
    # deltas to avoid flagging exactly 100 ms as 100.00000000002 ms.
    limit_us = round(period * 1.5 * 1e6)
    micros = [round(t * 1e6) for t in pts]
    bad = [i for i, (a, b) in enumerate(zip(micros, micros[1:])) if b <= a or b - a > limit_us]
    if bad:
        raise RecordingDiscontinuity({
            "packet_count": count, "limit_us": limit_us,
            "nonpositive_intervals": sum(micros[i + 1] <= micros[i] for i in bad),
            "over_limit_intervals": sum(micros[i + 1] > micros[i] for i in bad),
            "max_pts_gap_s": round(float(np.max(gaps)), 6),
            "intervals": [{"from_s": pts[i], "to_s": pts[i + 1],
                           "gap_us": micros[i + 1] - micros[i]} for i in bad[:64]],
            "intervals_omitted": max(0, len(bad) - 64),
        })
    span = pts[-1] - pts[0] + period
    if abs(span - duration) > period:
        raise RuntimeError("Krita recording duration disagrees with packet timestamps")
    events = [event for batch in ipc_log
              for event in batch["receipt"].get("stylus_timing", {}).values()]
    motion_span = 0.
    if events:
        motion_span = max(e["last_up_s"] for e in events) - min(e["first_down_s"] for e in events)
        if span + period < motion_span:
            raise RuntimeError("Krita video is shorter than the acknowledged stylus interval")
    return {**stream, "packet_span_s": round(span, 6), "max_pts_gap_s": round(float(np.max(gaps)), 6),
            "stylus_span_s": round(motion_span, 6), "stroke_receipts": len(events),
            "timeline_verified": True}


class RecordingRejected(RuntimeError):
    """Only raised after a successful native export and trace verification."""

    def __init__(self, result: dict, reason: str):
        super().__init__(reason)
        self.result = result


class KritaBidirectionalSession:
    """Manages a live headless Krita 5.1.5 process exchanging bounded batches & real pixel readbacks."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        width_px: int = 240,
        height_px: int = 240,
        session_id: str = "krita_live_v11",
        record_video: bool = False,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.live_dir = self.out_dir / "live_ipc" / uuid.uuid4().hex
        self.live_dir.mkdir(parents=True)
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.session_id = session_id
        self.record_video = record_video
        self._capture_clock: tuple[float, float] | None = None
        self.context = dict(context or {})
        self._batch_seq = 1
        self._canvas_revision = 0
        self._last_stylus_up_s = 0.0
        self._failed = False
        self._writer_lock = Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.ipc_log: list[dict[str, Any]] = []
        self.canvas_bgr: np.ndarray | None = None
        self.capabilities: dict[str, Any] = {}
        self.final_png = self.out_dir / "rendered_final.png"

    @property
    def frame_available(self) -> bool:
        return not self._failed and self.canvas_bgr is not None

    def start(self) -> None:
        if ((self.out_dir / "krita_result.json").exists() or self.final_png.exists()
                or (self.record_video and (self.out_dir / "krita_live_feedback_recording.mp4").exists())):
            raise FileExistsError(f"Krita output already exists in {self.out_dir}")
        profile = self.live_dir / "profile"
        ensure_krita_plugin_installed(profile)
        with (profile / ".config" / "kritarc").open("a", encoding="utf-8") as config:
            config.write("\n[General]\nuseOpenGL=false\n")
        init_plan = {
            "schema_version": "1.1",
            "job_id": self.session_id,
            "execution_mode": "knowledge_guided",
            "canvas": {"width_px": self.width_px, "height_px": self.height_px, "paper_rgb_u8": [248, 245, 238]},
            "actions": [
                {"action_id": "INIT_0", "op": "CREATE_CANVAS", "stage": "layout", "requires": []},
                *[
                    {"action_id": f"INIT_{idx}", "op": "CREATE_LAYER", "layer": layer,
                     "blend_mode": "multiply", "opacity": opacity, "stage": "layout", "requires": ["INIT_0"]}
                    for idx, (layer, opacity) in enumerate(
                        (("sketch_guides", 0.56), ("shading_wash", 1.0), ("main_lineart", 1.0)), start=1
                    )
                ],
            ],
        }
        plan_p = self.out_dir / "init_plan.json"
        plan_p.write_text(json.dumps(init_plan), encoding="utf-8")
        job_p = self.out_dir / "krita_job_request.json"
        job_p.write_text(
            json.dumps({
                "plan_path": str(plan_p),
                "out_dir": str(self.out_dir),
                "live_session_dir": str(self.live_dir),
                "session_id": self.session_id,
                "context": self.context,
            }, indent=2),
            encoding="utf-8",
        )
        runtime_dir = self.live_dir / "runtime"
        runtime_dir.mkdir(mode=0o700)
        env = os.environ.copy()
        for v in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH"):
            env.pop(v, None)
        env["HOME"] = str(profile)
        env["XDG_CONFIG_HOME"] = str(profile / ".config")
        env["XDG_DATA_HOME"] = str(profile / ".local" / "share")
        env["XDG_CACHE_HOME"] = str(profile / ".cache")
        env["PATH"] = "/usr/bin:/bin:/usr/local/bin"
        env.pop("LD_LIBRARY_PATH", None)
        env["XDG_RUNTIME_DIR"] = str(runtime_dir)
        env["OHD_KRITA_JOB_JSON"] = str(job_p)

        scr_w = max(1680, ((self.width_px + 600 + 1) // 2) * 2)
        scr_h = max(1080, ((self.height_px + 420 + 1) // 2) * 2)
        video = None
        if self.record_video:
            if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
                raise RuntimeError("Krita recording requires ffmpeg and ffprobe")
            video = self.out_dir / "krita_live_feedback_recording.mp4"
        # Verbose FFmpeg traces can be large. Enable only for controlled probes.
        trace = video is not None and os.environ.get("OHD_KRITA_CAPTURE_TRACE") == "1"
        self._capture_clock = sample_clock() if trace else None
        shell_cmd = _session_command(scr_w, scr_h, video, trace=trace)
        with (self.out_dir / "krita_process.log").open("wb") as log:
            self._proc = subprocess.Popen(
                ["xvfb-run", "-a", "-s", f"-screen 0 {scr_w}x{scr_h}x24", "sh", "-c", shell_cmd],
                env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            initial = self.command("OBSERVE", timeout_s=45.0)
            self.initial_canvas_evidence = {
                "png_sha256": initial["canvas_png_sha256"],
                "blank_paper_pixels": bool(np.all(self.canvas_bgr == [238, 245, 248])),
            }
        except BaseException:
            self.abort()
            raise

    def execute_batch(self, actions: list[dict[str, Any]], *, task_id: str,
                      state_revision: int, timeout_s: float = 35.0,
                      protected: np.ndarray | None = None) -> dict[str, Any]:
        ids = [action["action_id"] for action in actions]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate action IDs in Krita batch")
        protection = {}
        if protected is not None:
            if protected.dtype != np.bool_ or protected.shape != (self.height_px, self.width_px):
                raise ValueError("Invalid native protection mask dimensions or type")
            data = np.where(protected, np.uint8(0), np.uint8(255)).tobytes()
            digest = hashlib.sha256(data).hexdigest()
            mask_path = self.live_dir / f"selection_{digest}.bin"
            if not mask_path.exists():
                temporary = mask_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
                try:
                    temporary.write_bytes(data)
                    temporary.replace(mask_path)
                finally:
                    temporary.unlink(missing_ok=True)
            protection["ink_selection_sha256"] = digest
        return self.command("EXECUTE_BATCH", actions=actions, task_id=task_id,
                            state_revision=state_revision, timeout_s=timeout_s, **protection)

    def command(self, command: str, *, actions: list[dict[str, Any]] | None = None,
                task_id: str = "canvas", state_revision: int = 0, timeout_s: float = 35.0,
                **params: Any) -> dict[str, Any]:
        with self._writer_lock:
            return self._command(command, actions=actions or [], task_id=task_id,
                                 state_revision=state_revision, timeout_s=timeout_s, params=params)

    def _command(self, command: str, *, actions: list[dict[str, Any]], task_id: str,
                 state_revision: int, timeout_s: float, params: dict[str, Any]) -> dict[str, Any]:
        if self._failed or self._proc is None:
            raise RuntimeError("Krita session unavailable")
        stroke_ids = [action["action_id"] for action in actions
                      if action["op"] in {"DRAW_STROKE", "ERASE_STROKE"}]
        if len(set(stroke_ids)) != len(stroke_ids):
            raise ValueError("Duplicate Krita stroke IDs within a batch")
        seq = self._batch_seq
        bid = f"batch_{seq:04d}"
        identity = {"session_id": self.session_id, "batch_id": bid, "task_id": task_id,
                    "state_revision": state_revision, "canvas_revision": seq,
                    "request_id": uuid.uuid4().hex, "command": command, "context": self.context}
        msg = {**params, **identity, "actions": actions, "previous_canvas_revision": self._canvas_revision}
        tmp_p = self.live_dir / f"{bid}.json.tmp"
        tmp_p.write_text(json.dumps(msg, allow_nan=False), encoding="utf-8")
        tmp_p.replace(self.live_dir / f"{bid}.json")
        rec_p = self.live_dir / f"{bid}_receipt.json"
        result_p = self.out_dir / "krita_result.json"
        deadline = time.monotonic() + timeout_s
        rejected = False
        try:
            while not rec_p.exists():
                rc = self._proc.poll()
                if rc is not None or (result_p.exists() and command != "FINISH"):
                    result = result_p.read_text(encoding="utf-8") if result_p.exists() else ""
                    rc_val = getattr(self._proc, "returncode", rc)
                    raise RuntimeError(f"Krita exited (rc={rc_val}) while processing {bid}: {result}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for Krita receipt {rec_p}")
                time.sleep(0.025)
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            expected_status = "FINISHED" if command == "FINISH" else "BATCH_DONE"
            if rec.get("status") == "REJECTED" and all(rec.get(k) == v for k, v in identity.items()):
                self._batch_seq += 1
                rejected = True
                raise ValueError(rec["error"])
            if any(rec.get(key) != value for key, value in identity.items()) or rec.get("status") != expected_status:
                raise RuntimeError(f"Invalid Krita receipt identity or status for {bid}")
            if rec.get("executed_action_ids") != [action["action_id"] for action in actions]:
                raise RuntimeError(f"Krita action acknowledgement mismatch for {bid}")
            if rec.get("ink_selection_sha256") != params.get("ink_selection_sha256"):
                raise RuntimeError(f"Krita ink selection acknowledgement mismatch for {bid}")
            if params.get("ink_selection_sha256") is not None:
                for key in ("ink_selection_apply_ms", "ink_selection_clear_ms"):
                    value = rec.get(key)
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise RuntimeError(f"Invalid Krita ink selection timing for {bid}")
            timing = rec.get("stylus_timing", {})
            if not isinstance(timing, dict) or set(timing) != set(stroke_ids):
                raise RuntimeError(f"Krita stylus event acknowledgement mismatch for {bid}")
            # JSON member order is immaterial. A canvas restore cannot rewind the pen clock.
            last_up = self._last_stylus_up_s
            for stroke_id in stroke_ids:
                event = timing[stroke_id]
                if not isinstance(event, dict) or any(
                    type(event.get(key)) not in (int, float) or not math.isfinite(event[key]) or event[key] < 0
                    for key in ("first_down_s", "last_up_s", "elapsed_ms")
                ):
                    raise RuntimeError(f"Invalid Krita stylus timing for {bid}")
                if (type(event.get("down_count")) is not int or type(event.get("up_count")) is not int
                        or not 1 <= event["down_count"] == event["up_count"] <= 4
                        or event["last_up_s"] < event["first_down_s"]
                        or not math.isclose(event["elapsed_ms"], 1000. * (event["last_up_s"] - event["first_down_s"]),
                                            rel_tol=0., abs_tol=.01)):
                    raise RuntimeError(f"Invalid Krita stylus timing for {bid}")
                if event["first_down_s"] < last_up:
                    raise RuntimeError(f"Overlapping Krita stylus timing for {bid}")
                last_up = event["last_up_s"]
                validate_brush_readbacks(event)
            deadline_strokes = {
                action["action_id"]: action["points"][-1]["t_ms"] - action["points"][0]["t_ms"]
                for action in actions
                if action["op"] == "DRAW_STROKE" and len(action.get("points", [])) > 1
                and (action.get("provenance_params") or {}).get("native_timing_mode") == "stroke_deadlines"
            }
            for aid, planned_ms in deadline_strokes.items():
                measured = timing[aid]
                scheduled_ms = measured.get("scheduled_last_move_ms")
                if (measured.get("timing_mode") != "stroke_deadlines"
                        or type(scheduled_ms) not in (int, float)
                        or not math.isfinite(scheduled_ms)
                        or not math.isclose(scheduled_ms, planned_ms, rel_tol=0., abs_tol=1e-6)):
                    raise RuntimeError(f"Krita deadline scheduling acknowledgement missing or inconsistent for {bid}")
            duration = rec.get("actual_duration_ms")
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                raise RuntimeError(f"Invalid Krita duration for {bid}")
            png = self.final_png if command == "FINISH" else self.live_dir / f"{bid}_canvas.png"
            frame = self._read_native_frame(rec, png, final=command == "FINISH")
            capabilities = rec["capabilities"]
            if not isinstance(capabilities, dict) or "pressure" not in capabilities:
                raise RuntimeError("Invalid Krita capability declaration")
        except ValueError as exc:
            if not rejected:
                self._failed = True
                raise RuntimeError(f"Invalid Krita response for {bid}") from exc
            raise
        except BaseException:
            self._failed = True
            raise
        self._batch_seq += 1
        self._canvas_revision = seq
        self._last_stylus_up_s = last_up
        self.canvas_bgr = frame
        self.capabilities = capabilities
        self.ipc_log.append({"sent": {**identity, "n_actions": len(actions)}, "receipt": rec})
        return rec

    def _read_native_frame(self, rec: dict[str, Any], path: Path, *, final: bool) -> np.ndarray:
        w, h = self.width_px, self.height_px
        doc_w, doc_h = (w, h) if final else (max(520, w), max(380, h))
        px, py = (doc_w - w) // 2, (doc_h - h) // 2
        expected = {"pad_x": px, "pad_y": py, "orig_w": w, "orig_h": h, "doc_w": doc_w,
                    "doc_h": doc_h, "coordinate_space": "document_px", "origin": "top_left"}
        if rec.get("canvas_transform") != expected or rec.get("canvas_png") != str(path):
            raise RuntimeError("Krita canvas path or coordinate frame mismatch")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(data).hexdigest() != rec.get("canvas_png_sha256"):
            raise RuntimeError("Krita native PNG format or hash mismatch")
        raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if (raw is None or raw.dtype != np.uint8 or raw.shape not in ((doc_h, doc_w, 3), (doc_h, doc_w, 4))
                or rec.get("live_obs_bytes") != w * h * 4):
            raise RuntimeError("Krita canvas dimensions or pixel readback mismatch")
        crop = raw[py:py + h, px:px + w]
        bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA) if crop.shape[2] == 3 else crop
        if hashlib.sha256(bgra.tobytes()).hexdigest()[:16] != rec.get("live_obs_hash"):
            raise RuntimeError("Krita exported pixels differ from the live projection")
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    def finish(self, timeout_s: float = 20.0) -> dict[str, Any]:
        try:
            rec = self.command("FINISH", timeout_s=timeout_s)
            assert self._proc is not None
            if self._proc.wait(timeout=timeout_s) != 0:
                raise RuntimeError("Krita process failed during shutdown")
            res = json.loads((self.out_dir / "krita_result.json").read_text(encoding="utf-8"))
            if (res.get("status") != "OK" or res.get("rendered_png") != rec["canvas_png"]
                    or res.get("canvas_png_sha256") != rec["canvas_png_sha256"]):
                raise RuntimeError("Krita final export result mismatch")
            trace = self.out_dir / "execution.jsonl"
            if res.get("trace_jsonl") != str(trace):
                raise RuntimeError("Krita execution trace path mismatch")
            with trace.open("rb") as stream:
                res["execution_trace_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            res["initial_canvas_evidence"] = self.initial_canvas_evidence
            if self.record_video:
                video = self.out_dir / "krita_live_feedback_recording.mp4"
                res["recording"] = {"timeline_verified": False}
                try:
                    with video.open("rb") as media:
                        res["recording"]["sha256"] = hashlib.file_digest(media, "sha256").hexdigest()
                    probe = subprocess.run(
                        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                         "stream=duration,nb_read_packets:packet=pts_time", "-of", "json", str(video)],
                        check=True, capture_output=True, text=True, timeout=60,
                    )
                    if probe.stderr.strip():
                        raise RuntimeError("ffprobe reported errors in the Krita capture")
                    data = json.loads(probe.stdout)
                    if self._capture_clock is not None:
                        try:
                            diagnostic = capture_trace(
                                self.out_dir / "krita_process.log", data["packets"],
                                [batch["receipt"] for batch in self.ipc_log],
                                (self._capture_clock, sample_clock()), round(1.5e6 / _CAPTURE_FPS),
                            )
                        except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
                            diagnostic = {"status": "TRACE_UNAVAILABLE", "error": type(exc).__name__}
                        res["recording"]["capture_trace"] = diagnostic
                    res["recording"].update(verify_recording_timeline(data, self.ipc_log))
                except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
                    if isinstance(exc, RecordingDiscontinuity):
                        res["recording"]["discontinuity"] = exc.details
                    res["recording"]["error"] = str(exc)
                    raise RecordingRejected(res, str(exc)) from exc
            return res
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        import signal
        self._failed = True
        if self._proc is not None and self._proc.poll() is None:
            if (self.out_dir / "krita_result.json").exists():
                try:
                    self._proc.wait(timeout=3)
                    return
                except subprocess.TimeoutExpired:
                    pass
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._proc.wait(timeout=5)



def measure_canvas_region_darkness(png_path: str | Path, pad_x: int, pad_y: int, bbox_xywh: list[float]) -> float:
    bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x0 = max(0, int(round(pad_x + bbox_xywh[0])))
    y0 = max(0, int(round(pad_y + bbox_xywh[1])))
    x1 = min(gray.shape[1], int(round(pad_x + bbox_xywh[0] + bbox_xywh[2])))
    y1 = min(gray.shape[0], int(round(pad_y + bbox_xywh[1] + bbox_xywh[3])))
    patch = gray[y0:y1, x0:x1]
    return round(float(np.mean(np.clip(1.0 - patch / 248.0, 0.0, 1.0))), 5) if patch.size else 0.0
