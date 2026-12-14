"""M4 Krita 5.2 Desktop Execution Backend & X11 Screen Recorder (Spec Section 9.2).

Upgrades over baseline:
- Prepares optional `krita_verify_ref.bin` (`[target_dark_u8, highlight_guard_u8]` per pixel) from
  M1 separated layers when `analysis_dir` is provided or inferred alongside `plan_path`, enabling
  Krita 5.2's embedded `/usr/bin/python3` plugin to run **real mid-session live canvas readback,
  highlight-spill erase, and under-inked restroke closed-loop correction** without requiring NumPy
  inside system Python!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.m4_uinput_tablet import probe_uinput_capability

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_krita_plugin_installed(profile_home: Path | None = None) -> None:
    profile_home = profile_home if profile_home is not None else Path.home()
    pykrita_dir = profile_home / ".local" / "share" / "krita" / "pykrita"
    pykrita_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ohd_probe", "kritapykrita_ohd_probe.desktop", "ohd_probe.desktop"):
        sp = pykrita_dir / stale
        if sp.is_symlink() or sp.is_file():
            sp.unlink()
        elif sp.is_dir():
            shutil.rmtree(sp)

    src_desktop = REPO_ROOT / "krita_plugin" / "kritapykrita_openhanddraw_bridge.desktop"
    src_pkg = REPO_ROOT / "krita_plugin" / "openhanddraw_bridge"

    dst_desktop = pykrita_dir / "kritapykrita_openhanddraw_bridge.desktop"
    dst_pkg = pykrita_dir / "openhanddraw_bridge"

    shutil.copy2(src_desktop, dst_desktop)
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg)

    kritarc = profile_home / ".config" / "kritarc"
    kritarc.parent.mkdir(parents=True, exist_ok=True)
    text = kritarc.read_text(encoding="utf-8") if kritarc.exists() else ""
    if "[python]" not in text:
        text += "\n[python]\nenable_openhanddraw_bridge=true\n"
    elif "enable_openhanddraw_bridge=true" not in text:
        text = text.replace("[python]", "[python]\nenable_openhanddraw_bridge=true")
    kritarc.write_text(text, encoding="utf-8")


def _prepare_live_verify_ref_bin(plan_p: Path, out_p: Path, analysis_dir: Path | None) -> str | None:
    """Export compact 2-byte/pixel `[target_dark_u8, highlight_guard_u8]` map for live Krita VERIFY_REGION."""
    cand_dirs: list[Path] = []
    if analysis_dir is not None:
        cand_dirs.append(Path(analysis_dir))
    cand_dirs.append(plan_p.parent.parent / "analysis")
    cand_dirs.append(REPO_ROOT / "outputs" / "p4" / "dev_ref_01")

    plan_doc = json.loads(plan_p.read_text(encoding="utf-8"))
    cw = int(plan_doc["canvas"]["width_px"])
    ch = int(plan_doc["canvas"]["height_px"])
    src_sha = plan_doc.get("source_sha256", "")

    chosen: Path | None = None
    for d in cand_dirs:
        ir_f = d / "artwork_ir.json"
        if ir_f.exists() and (d / "lineart_mul.png").exists() and (d / "shading_mul.png").exists():
            ir_d = json.loads(ir_f.read_text(encoding="utf-8"))
            if (
                int(ir_d["canvas"]["width_px"]) == cw
                and int(ir_d["canvas"]["height_px"]) == ch
                and (not src_sha or ir_d.get("source_sha256") == src_sha)
            ):
                chosen = d
                break
    if chosen is None:
        return None

    l_bgr = cv2.imread(str(chosen / "lineart_mul.png"), cv2.IMREAD_COLOR)
    s_bgr = cv2.imread(str(chosen / "shading_mul.png"), cv2.IMREAD_COLOR)
    if l_bgr is None or s_bgr is None or l_bgr.shape[:2] != (ch, cw):
        return None

    trans = (cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0) * (
        cv2.cvtColor(s_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    )
    lum = 0.299 * trans[:, :, 0] + 0.587 * trans[:, :, 1] + 0.114 * trans[:, :, 2]
    td_u8 = np.round(np.clip(1.0 - lum, 0.0, 1.0) * 255.0).astype(np.uint8)

    hg_f = chosen / "highlight_guard_mask.png"
    hg_u8 = cv2.imread(str(hg_f), cv2.IMREAD_GRAYSCALE) if hg_f.exists() else np.zeros((ch, cw), dtype=np.uint8)
    if hg_u8 is None or hg_u8.shape != (ch, cw):
        hg_u8 = np.zeros((ch, cw), dtype=np.uint8)

    packed = np.stack([td_u8, hg_u8], axis=2).tobytes()
    ref_bin = out_p / "krita_verify_ref.bin"
    ref_bin.write_bytes(packed)
    return str(ref_bin)


def execute_plan_in_krita(
    plan_path: str | Path,
    out_dir: str | Path,
    record_video: bool = False,
    timeout_sec: float = 240.0,
    analysis_dir: str | Path | None = None,
    committed_action_ids: list[str] | None = None,
) -> dict[str, Any]:
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    plan_p = Path(plan_path).resolve()

    profile = out_p / ".krita_profile"
    ensure_krita_plugin_installed(profile)
    runtime_dir = profile / "runtime"
    runtime_dir.mkdir(mode=0o700, exist_ok=True)

    result_file = out_p / "krita_result.json"
    if result_file.exists():
        result_file.unlink()

    verify_bin = _prepare_live_verify_ref_bin(
        plan_p, out_p, Path(analysis_dir) if analysis_dir else None
    )

    job_desc: dict[str, Any] = {
        "plan_path": str(plan_p),
        "out_dir": str(out_p),
        "verify_ref_bin": verify_bin,
        "committed_action_ids": list(committed_action_ids or []),
    }
    job_file = out_p / "krita_job_request.json"
    job_file.write_text(json.dumps(job_desc, indent=2, ensure_ascii=False), encoding="utf-8")

    env = os.environ.copy()
    for py_var in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PYENV_VERSION", "PYENV_ROOT", "PYENV_HOOK_PATH"):
        env.pop(py_var, None)
    env["DISPLAY"] = env.get("DISPLAY", ":99")
    env["XDG_CONFIG_HOME"] = str(profile / ".config")
    env["XDG_DATA_HOME"] = str(profile / ".local" / "share")
    env["XDG_CACHE_HOME"] = str(profile / ".cache")
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["OHD_KRITA_JOB_JSON"] = str(job_file)

    wm_proc = subprocess.Popen(
        ["openbox"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.35)

    rec_proc: subprocess.Popen[bytes] | None = None
    video_path = out_p / "krita_execution_recording.mp4"
    if record_video and shutil.which("ffmpeg"):
        if video_path.exists():
            video_path.unlink()
        rec_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "x11grab",
                "-framerate",
                "15",
                "-video_size",
                "1280x1024",
                "-i",
                env["DISPLAY"],
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    krita_log = out_p / "krita_stdout_stderr.log"
    try:
        with krita_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                ["krita", "--nosplash"],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
                check=False,
            )
    finally:
        if rec_proc is not None:
            try:
                if rec_proc.stdin:
                    rec_proc.stdin.write(b"q\n")
                    rec_proc.stdin.flush()
                rec_proc.wait(timeout=6.0)
            except Exception:
                rec_proc.kill()
        wm_proc.terminate()
        try:
            wm_proc.wait(timeout=2.0)
        except Exception:
            wm_proc.kill()

    if not result_file.exists():
        raise RuntimeError(
            f"Krita exited (rc={proc.returncode}) without writing krita_result.json. Check {krita_log}."
        )
    res = json.loads(result_file.read_text(encoding="utf-8"))
    res["uinput_probe"] = probe_uinput_capability()
    if record_video and video_path.exists() and video_path.stat().st_size > 0:
        res["screen_recording_mp4"] = str(video_path)
    if res.get("status") != "OK":
        raise RuntimeError(f"Krita execution failed: {res.get('error')}")
    return res
