"""M4 Android Bridge & Two-Stage Offline Task Bundle Compiler (Spec Section 9.3 & 9.5).

Compiles platform-agnostic Drawing Plan IR into device-locked Backend Plan IR + Offline Task Bundle
(without any target reference image layers that could be pasted!), and probes ADB/uinput status.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


APP_PROFILES: dict[str, dict[str, Any]] = {
    "jp.ne.ibis.ibispaintx.app": {
        "package_name": "jp.ne.ibis.ibispaintx.app",
        "display_name": "ibisPaint X (爱笔思画 X)",
        "calibration_version": "cal_ibis_v1.0",
        "supports_stylus_pressure": True,
        "pressure_gamma_correction": 0.92,
        "brush_mapping": {
            "pencil_2h_guide": "Soft Mapping Bleed_2H",
            "pencil_hb_calibrated": "Graphite Pencil_HB",
            "pencil_4b_dark": "Pencil (Graphite)_4B",
            "pencil_hatch_fine": "Pencil (#1)_Hatch",
            "watercolor_wash_soft": "Watercolor (Real)",
            "kneaded_eraser": "Eraser_Soft",
        },
        "support_matrix_status": "PRIMARY_TARGET_OFFLINE_BUNDLE_AND_APK_READY_AWAITING_PHYSICAL_DEVICE",
    },
    "net.huanci.hsjpro": {
        "package_name": "net.huanci.hsjpro",
        "display_name": "Huashijie Pro (画世界 Pro)",
        "calibration_version": "cal_hsjpro_v1.0",
        "supports_stylus_pressure": True,
        "pressure_gamma_correction": 0.96,
        "brush_mapping": {
            "pencil_2h_guide": "素描铅笔_2H",
            "pencil_hb_calibrated": "素描铅笔_HB",
            "pencil_4b_dark": "炭精条_4B",
            "pencil_hatch_fine": "排线铅笔",
            "watercolor_wash_soft": "水彩平涂",
            "kneaded_eraser": "可塑橡皮",
        },
        "support_matrix_status": "SECONDARY_TARGET_PROFILE_READY_AWAITING_PHYSICAL_DEVICE",
    },
}


def _list_adb_devices() -> list[str]:
    adb = shutil.which("adb") or "/opt/android-sdk/platform-tools/adb"
    if not Path(adb).exists():
        return []
    proc = subprocess.run([adb, "devices"], capture_output=True, text=True, check=False, timeout=6.0)
    if proc.returncode != 0:
        return []
    devices: list[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    return devices


def compile_android_backend_plan(
    drawing_plan: dict[str, Any],
    target_package: str = "jp.ne.ibis.ibispaintx.app",
) -> dict[str, Any]:
    if target_package not in APP_PROFILES:
        raise ValueError(f"Target package not in Android whitelist: {target_package}")
    prof = APP_PROFILES[target_package]
    gamma = float(prof["pressure_gamma_correction"])

    compiled_actions: list[dict[str, Any]] = []
    for act in drawing_plan.get("actions", []):
        c_act: dict[str, Any] = {
            "action_id": act["action_id"],
            "op": act["op"],
            "object_id": act.get("object_id"),
            "layer": act.get("layer"),
            "brush_ref": prof["brush_mapping"].get(act.get("brush_ref", ""), act.get("brush_ref")),
            "requires": list(act.get("requires", [])),
        }
        if "points" in act and act["points"]:
            pts_out = []
            for p in act["points"]:
                raw_pr = float(p.get("pressure", 0.5))
                cal_pr = min(1.0, max(0.0, raw_pr ** gamma))
                pts_out.append(
                    {
                        "x": round(float(p["x"]), 3),
                        "y": round(float(p["y"]), 3),
                        "pressure": round(cal_pr, 4),
                        "t_ms": int(round(float(p.get("t_ms", 0.0)))),
                        "tilt_x_deg": round(float(p.get("tilt_x_deg", 0.0)), 2),
                        "tilt_y_deg": round(float(p.get("tilt_y_deg", 0.0)), 2),
                    }
                )
            c_act["points"] = pts_out
        compiled_actions.append(c_act)

    return {
        "schema_version": "1.0",
        "job_id": drawing_plan["job_id"],
        "target_package": target_package,
        "calibration_version": prof["calibration_version"],
        "canvas_width_px": int(drawing_plan["canvas"]["width_px"]),
        "canvas_height_px": int(drawing_plan["canvas"]["height_px"]),
        "contains_target_raster_layers": False,
        "actions": compiled_actions,
    }


def package_offline_android_bundle(
    drawing_plan: dict[str, Any],
    out_dir: str | Path,
    target_package: str = "jp.ne.ibis.ibispaintx.app",
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    backend_plan = compile_android_backend_plan(drawing_plan, target_package=target_package)
    plan_bytes = json.dumps(backend_plan, indent=2, ensure_ascii=False).encode("utf-8")
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()

    plan_file = out_path / "backend_plan.json"
    plan_file.write_bytes(plan_bytes)

    prof_bytes = json.dumps(APP_PROFILES[target_package], indent=2, ensure_ascii=False).encode("utf-8")
    prof_sha = hashlib.sha256(prof_bytes).hexdigest()

    manifest = {
        "schema_version": "1.0",
        "bundle_type": "ohd_android_offline_task_bundle",
        "job_id": backend_plan["job_id"],
        "target_package": target_package,
        "calibration_version": backend_plan["calibration_version"],
        "files": {
            "backend_plan.json": plan_sha,
            "app_profile.json": prof_sha,
        },
        "security_assertions": {
            "contains_target_artwork_pixels": False,
            "contains_api_credentials": False,
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")

    bundle_zip = out_path / f"{backend_plan['job_id']}_android_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("backend_plan.json", plan_bytes)
        zf.writestr("app_profile.json", prof_bytes)
        zf.writestr("manifest.json", manifest_bytes)

    devices = _list_adb_devices()
    helper_bin = REPO_ROOT / "build" / "bin" / "ohd_uinput_helper"
    helper_self_test = False
    if helper_bin.exists():
        proc = subprocess.run([str(helper_bin), "--self-test"], capture_output=True, text=True, check=False)
        helper_self_test = proc.returncode == 0

    return {
        "backend": "android",
        "target_package": target_package,
        "backend_plan_json": str(plan_file),
        "offline_bundle_zip": str(bundle_zip),
        "plan_sha256": plan_sha,
        "connected_adb_devices": devices,
        "native_uinput_protocol_self_test_ok": helper_self_test,
        "execution_status": "READY_FOR_DEVICE_PUSH" if devices else "BLOCKED_NO_PHYSICAL_ANDROID_DEVICE",
        "real_pressure_verified_on_hardware": False,
        "support_matrix": APP_PROFILES,
    }
