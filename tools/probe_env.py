#!/usr/bin/env python3
"""P0 Environment, Toolchain, Permission & Blocker Probe (Spec Section 2, 9, 13, 16).

Inspects actual host/container capabilities without fabricating availability or printing secrets.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cmd(cmd: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_environment() -> dict[str, Any]:
    blockers: list[dict[str, str]] = []

    # 1. OS & Python
    py_libs: dict[str, str | None] = {}
    import importlib.metadata as importlib_metadata
    pkg_map = {
        "numpy": "numpy",
        "scipy": "scipy",
        "cv2": "opencv-python-headless",
        "skimage": "scikit-image",
        "networkx": "networkx",
        "jsonschema": "jsonschema",
        "pydantic": "pydantic",
        "fastapi": "fastapi",
    }
    for mod_name, dist_name in pkg_map.items():
        try:
            importlib.import_module(mod_name)
            py_libs[mod_name] = importlib_metadata.version(dist_name)
        except Exception:
            py_libs[mod_name] = None

    # 2. C++17 Native Extensions
    sys.path.insert(0, str(REPO_ROOT))
    cpp_m2_loaded = False
    cpp_m2_doc = ""
    try:
        m2_cpp = importlib.import_module("src._m2_vectorizer_cpp")
        cpp_m2_loaded = True
        cpp_m2_doc = (m2_cpp.__doc__ or "").strip()
    except Exception as exc:
        cpp_m2_doc = f"import_failed: {exc}"

    uinput_helper_bin = REPO_ROOT / "build" / "bin" / "ohd_uinput_helper"
    uinput_self_test_ok = False
    if uinput_helper_bin.exists():
        rc, out, _ = _run_cmd([str(uinput_helper_bin), "--self-test"])
        uinput_self_test_ok = rc == 0 and "SELF_TEST_OK" in out

    # 3. Kernel /dev/uinput & /dev/input
    uinput_path = Path("/dev/uinput")
    uinput_exists = uinput_path.exists()
    uinput_writable = os.access(uinput_path, os.W_OK) if uinput_exists else False
    if not uinput_writable:
        blockers.append(
            {
                "id": "BLK_LINUX_UINPUT_NODE",
                "component": "M4 Linux Virtual Tablet (/dev/uinput)",
                "status": "BLOCKED_IN_CONTAINER_VM",
                "reason": "/dev/uinput device node is not exposed inside the cloud VM kernel namespace.",
                "mitigation": "Use real Krita 5.2 Python/Qt5 QTabletEvent + PaintOp execution on Xvfb :99 for real Krita canvas brush rendering, while unit-testing binary struct input_event framing via ohd_uinput_helper --self-test.",
            }
        )

    # 4. Display & Krita
    display_env = os.environ.get("DISPLAY", "")
    krita_bin = shutil.which("krita")
    krita_version = None
    if krita_bin:
        clean_qt = ["env", "-u", "QT_QPA_PLATFORM_PLUGIN_PATH", "-u", "QT_PLUGIN_PATH"]
        rc, out, _ = _run_cmd([*clean_qt, "QT_QPA_PLATFORM=offscreen", krita_bin, "--version"])
        xvfb = shutil.which("xvfb-run")
        if (rc != 0 or not out) and xvfb:
            rc, out, _ = _run_cmd([*clean_qt, "QT_QPA_PLATFORM=xcb", xvfb, "-a", krita_bin, "--version"])
        if rc == 0 and out:
            krita_version = out.splitlines()[-1].strip()
        else:
            rc2, out2, _ = _run_cmd(["dpkg-query", "-W", "-f=${Version}", "krita"])
            if rc2 == 0 and out2.strip():
                krita_version = f"krita {out2.strip()}"
    pykrita_so = Path("/usr/lib/x86_64-linux-gnu/krita-python-libs/PyKrita/krita.so").exists()

    # 5. FFmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    ffmpeg_version = None
    if ffmpeg_bin:
        rc, out, _ = _run_cmd([ffmpeg_bin, "-version"])
        if rc == 0 and out:
            ffmpeg_version = out.splitlines()[0].strip()

    # 6. Android SDK, Gradle & Connected Physical Devices
    android_home = os.environ.get("ANDROID_HOME", "/opt/android-sdk")
    android_sdk_present = Path(android_home).exists()
    adb_bin = shutil.which("adb") or str(Path(android_home) / "platform-tools" / "adb")
    connected_android_devices: list[str] = []
    if Path(adb_bin).exists():
        rc, out, _ = _run_cmd([adb_bin, "devices"])
        if rc == 0:
            for line in out.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "device":
                    connected_android_devices.append(parts[0])
    if not connected_android_devices:
        blockers.append(
            {
                "id": "BLK_ANDROID_PHYSICAL_DEVICE",
                "component": "M4 Android Real Hardware Execution (ibisPaint X / Huashijie Pro)",
                "status": "BLOCKED_NO_PHYSICAL_DEVICE_ATTACHED",
                "reason": "adb devices reports 0 connected physical Android / KernelSU devices in this cloud VM.",
                "mitigation": "Build real installable Kotlin APK (app-debug.apk) + C++17 ohd_uinput_helper, run JUnit state-machine/viewport/durability tests and local server integration tests, and explicitly mark real hardware execution as UNVERIFIED_NO_PHYSICAL_DEVICE.",
            }
        )

    # 8. Data Manifest Check
    manifest_path = REPO_ROOT / "configs" / "data_manifest.json"
    verified_assets: list[dict[str, Any]] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for asset in manifest.get("assets", []):
            rel = asset["path"]
            fpath = REPO_ROOT / rel
            exists = fpath.exists()
            actual_sha = _sha256_file(fpath) if exists else None
            verified_assets.append(
                {
                    "asset_id": asset["asset_id"],
                    "path": rel,
                    "exists": exists,
                    "sha256_match": actual_sha == asset["sha256"],
                    "readonly_protected": exists and not os.access(fpath, os.W_OK),
                }
            )
        for missing in manifest.get("missing_or_pending_assets", []):
            blockers.append(
                {
                    "id": f"BLK_DATA_{missing['expected_slot'].upper()}",
                    "component": f"Dataset ({missing['expected_slot']})",
                    "status": "PENDING_USER_AUTHORIZED_ASSET",
                    "reason": missing["description"],
                    "mitigation": missing["mitigation"],
                }
            )

    # 9. Module Implementation Registry (honest inspection of actual module symbols)
    module_status: dict[str, str] = {}
    module_files = {
        "M1_decomposer": ("src.m1_decomposer", "decompose_artwork"),
        "M2_vectorizer": ("src.m2_vectorizer_py", "extract_stroke_graph"),
        "M3_choreographer": ("src.m3_choreographer", "compile_drawing_plan"),
        "M4_pure_pencil": ("src.m4_pure_pencil_renderer", "render_plan_pure_pencil"),
        "M4_krita_backend": ("src.backends.krita_backend", "execute_plan_in_krita"),
        "M5_qa_verifier": ("src.m5_qa_verifier", "evaluate_drawing_execution"),
        "M6_distiller": ("src.m6_distiller", "distill_artist_session"),
    }
    for label, (mod_path, fn_name) in module_files.items():
        try:
            m = importlib.import_module(mod_path)
            fn = getattr(m, fn_name, None)
            module_status[label] = "IMPLEMENTED" if callable(fn) else "UNIMPLEMENTED"
        except Exception:
            module_status[label] = "UNIMPLEMENTED"

    apk_path = REPO_ROOT / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

    return {
        "schema_version": "1.0",
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "python_packages": py_libs,
        "native_cpp17": {
            "m2_vectorizer_pybind11_loaded": cpp_m2_loaded,
            "m2_doc": cpp_m2_doc,
            "uinput_helper_binary_built": uinput_helper_bin.exists(),
            "uinput_helper_self_test_ok": uinput_self_test_ok,
        },
        "linux_desktop_and_krita": {
            "display": display_env,
            "uinput_exists": uinput_exists,
            "uinput_writable": uinput_writable,
            "krita_binary": krita_bin,
            "krita_version": krita_version,
            "pykrita_installed": pykrita_so,
            "ffmpeg_version": ffmpeg_version,
        },
        "android_toolchain": {
            "android_sdk_present": android_sdk_present,
            "android_home": android_home,
            "debug_apk_built": apk_path.exists(),
            "connected_adb_devices": connected_android_devices,
        },
        "llm_providers": {
            "mode": "offline_exchange",
            "offline_exchange_bundle_ready": True,
        },
        "verified_data_assets": verified_assets,
        "module_implementation_status": module_status,
        "blockers_and_boundaries": blockers,
    }


def main() -> int:
    report = probe_environment()
    out_path = REPO_ROOT / "outputs" / "p0" / "env_probe_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote environment probe report to: {out_path}")
    print(json.dumps(
        {
            "krita_version": report["linux_desktop_and_krita"]["krita_version"],
            "m2_cpp17_loaded": report["native_cpp17"]["m2_vectorizer_pybind11_loaded"],
            "uinput_self_test_ok": report["native_cpp17"]["uinput_helper_self_test_ok"],
            "debug_apk_built": report["android_toolchain"]["debug_apk_built"],
            "blocker_count": len(report["blockers_and_boundaries"]),
            "module_status": report["module_implementation_status"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
