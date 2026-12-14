"""Ch. 4.2: Canvas Stabilization & Viewport Transform Gating (`src/distillation/canvas_registration.py`).

Uses CPU ORB keypoints + RANSAC partial-affine / homography estimation + optional ECC
refinement + Kalman-smoothed transform tracking to align frames into a unified canvas
coordinate space and separate true drawing changes from zoom, pan, rotation, layer
toggles, or scene cuts (preventing viewport shifts from polluting stroke extraction).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class RegistrationResult:
    ok: bool
    event_class: str  # STABLE_DRAWING | ZOOM_CANVAS | ROTATE_CANVAS | PAN_CANVAS | LAYER_TOGGLE_OR_SCENE_CUT | REGISTRATION_FAILED
    warp_matrix_2x3: list[list[float]]
    translation_px: float
    rotation_deg: float
    scale_factor: float
    inlier_ratio: float
    median_reproj_error_px: float
    aligned_frame: np.ndarray | None = None

    def to_metadata(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("aligned_frame", None)
        return d


class CanvasStabilizer:
    """CPU-native canvas coordinate stabilizer using ORB + RANSAC + optional ECC."""

    def __init__(
        self,
        *,
        max_features: int = 800,
        ransac_reproj_thresh_px: float = 3.0,
        use_ecc_refine: bool = False,
        kalman_alpha: float = 0.35,
    ) -> None:
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ransac_thresh = float(ransac_reproj_thresh_px)
        self.use_ecc_refine = bool(use_ecc_refine)
        self.kalman_alpha = float(np.clip(kalman_alpha, 0.05, 1.0))
        self._smoothed_warp: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def register_pair(
        self,
        ref_gray: np.ndarray,
        curr_gray: np.ndarray,
        *,
        roi_xywh: list[int] | None = None,
    ) -> RegistrationResult:
        """Align `curr_gray` onto `ref_gray` and classify whether viewport moved or toggled."""
        h, w = ref_gray.shape[:2]
        ox, oy = 0, 0
        if roi_xywh is not None and len(roi_xywh) == 4 and roi_xywh[2] > 16 and roi_xywh[3] > 16:
            rx, ry, rw, rh = [int(v) for v in roi_xywh]
            ox, oy = max(0, rx), max(0, ry)
            ref_crop = ref_gray[oy:min(h, ry + rh), ox:min(w, rx + rw)]
            curr_crop = curr_gray[oy:min(h, ry + rh), ox:min(w, rx + rw)]
        else:
            ref_crop, curr_crop = ref_gray, curr_gray

        raw_diff = np.abs(curr_crop.astype(np.float32) - ref_crop.astype(np.float32))
        changed_mask = raw_diff > 14.0
        changed_px = int(changed_mask.sum())
        changed_frac = float(changed_mask.mean())

        # True zero-change fast-path only (never skip motion check on sparse canvases)
        if changed_px == 0:
            ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            return RegistrationResult(
                ok=True,
                event_class="STABLE_DRAWING",
                warp_matrix_2x3=ident.tolist(),
                translation_px=0.0,
                rotation_deg=0.0,
                scale_factor=1.0,
                inlier_ratio=1.0,
                median_reproj_error_px=0.0,
                aligned_frame=curr_gray.copy(),
            )

        # Phase-correlation check on inverted ink intensity: catches pure pan even on sparse
        # single-line canvases where changed_frac is tiny and ORB finds too few keypoints.
        ref_ink = np.maximum(0.0, 255.0 - ref_crop.astype(np.float32))
        curr_ink = np.maximum(0.0, 255.0 - curr_crop.astype(np.float32))
        if ref_ink.shape[0] >= 16 and ref_ink.shape[1] >= 16 and float(ref_ink.max()) > 14.0 and float(curr_ink.max()) > 14.0:
            (pc_dx, pc_dy), pc_resp = cv2.phaseCorrelate(curr_ink, ref_ink)
            pc_shift = float(math.hypot(pc_dx, pc_dy))
            if pc_shift >= 2.0 and pc_resp >= 0.25:
                # phaseCorrelate(src1, src2) returns shift to move src1 onto src2
                pc_warp_crop = np.array([[1.0, 0.0, pc_dx], [0.0, 1.0, pc_dy]], dtype=np.float64)
                warped_crop = cv2.warpAffine(
                    curr_crop, pc_warp_crop.astype(np.float32),
                    (ref_crop.shape[1], ref_crop.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                warped_changed_px = int((np.abs(warped_crop.astype(np.float32) - ref_crop.astype(np.float32)) > 14.0).sum())
                # If pure translation explains the majority of changed pixels, classify as PAN_CANVAS
                if warped_changed_px <= max(4, int(0.35 * changed_px)):
                    # Pure translation has A = I, so (I - A) * o = 0 -> same warp in full image coords
                    aligned = cv2.warpAffine(
                        curr_gray, pc_warp_crop.astype(np.float32), (w, h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                    self._smoothed_warp = (1.0 - self.kalman_alpha) * self._smoothed_warp + self.kalman_alpha * pc_warp_crop
                    ev = "PAN_CANVAS" if pc_shift >= 4.0 else "STABLE_DRAWING"
                    return RegistrationResult(
                        ok=True,
                        event_class=ev,
                        warp_matrix_2x3=[[round(float(v), 6) for v in row] for row in pc_warp_crop],
                        translation_px=round(pc_shift, 3),
                        rotation_deg=0.0,
                        scale_factor=1.0,
                        inlier_ratio=round(float(np.clip(pc_resp, 0.0, 1.0)), 4),
                        median_reproj_error_px=0.5,
                        aligned_frame=aligned,
                    )

        kp1, des1 = self.orb.detectAndCompute(ref_crop, None)
        kp2, des2 = self.orb.detectAndCompute(curr_crop, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            # Small local ink addition on a static sparse canvas (not explained by translation)
            if changed_frac < 0.045:
                ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
                return RegistrationResult(
                    ok=True,
                    event_class="STABLE_DRAWING",
                    warp_matrix_2x3=ident.tolist(),
                    translation_px=0.0,
                    rotation_deg=0.0,
                    scale_factor=1.0,
                    inlier_ratio=1.0,
                    median_reproj_error_px=0.0,
                    aligned_frame=curr_gray.copy(),
                )
            # Large global change without trackable texture -> layer toggle or scene cut
            return RegistrationResult(
                ok=False,
                event_class="LAYER_TOGGLE_OR_SCENE_CUT" if changed_frac > 0.20 else "REGISTRATION_FAILED",
                warp_matrix_2x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                translation_px=0.0,
                rotation_deg=0.0,
                scale_factor=1.0,
                inlier_ratio=0.0,
                median_reproj_error_px=999.0,
                aligned_frame=None,
            )

        matches = sorted(self.matcher.match(des1, des2), key=lambda m: m.distance)
        good = matches[: max(16, min(len(matches), 120))]
        if len(good) < 6:
            if changed_frac < 0.045:
                ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
                return RegistrationResult(
                    ok=True,
                    event_class="STABLE_DRAWING",
                    warp_matrix_2x3=ident.tolist(),
                    translation_px=0.0,
                    rotation_deg=0.0,
                    scale_factor=1.0,
                    inlier_ratio=1.0,
                    median_reproj_error_px=0.0,
                    aligned_frame=curr_gray.copy(),
                )
            return RegistrationResult(
                ok=False,
                event_class="REGISTRATION_FAILED",
                warp_matrix_2x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                translation_px=0.0,
                rotation_deg=0.0,
                scale_factor=1.0,
                inlier_ratio=0.0,
                median_reproj_error_px=999.0,
                aligned_frame=None,
            )

        pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_curr = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inliers = cv2.estimateAffinePartial2D(
            pts_curr, pts_ref, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh,
        )
        if M is None or inliers is None or int(inliers.sum()) < 4:
            return RegistrationResult(
                ok=False,
                event_class="LAYER_TOGGLE_OR_SCENE_CUT" if changed_frac > 0.25 else "REGISTRATION_FAILED",
                warp_matrix_2x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                translation_px=0.0,
                rotation_deg=0.0,
                scale_factor=1.0,
                inlier_ratio=0.0,
                median_reproj_error_px=999.0,
                aligned_frame=None,
            )

        inlier_mask = inliers.ravel().astype(bool)
        inlier_ratio = float(inlier_mask.mean())
        p_c = pts_curr[inlier_mask].reshape(-1, 2)
        p_r = pts_ref[inlier_mask].reshape(-1, 2)

        warp_crop = M.astype(np.float64)
        pred = (p_c @ warp_crop[:, :2].T) + warp_crop[:, 2]
        reproj_errs = np.linalg.norm(pred - p_r, axis=1)
        med_err = float(np.median(reproj_errs)) if reproj_errs.size else 999.0

        scale = float(math.hypot(warp_crop[0, 0], warp_crop[1, 0]))
        rot_deg = float(math.degrees(math.atan2(warp_crop[1, 0], warp_crop[0, 0])))

        if self.use_ecc_refine and med_err <= 2.5 and abs(scale - 1.0) < 0.25 and abs(rot_deg) < 20.0:
            try:
                # findTransformECC(template, input, warpMatrix) returns warp mapping template -> input
                # when used with WARP_INVERSE_MAP; passing (curr_crop, ref_crop) yields curr -> ref directly.
                ecc_warp = warp_crop.astype(np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
                cv2.findTransformECC(curr_crop, ref_crop, ecc_warp, cv2.MOTION_EUCLIDEAN, criteria)
                warp_crop = ecc_warp.astype(np.float64)
                # Re-evaluate error and decomposed transform after ECC refinement
                pred = (p_c @ warp_crop[:, :2].T) + warp_crop[:, 2]
                reproj_errs = np.linalg.norm(pred - p_r, axis=1)
                med_err = float(np.median(reproj_errs)) if reproj_errs.size else 999.0
                scale = float(math.hypot(warp_crop[0, 0], warp_crop[1, 0]))
                rot_deg = float(math.degrees(math.atan2(warp_crop[1, 0], warp_crop[0, 0])))
            except cv2.error:
                pass

        # Convert crop-local affine transform to full-image coordinates:
        # p_r_full = A @ p_c_full + (t_crop + (I - A) @ o)
        warp = warp_crop.copy()
        if ox != 0 or oy != 0:
            origin = np.array([float(ox), float(oy)], dtype=np.float64)
            warp[:, 2] = warp_crop[:, 2] + (np.eye(2, dtype=np.float64) - warp_crop[:, :2]) @ origin

        trans_px = float(math.hypot(warp_crop[0, 2], warp_crop[1, 2]))

        # Exponential Kalman smoothing for steady transforms
        self._smoothed_warp = (1.0 - self.kalman_alpha) * self._smoothed_warp + self.kalman_alpha * warp

        aligned = cv2.warpAffine(
            curr_gray, warp.astype(np.float32), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        aligned_diff_frac = float(np.mean(np.abs(aligned.astype(np.float32) - ref_gray.astype(np.float32)) > 14.0))

        # Classify event honestly per Ch. 4.2
        if med_err > 4.0 or inlier_ratio < 0.25:
            event_class = "REGISTRATION_FAILED"
            ok = False
        elif abs(scale - 1.0) >= 0.03:
            event_class = "ZOOM_CANVAS"
            ok = True
        elif abs(rot_deg) >= 1.5:
            event_class = "ROTATE_CANVAS"
            ok = True
        elif trans_px >= 4.0:
            event_class = "PAN_CANVAS"
            ok = True
        elif aligned_diff_frac > 0.25:
            event_class = "LAYER_TOGGLE_OR_SCENE_CUT"
            ok = False
        else:
            event_class = "STABLE_DRAWING"
            ok = True

        return RegistrationResult(
            ok=ok,
            event_class=event_class,
            warp_matrix_2x3=[[round(float(v), 6) for v in row] for row in warp],
            translation_px=round(trans_px, 3),
            rotation_deg=round(rot_deg, 3),
            scale_factor=round(scale, 4),
            inlier_ratio=round(inlier_ratio, 4),
            median_reproj_error_px=round(med_err, 4),
            aligned_frame=aligned if ok else None,
        )
