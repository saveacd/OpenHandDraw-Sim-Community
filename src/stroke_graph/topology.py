"""Subpixel Zero-Shrinkage Curve Fairing (Taubin 1995), Ridge-Crest Centering (Steger 1998),
Multi-Ribbon Restroke Decomposition & Structure-Tensor Hatching Streamlines.

Eliminates the geometric shrinkage and missing-width artifacts of naive raster skeletonization:
1. `taubin_ridge_refine_polyline`: Alternating (lambda=+0.33, mu=-0.34) zero-shrinkage fairing
   combined with subpixel image darkness crest centering (< 0.25 px centerline accuracy).
2. `expand_wide_stroke_ribbons`: Decomposes broad variable-width contours (`w > 3.6 px`, such as
   thick eyelashes, shadow turns, and dark frames) into overlapping tapered pencil restrokes
   (`复笔`) along smooth normal offsets, matching real pencil artist execution!
3. `synthesize_structure_tensor_hatching`: Generates form-following directional pencil hatching
   (`排线`) from grayscale tonal shading (`shading_mul.png`) guided by the 2D Structure Tensor
   while strictly avoiding `highlight_guard_mask`!
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

RIDGE_MODEL_VERSION = "pinned_synchronous_v1"
OWNERSHIP_MODEL_VERSION = "contained_path_v1"
RIBBON_MODEL_VERSION = "local_width_support_v2_parent"


def _bilinear_sample(img: np.ndarray, x: float, y: float) -> float:
    h, w = img.shape[:2]
    x_c = float(np.clip(x, 0.0, w - 1.001))
    y_c = float(np.clip(y, 0.0, h - 1.001))
    x0, y0 = int(x_c), int(y_c)
    fx, fy = x_c - x0, y_c - y0
    v00 = float(img[y0, x0])
    v10 = float(img[y0, min(w - 1, x0 + 1)])
    v01 = float(img[min(h - 1, y0 + 1), x0])
    v11 = float(img[min(h - 1, y0 + 1), min(w - 1, x0 + 1)])
    return (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 + (1.0 - fx) * fy * v01 + fx * fy * v11


def taubin_ridge_refine_polyline(
    xs: list[float],
    ys: list[float],
    widths: list[float],
    darkness_vals: list[float],
    darkness_map: np.ndarray,
) -> tuple[list[list[float]], list[float], list[float]]:
    """Apply zero-shrinkage Taubin fairing + normal darkness ridge centering + curvature-aware resampling."""
    n = len(xs)
    if n <= 2:
        pts = [[round(float(xs[i]), 3), round(float(ys[i]), 3)] for i in range(n)]
        return pts, [round(float(v), 3) for v in widths], [round(float(v), 4) for v in darkness_vals]

    px = np.array(xs, dtype=np.float64, copy=True)
    py = np.array(ys, dtype=np.float64, copy=True)
    ws = np.asarray(widths, dtype=np.float64)
    ds = np.array(darkness_vals, dtype=np.float64, copy=True)

    # Pin sharp corners (turning angle > 58 deg) in addition to start/end endpoints!
    pinned = np.zeros(n, dtype=bool)
    pinned[0] = True
    pinned[-1] = True
    if n >= 5:
        v1x, v1y = px[2:-2] - px[:-4], py[2:-2] - py[:-4]
        v2x, v2y = px[4:] - px[2:-2], py[4:] - py[2:-2]
        n1 = np.maximum(1e-6, np.hypot(v1x, v1y))
        n2 = np.maximum(1e-6, np.hypot(v2x, v2y))
        cos_a = (v1x * v2x + v1y * v2y) / (n1 * n2)
        pinned[2:-2] = cos_a < 0.52

    # 3 iterations of Taubin (lambda=+0.33, mu=-0.342) zero-shrinkage filter
    for _ in range(3):
        for step_w in (0.33, -0.342):
            lap_x = 0.5 * (px[:-2] + px[2:]) - px[1:-1]
            lap_y = 0.5 * (py[:-2] + py[2:]) - py[1:-1]
            mask_free = ~pinned[1:-1]
            px[1:-1][mask_free] += step_w * lap_x[mask_free]
            py[1:-1][mask_free] += step_w * lap_y[mask_free]

    # 2-pass 1-D parabolic subpixel ridge centering along normal (bounded +/- 0.65 px from faired curve)
    h, w = darkness_map.shape[:2]
    px_base, py_base = px.copy(), py.copy()
    for step_h in (0.65, 0.45):
        # A pass must use one geometry snapshot for both neighbours.
        dx = px[2:] - px[:-2]
        dy = py[2:] - py[:-2]
        for i in range(1, n - 1):
            if pinned[i]:
                continue
            tx, ty = dx[i - 1], dy[i - 1]
            tn = math.hypot(tx, ty)
            if tn < 1e-5:
                continue
            nx_u, ny_u = -ty / tn, tx / tn
            d0 = _bilinear_sample(darkness_map, px[i], py[i])
            dm = _bilinear_sample(darkness_map, px[i] - step_h * nx_u, py[i] - step_h * ny_u)
            dp = _bilinear_sample(darkness_map, px[i] + step_h * nx_u, py[i] + step_h * ny_u)
            denom = 2.0 * (dm - 2.0 * d0 + dp)
            if denom < -1e-4:  # concave-down ridge peak!
                offset = float(np.clip(step_h * (dp - dm) / (-denom), -0.45, 0.45))
                cand_x = float(np.clip(px[i] + offset * nx_u, 0.0, w - 1.0))
                cand_y = float(np.clip(py[i] + offset * ny_u, 0.0, h - 1.0))
                if math.hypot(cand_x - px_base[i], cand_y - py_base[i]) <= 0.65:
                    px[i], py[i] = cand_x, cand_y
    for i in range(1, n - 1):
        ds[i] = float(np.clip(_bilinear_sample(darkness_map, px[i], py[i]), 0.02, 1.0))

    # Curvature-preserving decimation: keep every point on tight curves, step=2 only on straight runs
    # Greedy decimation depends on traversal direction. Choose the same
    # start for either input order, then restore all channels together.
    reverse = (px[0], py[0]) > (px[-1], py[-1])
    if (px[0], py[0]) == (px[-1], py[-1]):
        coords = list(zip(px, py))
        reverse = coords > coords[::-1]
    if reverse:
        px, py, ws, ds, pinned = (v[::-1] for v in (px, py, ws, ds, pinned))
    keep = [0]
    last_k = 0
    for i in range(1, n - 1):
        if pinned[i]:
            keep.append(i)
            last_k = i
            continue
        # Check perpendicular chord deviation from segment (last_k -> i+1)
        ax, ay = px[last_k], py[last_k]
        bx, by = px[i + 1], py[i + 1]
        vx, vy = bx - ax, by - ay
        vn = math.hypot(vx, vy)
        dev = abs(vx * (py[i] - ay) - vy * (px[i] - ax)) / max(1e-5, vn)
        if dev > 0.09 or vn > 2.4:
            keep.append(i)
            last_k = i
    keep.append(n - 1)

    if reverse:
        keep.reverse()
    pts_out = [[round(float(px[i]), 3), round(float(py[i]), 3)] for i in keep]
    w_out = [round(float(ws[i]), 3) for i in keep]
    d_out = [round(float(ds[i]), 4) for i in keep]
    return pts_out, w_out, d_out


def suppress_junction_width_spikes(
    pts_xy: list[list[float]],
    widths_px: list[float],
    junction_xy: np.ndarray | None,
    mask_radius_px: float = 3.8,
    spike_ratio: float = 1.32,
    stroke_scale: float = 1.0,
) -> list[float]:
    """Mask distance-transform width spikes near T/X/Y junctions and interpolate from flanking vertices (Spec §6).

    Preserves genuinely thick strokes (e.g. upper eyelashes with flanking width >= 3.5 * stroke_scale px) while
    suppressing sqrt(2)-scale crossing blobs on thin/medium contours.
    """
    n = len(pts_xy)
    if n == 0 or junction_xy is None or len(junction_xy) == 0:
        return list(widths_px)

    thick_thresh = 3.5 * float(stroke_scale)
    ws = np.asarray(widths_px, dtype=np.float64).copy()
    pts = np.asarray(pts_xy, dtype=np.float64)
    diff = pts[:, None, :] - junction_xy[None, :, :]
    min_d = np.sqrt(np.min(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2, axis=1))
    near_junc = min_d <= np.maximum(mask_radius_px, 0.75 * ws)
    if not np.any(near_junc):
        return [round(float(v), 3) for v in ws]

    clean_idx = np.flatnonzero(~near_junc)
    if len(clean_idx) == 0:
        med_w = float(np.median(ws))
        if med_w < thick_thresh:
            ws = np.minimum(ws, max(1.0 * float(stroke_scale), med_w * 1.18))
        return [round(float(v), 3) for v in ws]

    idx_all = np.arange(n, dtype=np.float64)
    w_ref = np.interp(idx_all, clean_idx.astype(np.float64), ws[clean_idx])
    is_spike = near_junc & (w_ref < thick_thresh) & (ws > spike_ratio * w_ref)
    ws[is_spike] = w_ref[is_spike]
    return [round(float(v), 3) for v in ws]


def expand_wide_stroke_ribbons(
    pts_xy: list[list[float]],
    widths_px: list[float],
    darkness_vals: list[float],
    max_single_tip_px: float = 3.5,
    darkness_map: np.ndarray | None = None,
    stroke_scale: float = 1.0,
) -> list[tuple[list[list[float]], list[float], list[float], str]]:
    """Decompose a broad variable-width stroke (`max(w) > eff_tip_px`) into medial + offset restroke ribbons.

    Returns list of `(sub_pts_xy, sub_widths_px, sub_darkness, role_tag)`.
    """
    sc = float(stroke_scale)
    eff_tip_px = max_single_tip_px * sc
    n = len(pts_xy)
    if n < 3 or max(widths_px) <= eff_tip_px:
        return [(pts_xy, widths_px, darkness_vals, "medial")]

    # Primary medial pass carries capped physical pencil tip width
    med_cap = (max_single_tip_px + 0.5) * sc
    med_w = [min(med_cap, w) for w in widths_px]
    ribbons: list[tuple[list[list[float]], list[float], list[float], str]] = [
        (pts_xy, med_w, darkness_vals, "medial")
    ]

    # Compute smooth vertex normals
    arr = np.asarray(pts_xy, dtype=np.float64)
    tang = np.zeros_like(arr)
    tang[0] = arr[1] - arr[0]
    tang[-1] = arr[-1] - arr[-2]
    tang[1:-1] = arr[2:] - arr[:-2]
    tnorm = np.maximum(1e-6, np.hypot(tang[:, 0], tang[:, 1]))[:, None]
    tang /= tnorm
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])

    # Extract contiguous intervals where width > eff_tip_px
    wide_idx = [i for i, w in enumerate(widths_px) if w > eff_tip_px]
    if len(wide_idx) < 2:
        return ribbons

    # Build contiguous runs
    runs: list[list[int]] = []
    cur_run = [wide_idx[0]]
    for idx in wide_idx[1:]:
        if idx <= cur_run[-1] + 2:
            cur_run.extend(range(cur_run[-1] + 1, idx + 1))
        else:
            runs.append(cur_run)
            cur_run = [idx]
    runs.append(cur_run)

    two_layer_thresh = 6.8 * sc
    off_w_min = max(0.85, 1.3 * sc)
    off_w_max = 3.3 * sc

    for run in runs:
        if len(run) < 2:
            continue
        # The outer pair spans the broad run. An inner pair needs its own
        # contiguous support: one junction spike cannot double an entire line.
        layers = []
        inner = [k for k in run if widths_px[k] > two_layer_thresh]
        if inner:
            gaps = np.flatnonzero(np.diff(inner) > 1) + 1
            for segment in np.split(inner, gaps):
                # Require one tip diameter of wide support before tapering.
                # Point count alone is unstable under polyline resampling.
                segment_length = np.linalg.norm(np.diff(arr[segment], axis=0), axis=1).sum()
                if segment_length >= off_w_max:
                    layers.append((int(segment[0]), int(segment[-1]), .5))
        layers.append((run[0], run[-1], 1.))
        for start, end, frac in layers:
            # Extend one vertex for the existing endpoint taper.
            i0 = max(0, start - 1)
            i1 = min(n - 1, end + 1)
            sub_idxs = list(range(i0, i1 + 1))
            for sign in (-1.0, 1.0):
                off_pts: list[list[float]] = []
                off_w: list[float] = []
                off_d: list[float] = []
                for m_pos, k in enumerate(sub_idxs):
                    # Taper offset to 0 at run endpoints when interior to stroke
                    end_fade = 1.0
                    if m_pos == 0 and i0 > 0:
                        end_fade = 0.25
                    elif m_pos == len(sub_idxs) - 1 and i1 < n - 1:
                        end_fade = 0.25
                    # The outside edge is center offset plus half of the
                    # actual ribbon diameter, not a constant one-pixel tip.
                    ribbon_width = min(off_w_max, max(off_w_min, 0.48 * widths_px[k]))
                    excess_r = max(0.0, 0.5 * (widths_px[k] - ribbon_width)) * frac * end_fade
                    ox = float(arr[k, 0] + sign * excess_r * normals[k, 0])
                    oy = float(arr[k, 1] + sign * excess_r * normals[k, 1])
                    local_d = darkness_vals[k] * 0.84
                    if darkness_map is not None:
                        sampled = _bilinear_sample(darkness_map, ox, oy)
                        if sampled < 0.14 and excess_r > 0.2 * sc:
                            for shrink in (0.6, 0.3, 0.0):
                                cx_s = float(arr[k, 0] + sign * (excess_r * shrink) * normals[k, 0])
                                cy_s = float(arr[k, 1] + sign * (excess_r * shrink) * normals[k, 1])
                                s_try = _bilinear_sample(darkness_map, cx_s, cy_s)
                                if s_try >= 0.14 or shrink == 0.0:
                                    ox, oy, sampled = cx_s, cy_s, s_try
                                    break
                        local_d = min(darkness_vals[k] * 0.84, max(0.04, sampled * 0.90))
                    off_pts.append([round(ox, 3), round(oy, 3)])
                    off_w.append(round(ribbon_width, 3))
                    off_d.append(round(min(0.94, max(0.04, local_d)), 4))
                if darkness_map is None or float(np.mean(off_d)) >= 0.09:
                    ribbons.append((off_pts, off_w, off_d, "restroke_ribbon"))

    return ribbons


def compute_structure_tensor_field(
    shading_darkness: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local anisotropy coherence in [0, 1] and hatching tangent angle (radians) via Structure Tensor."""
    sm = cv2.GaussianBlur(shading_darkness.astype(np.float32), (5, 5), 1.0)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)

    jxx = cv2.GaussianBlur(gx * gx, (9, 9), 2.2)
    jyy = cv2.GaussianBlur(gy * gy, (9, 9), 2.2)
    jxy = cv2.GaussianBlur(gx * gy, (9, 9), 2.2)

    trace = jxx + jyy + 1e-6
    diff = jxx - jyy
    aniso = np.sqrt(diff * diff + 4.0 * jxy * jxy)
    coherence = np.clip(aniso / trace, 0.0, 1.0)

    # Gradient orientation is 0.5 * atan2(2*jxy, jxx - jyy); stroke/hatching tangent is perpendicular (+pi/2)
    grad_theta = 0.5 * np.arctan2(2.0 * jxy, diff)
    tangent_theta = grad_theta + 0.5 * math.pi
    return coherence, tangent_theta


def split_parallel_line_valleys(
    line_darkness: np.ndarray,
    ink_mask: np.ndarray,
) -> np.ndarray:
    """Steger (1998) Hessian valley-trough cutter: separates closely-spaced parallel thin strokes.

    When two 1-1.5px pencil strands run 1.5-2.5px apart, anti-aliased halos bridge `ink_mask`,
    causing naive `skeletonize` to run down the empty gap *between* strands! Cutting along positive
    principal curvature troughs (`lambda_max > thresh` where darkness is a local minimum) preserves
    each individual strand's true ridge crest!
    """
    blur = cv2.GaussianBlur(line_darkness.astype(np.float32), (3, 3), 0.65)
    dxx = cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3)
    trace = dxx + dyy
    disc = np.sqrt(np.maximum(0.0, (dxx - dyy) ** 2 + 4.0 * (dxy ** 2)))
    lambda_max = 0.5 * (trace + disc)

    local_peak = cv2.dilate(line_darkness, np.ones((3, 3), np.uint8))
    # Valley pixel: concave-up trough (`lambda_max > 0.075`) near paper background (`< 0.20`), never cutting dark eyelashes!
    is_valley = (lambda_max > 0.075) & (line_darkness < local_peak * 0.76) & (line_darkness < 0.20)
    cleaned = (ink_mask > 0) & (~is_valley)
    return cleaned.astype(np.uint8)


def synthesize_structure_tensor_hatching(
    shading_darkness: np.ndarray,
    total_trans: np.ndarray,
    paper_rgb: np.ndarray,
    highlight_guard: np.ndarray,
    line_mask: np.ndarray,
    min_shade_darkness: float = 0.058,
    stroke_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Extract form-following pencil hatching & soft grayscale/chromatic shading strokes from `shading_darkness`."""
    h, w = shading_darkness.shape
    sc = float(stroke_scale)
    min_area = max(8, int(round(24.0 * (sc ** 2))))
    min_inscribed_r = max(1.18, 1.6 * sc)
    coherence, tangent_theta = compute_structure_tensor_field(shading_darkness)

    # Keep true shading pockets intact (e.g. iris interior, chin shadow) while rejecting 1px line-edge halos via interior radius
    active_u8 = ((shading_darkness >= min_shade_darkness) & (highlight_guard == 0) & (line_mask == 0)).astype(np.uint8)
    active_dt = cv2.distanceTransform(active_u8, cv2.DIST_L2, 3)
    num_c, lbl_c, stats_c, centroids_c = cv2.connectedComponentsWithStats(active_u8, connectivity=8)

    out_strokes: list[dict[str, Any]] = []
    for cid in range(1, num_c):
        area = int(stats_c[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx, by, bw_c, bh_c, _ = stats_c[cid]
        comp = lbl_c == cid
        # Reject 1px-thin anti-aliased line halos (max inscribed radius < min_inscribed_r)
        if float(np.max(active_dt[comp])) < min_inscribed_r:
            continue
        mean_sd = float(np.mean(shading_darkness[comp]))
        rgb_med = np.median((paper_rgb[comp] * total_trans[comp]) * 255.0, axis=0)
        chroma_sp = float(np.max(rgb_med) - np.min(rgb_med)) / 255.0

        mean_coh = float(np.mean(coherence[comp]))
        th_vals = tangent_theta[comp]
        dom_theta = 0.5 * math.atan2(float(np.mean(np.sin(2.0 * th_vals))), float(np.mean(np.cos(2.0 * th_vals))))
        cx_c, cy_c = float(centroids_c[cid][0]), float(centroids_c[cid][1])

        if chroma_sp < 0.072 and (mean_coh >= 0.24 or max(bw_c, bh_c) <= 160.0 * sc):
            ux, uy = math.cos(dom_theta), math.sin(dom_theta)
            if uy < -0.15 or (abs(uy) <= 0.15 and ux < 0):
                ux, uy = -ux, -uy
            nx_p, ny_p = -uy, ux

            ys_pix, xs_pix = np.where(comp)
            if len(xs_pix) < max(4, int(round(6 * sc))):
                continue
            dx_rel = xs_pix.astype(np.float64) - cx_c
            dy_rel = ys_pix.astype(np.float64) - cy_c
            s_coord = dx_rel * ux + dy_rel * uy
            n_coord = dx_rel * nx_p + dy_rel * ny_p

            n_min, n_max = float(np.min(n_coord)), float(np.max(n_coord))
            spacing = max(1.3, min(3.5 * sc, (3.6 - 3.0 * mean_sd) * sc))
            c_u8 = [int(round(float(np.clip(v * 0.48, 28.0, 165.0)))) for v in rgb_med]
            min_span_s = max(2.2, 3.2 * sc)
            min_pts_h = max(5, int(round(7 * min(1.0, sc))))

            n_pos = n_min + 0.5 * spacing
            while n_pos <= n_max - 0.2:
                band = np.abs(n_coord - n_pos) <= 0.65 * spacing
                if np.sum(band) >= 4:
                    s_band = np.sort(s_coord[band])
                    gaps = np.where(np.diff(s_band) > max(2.0, 2.8 * sc))[0] + 1
                    for s_run in np.split(s_band, gaps):
                        if len(s_run) < max(3, int(round(4 * min(1.0, sc)))):
                            continue
                        sa, sb = float(s_run[0]), float(s_run[-1])
                        if sb - sa < min_span_s:
                            continue
                        # Sample in canvas pixels, then split every span crossing a
                        # hole or contour. Projection alone cannot certify support.
                        sv = np.linspace(sa, sb, max(2, int(math.ceil((sb - sa) * 2)) + 1))
                        xx = np.clip(cx_c + sv * ux + n_pos * nx_p, 0, w - 1)
                        yy = np.clip(cy_c + sv * uy + n_pos * ny_p, 0, h - 1)
                        valid = comp[np.rint(yy).astype(int), np.rint(xx).astype(int)]
                        boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
                        for start_i, end_i in zip(boundaries[::2], boundaries[1::2], strict=True):
                            if end_i - start_i < min_pts_h:
                                continue
                            pts_h = np.column_stack((xx[start_i:end_i], yy[start_i:end_i])).round(3).tolist()
                            d_h = [
                                round(float(np.clip(_bilinear_sample(shading_darkness, x, y) * 1.08, 0.06, 0.72)), 4)
                                for x, y in pts_h
                            ]
                            out_strokes.append({
                                "primitive_type": "VariableWidthStroke", "role": "hatching_shade",
                                "cx": float(np.mean(xx[start_i:end_i])), "cy": float(np.mean(yy[start_i:end_i])),
                                "points_xy": pts_h, "widths_px": [round(min(2.0 * sc, spacing * 0.75), 2)] * len(pts_h),
                                "darkness": d_h, "color_srgb_u8": c_u8, "confidence": 0.89,
                            })
                n_pos += spacing
        else:
            wash_u8 = [int(round(float(np.clip(v, 42.0, 235.0)))) for v in rgb_med]
            brush_sz = max(3.0, min(8.5, 0.32 * min(bw_c, bh_c)))
            step_r = max(2.2, 0.58 * brush_sz)
            yy_f = float(by) + 0.5 * step_r
            while yy_f <= float(by + bh_c) - 0.5:
                yy = min(h - 1, max(0, int(round(yy_f))))
                xs_row = np.where(comp[yy, :])[0]
                if len(xs_row) >= 3:
                    splits = np.where(np.diff(xs_row) > 1)[0] + 1
                    for run in np.split(xs_row, splits):
                        if len(run) < 3:
                            continue
                        xa, xb = float(run[0]), float(run[-1])
                        xm = 0.5 * (xa + xb)
                        d_span = float(np.mean(shading_darkness[yy, run]))
                        out_strokes.append(
                            {
                                "primitive_type": "SoftBrushStroke",
                                "role": "color_wash",
                                "cx": xm,
                                "cy": float(yy),
                                "points_xy": [[xa, float(yy)], [xm, float(yy)], [xb, float(yy)]],
                                "widths_px": [round(brush_sz, 2)] * 3,
                                "darkness": [round(float(np.clip(d_span * 1.35, 0.09, 0.48)), 4)] * 3,
                                "color_srgb_u8": wash_u8,
                                "confidence": 0.91,
                            }
                        )
                yy_f += step_r

    return out_strokes


def synthesize_chromatic_wash(
    shade_transmission: np.ndarray, chroma_mask: np.ndarray, highlight_guard: np.ndarray,
) -> list[dict[str, Any]]:
    """Lay bounded soft brush passes on M1's chromatic residual in canvas pixels."""
    # Recover the pigment ratio from paper-normalized transmittance. Subtract
    # only the neutral coat shared with the dominant transmitting channel.
    peak = shade_transmission.max(axis=2)
    chroma = (peak - shade_transmission.min(axis=2))
    support = (chroma_mask > 0) & (highlight_guard == 0) & (chroma > 0.018)
    if not support.any():
        return []
    chromatic_trans = shade_transmission / np.maximum(peak[:, :, None], 0.02)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    strokes = []
    # Estimate a light wash at an opacity of 0.30 when estimating pigment
    # reflectance; the actual color and coverage still come from brush dabs.
    pigment_opacity = 0.30
    for cid, (x0, y0, width, height, area) in enumerate(stats[1:], 1):
        if area < 12:
            continue
        mask = labels[y0:y0+height, x0:x0+width] == cid
        padded = np.pad(mask.astype(np.uint8), 1)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        # Orient rows along the longer projection; per-row contiguous support
        # separates both edges of a highlight hole.
        axis_swapped = height > width
        if axis_swapped:
            distance = distance.T
        min_width = 1.8
        spacing = max(2, min(5, round(float(np.quantile(distance[distance > 0], 0.70)))))
        for row in range(spacing // 2, distance.shape[0], spacing):
            valid = distance[row] >= 1.35
            cuts = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            for start, stop in zip(cuts[::2], cuts[1::2], strict=True):
                if stop - start < 3:
                    continue
                across = np.unique(np.linspace(start, stop - 1, min(5, stop - start)).round().astype(int))
                along = np.full_like(across, row)
                x, y = (along + x0, across + y0) if axis_swapped else (across + x0, along + y0)
                ink_loss = 1 - np.median(chromatic_trans[y, x], axis=0)
                pigment = np.clip(1 - ink_loss / pigment_opacity, 0.08, 1)
                points = np.column_stack([x, y]).tolist()
                # Width is limited by the interior distance rather than bbox.
                tip = float(np.clip(1.65 * np.min(distance[row, across]), min_width, 7.0))
                tone = np.clip(np.max(ink_loss) * 2.5, 0.14, 0.52)
                strokes.append({
                    "primitive_type": "SoftBrushStroke", "role": "color_wash",
                    "cx": float(x.mean()), "cy": float(y.mean()), "points_xy": points,
                    "widths_px": [round(tip, 3)] * len(points), "darkness": [round(float(tone), 4)] * len(points),
                    "color_srgb_u8": np.rint(pigment * 255).astype(int).tolist(), "confidence": .75,
                })
    return strokes
