"""Ch. 6: Mathematical Human Motor Modeling (`src/distillation/motion_learning.py`).

Implements:
  - Curvature-Velocity Power Law fitter: v(s) = k * (|kappa(s)| + eps)^(-beta) with R^2 validation
  - Minimum-Jerk velocity bell curve v(tau) = 30 * tau^2 * (1 - tau)^2 & integrated squared jerk cost
  - Sigma-Lognormal kinematic sub-movement decomposition (Plamondon kinematic theory)
  - Joint conditional motor distribution P(width, opacity, velocity, direction, curvature | technique, region, stage)
    using robust statistics (median, MAD, quantiles, empirical covariance)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


def direction_statistics_deg(angles: list[float]) -> dict[str, Any]:
    """Directed (360°) circular mean and dispersion, quantiles unwrapped around the mean."""
    values = np.asarray(angles, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Expected finite direction angles")
    result = dict.fromkeys(("mean", "std", "p10", "p25", "p50", "p75", "p90", "iqr"))
    result.update(n=len(values), period_deg=360, quantile_origin="circular_mean")
    if not len(values):
        return result
    vector = np.mean(np.exp(1j * np.deg2rad(values)))
    length = min(1., float(abs(vector)))
    result["resultant_length"] = round(length, 6)
    if length < 1e-10:
        return result
    center = float(np.angle(vector, deg=True))
    offsets = (values - center + 180.) % 360. - 180.
    q = np.percentile(offsets, [10, 25, 50, 75, 90])
    result["mean"] = round(center, 4) % 360.
    result["std"] = round(math.degrees(math.sqrt(-2. * math.log(length))), 4)
    result["iqr"] = round(float(q[3] - q[1]), 4)
    for name, offset in zip(("p10", "p25", "p50", "p75", "p90"), q):
        result[name] = round(center + float(offset), 4) % 360.
    return result


def sampled_path_kinematics(samples: list[Any]) -> dict[str, list[float]]:
    """Estimate scalar speed, tangential acceleration and turning per unit arc.

    The two secant speeds are located at interval midpoints. Linear interpolation
    to the common vertex is exact for constant tangential acceleration.
    """
    speeds, accels, kappas = [], [], []
    for i in range(1, len(samples) - 1):
        a, b, c = samples[i - 1], samples[i], samples[i + 1]
        if any(getattr(point, "observation_kind", None) == "occlusion_bridged_estimate" for point in (b, c)):
            continue
        left, right = (b.t_ms - a.t_ms) * .001, (c.t_ms - b.t_ms) * .001
        ux, uy = b.x - a.x, b.y - a.y
        vx, vy = c.x - b.x, c.y - b.y
        ds1, ds2 = math.hypot(ux, uy), math.hypot(vx, vy)
        if not all(math.isfinite(val) for val in (left, right, ds1, ds2)):
            continue
        if min(left, right) <= 0 or min(ds1, ds2) < .5:
            continue
        v1, v2 = ds1 / left, ds2 / right
        speeds.append((right * v1 + left * v2) / (left + right))
        accels.append(2. * (v2 - v1) / (left + right))
        angle = abs(math.atan2(ux * vy - uy * vx, ux * vx + uy * vy))
        kappas.append(2. * angle / (ds1 + ds2))
    return {"speeds": speeds, "accelerations": accels, "curvatures": kappas}


@dataclass
class PowerLawFit:
    k: float
    beta: float
    eps: float
    r2: float
    sample_count: int
    valid: bool
    evidence_type: str = "measured"

    def predict_velocity(self, curvature: np.ndarray | float) -> np.ndarray:
        c = np.abs(np.asarray(curvature, dtype=np.float64))
        return self.k * np.power(c + self.eps, -self.beta)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_curvature_velocity_power_law(
    curvatures: np.ndarray | list[float],
    velocities: np.ndarray | list[float],
    *,
    eps: float = 1e-3,
    min_samples: int = 8,
    min_r2: float = 0.35,
) -> PowerLawFit:
    """Fit v(s) = k * (|kappa(s)| + eps)^(-beta) in log-log space via least squares."""
    k_arr = np.abs(np.asarray(curvatures, dtype=np.float64))
    v_arr = np.asarray(velocities, dtype=np.float64)
    if k_arr.ndim != 1 or k_arr.shape != v_arr.shape:
        raise ValueError("Curvature and velocity must be paired one-dimensional arrays")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not isinstance(min_samples, (int, np.integer)) or min_samples < 3:
        raise ValueError("min_samples must leave residual degrees of freedom")
    if not 0 <= min_r2 <= 1:
        raise ValueError("min_r2 must be in [0, 1]")
    mask = np.isfinite(k_arr) & np.isfinite(v_arr) & (v_arr > 1e-6)
    k_arr, v_arr = k_arr[mask], v_arr[mask]
    n = int(k_arr.size)
    if n < min_samples:
        return PowerLawFit(k=1.0, beta=0.3333, eps=eps, r2=0.0, sample_count=n, valid=False, evidence_type="insufficient_samples")

    # Avoid overflowing the sum before taking its log.
    x = np.log(np.maximum(k_arr, eps)) + np.log1p(np.minimum(k_arr, eps) / np.maximum(k_arr, eps))
    y = np.log(v_arr)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom < 1e-10:
        return PowerLawFit(k=float(np.exp(y_mean)), beta=0.0, eps=eps, r2=0.0, sample_count=n, valid=False, evidence_type="degenerate_curvature")

    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    intercept = y_mean - slope * x_mean
    beta = float(-slope)
    if intercept > math.log(np.finfo(float).max) or intercept < math.log(np.finfo(float).tiny):
        return PowerLawFit(1., 0., eps, 0., n, False, "unrepresentable_scale")
    k_val = math.exp(intercept)

    y_pred = intercept + slope * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    if ss_tot <= 1e-12:
        reason = "degenerate_velocity"
    elif not 0.0 <= beta <= 1.2:
        reason = "rejected_beta"
    elif r2 < min_r2:
        reason = "rejected_low_r2"
    else:
        reason = "measured"
    valid = reason == "measured"
    return PowerLawFit(
        k=round(k_val, 6) if k_val >= 1e-4 else k_val,
        beta=round(beta, 6),
        eps=eps,
        r2=round(float(r2), 5),
        sample_count=n,
        valid=valid,
        evidence_type=reason,
    )


def minimum_jerk_velocity_profile(n_points: int, *, floor_ratio: float = 0.18) -> np.ndarray:
    """Flash & Hogan minimum-jerk bell-shaped speed profile v(tau) = 30 * tau^2 * (1 - tau)^2.

    Normalized to mean 1.0 with non-zero endpoint floor so stroke timing never divides by zero.
    """
    n = max(2, int(n_points))
    tau = np.linspace(0.0, 1.0, n, dtype=np.float64)
    bell = 30.0 * (tau ** 2) * ((1.0 - tau) ** 2)  # peak 1.875 at tau=0.5
    bell = bell / max(1e-9, float(np.max(bell)))
    prof = floor_ratio + (1.0 - floor_ratio) * bell
    return prof / max(1e-9, float(np.mean(prof)))


def compute_minimum_jerk_cost(trajectory_xy: np.ndarray, dt_s: float) -> float:
    """Compute discrete integrated squared jerk: integral (d^3 x / dt^3)^2 dt."""
    pts = np.asarray(trajectory_xy, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 4 or dt_s <= 0.0:
        return 0.0
    d1 = np.diff(pts, axis=0) / dt_s
    d2 = np.diff(d1, axis=0) / dt_s
    d3 = np.diff(d2, axis=0) / dt_s
    return float(np.sum(np.sum(d3 * d3, axis=1)) * dt_s)


def decompose_sigma_lognormal(
    speed_profile: np.ndarray,
    dt_s: float,
    *,
    max_components: int = 3,
) -> dict[str, Any]:
    """Lightweight CPU Sigma-Lognormal sub-movement decomposition by greedy peak matching.

    Models each ballistic sub-movement as:
      v_i(t) = D_i / (sqrt(2*pi) * sigma_i * (t - t0_i)) * exp(-(ln(t - t0_i) - mu_i)^2 / (2 * sigma_i^2))
    """
    v = np.maximum(0.0, np.asarray(speed_profile, dtype=np.float64))
    n = len(v)
    if n < 4 or dt_s <= 0.0 or float(np.max(v)) < 1e-6:
        return {"components": [], "snr_db": 0.0, "reconstructed": v.tolist()}

    t = np.arange(n, dtype=np.float64) * dt_s
    residual = v.copy()
    recon = np.zeros_like(v)
    components: list[dict[str, float]] = []

    for _ in range(max_components):
        peak_idx = int(np.argmax(residual))
        peak_val = float(residual[peak_idx])
        if peak_val < 0.12 * float(np.max(v)):
            break
        t_peak = float(t[peak_idx])
        # Estimate half-maximum width around peak
        half_mask = residual >= 0.5 * peak_val
        left = peak_idx
        while left > 0 and half_mask[left - 1]:
            left -= 1
        right = peak_idx
        while right < n - 1 and half_mask[right + 1]:
            right += 1
        fwhm = max(dt_s * 1.5, float((right - left + 1) * dt_s))
        t0 = max(-dt_s, t_peak - 0.85 * fwhm)
        dt_rel = np.maximum(1e-6, t - t0)
        sigma = float(np.clip(0.35 * fwhm / max(1e-4, t_peak - t0), 0.12, 0.85))
        mu = float(math.log(max(1e-4, t_peak - t0)) + sigma * sigma)
        basis = np.where(
            t > t0,
            np.exp(-((np.log(dt_rel) - mu) ** 2) / (2.0 * sigma * sigma)) / (dt_rel * sigma * math.sqrt(2.0 * math.pi)),
            0.0,
        )
        b_peak = float(np.max(basis))
        if b_peak < 1e-9:
            break
        D_amp = peak_val / b_peak
        comp_wave = D_amp * basis
        recon += comp_wave
        residual = np.maximum(0.0, v - recon)
        components.append({
            "D": round(float(D_amp), 5),
            "t0_s": round(float(t0), 5),
            "mu": round(float(mu), 5),
            "sigma": round(float(sigma), 5),
        })

    sig_power = float(np.sum(v * v))
    err_power = float(np.sum((v - recon) ** 2))
    snr_db = 10.0 * math.log10(sig_power / max(1e-12, err_power)) if sig_power > 0.0 else 0.0
    return {
        "components": components,
        "snr_db": round(float(snr_db), 3),
        "reconstructed": [round(float(x), 5) for x in recon],
    }


def fit_joint_motor_distribution(
    stroke_samples: list[dict[str, float]],
    *,
    technique: str,
    region: str,
    stage: str,
) -> dict[str, Any]:
    """Fit robust joint conditional distribution P(width, opacity, velocity, direction, curvature | ...).

    Uses median, MAD, quantiles, and empirical correlation matrix to preserve
    coupled motor consistency across parameters (Ch. 6).
    """
    keys = ("width", "opacity", "velocity", "direction", "curvature")
    rows: list[list[float]] = []
    for s in stroke_samples:
        vals = [float(s.get(k, float("nan"))) for k in keys]
        if all(math.isfinite(v) for v in vals):
            rows.append(vals)
    if not rows:
        return {
            "condition": {"technique": technique, "region": region, "stage": stage},
            "sample_count": 0,
            "valid": False,
        }

    mat = np.asarray(rows, dtype=np.float64)
    medians = np.median(mat, axis=0)
    mads = np.median(np.abs(mat - medians), axis=0)
    q25 = np.percentile(mat, 25, axis=0)
    q75 = np.percentile(mat, 75, axis=0)
    cov = np.cov(mat, rowvar=False) if len(mat) >= 2 else np.zeros((len(keys), len(keys)), dtype=np.float64)
    return {
        "condition": {"technique": technique, "region": region, "stage": stage},
        "sample_count": len(rows),
        "valid": len(rows) >= 3,
        "features": list(keys),
        "median": {k: round(float(medians[i]), 5) for i, k in enumerate(keys)},
        "mad": {k: round(float(mads[i]), 5) for i, k in enumerate(keys)},
        "iqr": {k: [round(float(q25[i]), 5), round(float(q75[i]), 5)] for i, k in enumerate(keys)},
        "covariance": [[round(float(v), 6) for v in row] for row in cov],
    }
