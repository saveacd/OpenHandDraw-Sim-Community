"""OpenHandDraw-Sim Video Distillation & Core Algorithm Upgrade Package.

Implements the CPU-native, provenance-strict distillation pipeline specified in
Openhanddraw_Sim_算法优化指南.md (Phases 1-5):
  - ingestion: trusted video probing, SHA-256 provenance, VFR/jump-cut/speed checks, ROI detection
  - canvas_registration: ORB + RANSAC + Affine/Homography + ECC canvas stabilization & UI transform gating
  - stroke_inverse: Porter-Duff translucent stroke inversion & confidence-tagged Stroke Graph reconstruction
  - temporal_events: PELT change-point detection, 18-class action classification, Soft-DTW alignment
  - motion_learning: Curvature-Velocity Power Law, Minimum-Jerk, Sigma-Lognormal, joint conditional distributions
  - cognitive_learning: 6-tier evidence provenance, multi-hypothesis Bayesian/linear-reward decision modeling
  - knowledge_compiler: strongly-typed Artist Skill IR compiler & consumption funnel verification
"""
from __future__ import annotations

DISTILLATION_ALGO_VERSION = "2.3.0-cpu-provenance-strict"
