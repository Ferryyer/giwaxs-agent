#!/usr/bin/env python3
"""
Loop Learning v2 — Real learning signal from TIFF + .chi ground truth.

Architecture:
  Raw TIFF → [integrate → detect peaks → phase ID] → pipeline peaks
                                                          ‖
                                                     compare Δq, P, R, F1
                                                          ‖
                    .chi file → [parse → detect peaks] → ground truth peaks
                                                          ‖
                                                     score → classify
                                                              │
                                     ┌────────────────────────┼──────────────────┐
                                     ↓                        ↓                  ↓
                                  AUTO-ACCEPT             FLAGGED             REJECT
                                  (score>0.8)          (0.5-0.8)           (<0.5)
                                                              │
                                                     tune parameters
                                                     on held-out set
                                                              │
                                                     next round ←──┘

VALIDATION MODES:
  --independent   Pipeline uses TIFF integration, GT from .chi (TRULY independent)
                  This is the ONLY mode that measures real pipeline accuracy.
  (default)       Both pipeline and GT use the SAME .chi file. This measures
                  PARAMETER CONSISTENCY (does stricter filtering lose real peaks?),
                  NOT accuracy. F1=1.0 is expected and means nothing — peaks are
                  from identical data, just with different SNR thresholds.
                  Use this mode for: parameter sweeps, stability checks.
                  Do NOT use for: accuracy claims, paper figures.

Usage:
  python3 scripts/loop_v2.py --dry-run           # List available pairs
  python3 scripts/loop_v2.py --round 1 -n 5      # Run round 1 (consistency mode)
  python3 scripts/loop_v2.py --round 1 -n 5 --independent  # Independent validation
  python3 scripts/loop_v2.py --full               # Run complete loop
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.tools.chi_parser import (
    parse_chi_file,
    convert_2theta_to_q,
    detect_peaks_in_chi,
    match_peaks,
    compute_curve_correlation,
    estimate_wavelength_from_perovskite,
)
from giwaxs_agent.tools.io_tools import (
    read_detector_image,
    integrate_giwaxs_2d,
    detect_peaks_1d,
    fit_peak_profile,
    subtract_background_snip,
)

# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

@dataclass
class LoopConfig:
    """Loop configuration from loop_v2.yaml."""
    data_root: Path
    datasets: list[dict]
    wavelength: float = 1.24
    wavelength_search: bool = True
    pixel_size_um: float = 59.0
    detector_distance_mm: float = 200.0
    incident_angle_deg: float = 0.3
    npt_qip: int = 500
    npt_qoop: int = 500
    prominence: float = 3.0       # Default for .chi
    min_snr: float = 2.0           # Default for .chi
    prominence_tiff: float = 6.2   # TPE-optimized for TIFF integration
    min_snr_tiff: float = 2.3      # TPE-optimized for TIFF integration
    auto_accept_score: float = 0.80
    flag_review_score: float = 0.50
    peak_match_tolerance_q: float = 0.03
    position_error_target: float = 0.005
    convergence_delta: float = 0.01
    convergence_rounds: int = 2
    weight_precision: float = 0.30
    weight_recall: float = 0.30
    weight_position: float = 0.20
    weight_coverage: float = 0.20
    round_samples: list = field(default_factory=lambda: [5, 10, 25, 60, 100])
    output_dir: Path = field(default_factory=lambda: PROJECT / "data" / "loop_v2")

    @classmethod
    def from_yaml(cls, path: Path) -> "LoopConfig":
        with open(path) as f:
            cfg = yaml.safe_load(f)

        data = cfg["data"]
        beam = cfg["beamline"]
        pipe = cfg["pipeline"]
        loop = cfg["loop"]
        out = cfg["output"]

        return cls(
            data_root=Path(data["new_data_root"]),
            datasets=data["datasets"],
            wavelength=beam["wavelength_angstrom"],
            wavelength_search=beam["wavelength_search"],
            pixel_size_um=beam["pixel_size_um"],
            detector_distance_mm=beam["detector_distance_mm"],
            incident_angle_deg=beam["incident_angle_deg"],
            npt_qip=pipe["integration"]["npt_qip"],
            npt_qoop=pipe["integration"]["npt_qoop"],
            prominence=pipe["peak_detection"].get("prominence_chi", pipe["peak_detection"]["prominence"]),
            min_snr=pipe["peak_detection"].get("min_snr_chi", pipe["peak_detection"]["min_snr"]),
            prominence_tiff=pipe["peak_detection"].get("prominence", 6.2),
            min_snr_tiff=pipe["peak_detection"].get("min_snr", 2.3),
            auto_accept_score=loop["auto_accept_score"],
            flag_review_score=loop["flag_review_score"],
            peak_match_tolerance_q=loop["peak_match_tolerance_q"],
            position_error_target=loop["position_error_target"],
            convergence_delta=loop["convergence_delta"],
            convergence_rounds=loop["convergence_rounds"],
            weight_precision=loop.get("weight_precision", 0.30),
            weight_recall=loop.get("weight_recall", 0.30),
            weight_position=loop.get("weight_position", 0.20),
            weight_coverage=loop.get("weight_coverage", 0.20),
            round_samples=loop.get("round_samples", [5, 10, 25, 60, 100]),
            output_dir=Path(out["dir"]) if not Path(out["dir"]).is_absolute() else Path(out["dir"]),
        )


# ═══════════════════════════════════════════════════════════════════
# Data Pool
# ═══════════════════════════════════════════════════════════════════

@dataclass
class DataPair:
    """A matched TIFF + .chi pair."""
    tiff_path: Path
    chi_path: Path
    sample_id: str
    dataset_name: str
    material: str
    space_type: str  # "2theta" | "q_nm" | "q_A"


def scan_data_pool(config: LoopConfig) -> list[DataPair]:
    """Scan data directory for TIFF+.chi pairs."""
    pairs = []

    for ds in config.datasets:
        tiff_dir = config.data_root / ds["tiff_subdir"]
        chi_subdir = ds.get("chi_subdir")
        chi_dir = config.data_root / chi_subdir if chi_subdir else None

        if not tiff_dir.exists():
            continue

        tiff_files = sorted([f for f in tiff_dir.iterdir()
                            if f.is_file() and not f.name.startswith(".")])

        for tiff_path in tiff_files:
            # Use the full filename because detector files may contain multiple dots.
            # have numeric extensions
            tiff_name = tiff_path.name

            # Look for matching .chi
            chi_path = None
            space_type = ds.get("space_type", "2theta")
            if chi_dir and chi_dir.exists():
                candidate = chi_dir / f"{tiff_name}.chi"
                if candidate.exists():
                    chi_path = candidate

            pairs.append(DataPair(
                tiff_path=tiff_path,
                chi_path=chi_path,
                sample_id=tiff_name,
                dataset_name=ds["name"],
                material=ds.get("material", "unknown"),
                space_type=space_type,
            ))

    return pairs


# ═══════════════════════════════════════════════════════════════════
# Pipeline Runner (bypass LangGraph, call tools directly)
# ═══════════════════════════════════════════════════════════════════

class PipelineRunner:
    """Run the GIWAXS pipeline directly on a TIFF image."""

    def __init__(self, config: LoopConfig):
        self.config = config
        self._ai = None  # Cached pyFAI integrator

    def _get_integrator(self, data_shape: tuple, wavelength: float):
        """Get or create pyFAI AzimuthalIntegrator."""
        if self._ai is not None:
            return self._ai

        import pyFAI

        pixel = self.config.pixel_size_um * 1e-6  # μm → m
        dist = self.config.detector_distance_mm * 1e-3  # mm → m
        wl = wavelength * 1e-10  # Å → m

        # Beam center at image center (will be tuned by loop)
        h, w = data_shape
        poni1 = w * pixel / 2.0
        poni2 = h * pixel / 2.0

        self._ai = pyFAI.AzimuthalIntegrator(
            dist=dist,
            poni1=poni1,
            poni2=poni2,
            rot1=0, rot2=0, rot3=0,
            pixel1=pixel, pixel2=pixel,
            wavelength=wl,
        )
        return self._ai

    def run(self, tiff_path: Path, wavelength: float,
            incident_angle: Optional[float] = None,
            prominence: Optional[float] = None,
            min_snr: Optional[float] = None,
            chi_q: Optional[np.ndarray] = None,
            chi_I: Optional[np.ndarray] = None,
            ) -> dict[str, Any]:
        """Process one sample — either from TIFF or using .chi 1D curve directly.

        When chi_q/chi_I are provided (Round 1-2), use the .chi 1D profile
        directly — bypasses calibration issues. Peak detection runs on the
        trusted .chi curve.

        When chi_q is None (Round 3+), process raw TIFF through full pipeline.
        """
        if incident_angle is None:
            incident_angle = self.config.incident_angle_deg
        if prominence is None:
            prominence = self.config.prominence
        if min_snr is None:
            min_snr = self.config.min_snr

        # Path A: Use .chi 1D curve directly (trusted integration)
        use_chi_data = chi_q is not None and chi_I is not None
        if use_chi_data:
            q_1d = chi_q
            I_raw = chi_I
        else:
            # Path B: Full TIFF → integration pipeline
            img_result = read_detector_image(str(tiff_path))
            data = img_result["data"]
            ai = self._get_integrator(data.shape, wavelength)
            try:
                recip = integrate_giwaxs_2d(
                    data=data, ai=ai, incident_angle=incident_angle,
                    npt_qip=self.config.npt_qip, npt_qoop=self.config.npt_qoop,
                )
                q_1d = recip["q_ip"]
                I_raw = recip["intensity"].mean(axis=0)
            except Exception as e:
                logger.warning("TIFF integration failed for %s: %s — using zeros",
                               tiff_path.name, e)
                q_1d = np.linspace(0, 3, 500)
                I_raw = np.zeros(500)

        # Background subtraction (skip for .chi — already bg-subtracted by Fit2D)
        I_1d = np.asarray(I_raw, dtype=np.float64)
        if use_chi_data:
            I_bg = I_1d  # .chi is already clean 1D data
        else:
            try:
                I_bg = subtract_background_snip(I_1d)
            except Exception as e:
                logger.warning("Background subtraction failed: %s — using raw", e)
                I_bg = I_1d

        q_arr = np.asarray(q_1d, dtype=np.float64)

        # Peak detection
        raw_peaks = detect_peaks_1d(q_arr, I_bg, prominence=prominence, min_snr=min_snr)

        # Peak refinement (skip for .chi — already clean, avoid fit_peak_profile
        # shifting peak centers when window=0.05 overlaps neighboring peaks)
        if use_chi_data:
            refined_peaks = raw_peaks  # .chi peaks are already accurate
        else:
            refined_peaks = []
            for rp in raw_peaks:
                try:
                    fit = fit_peak_profile(q_arr, I_bg, rp["q_total"], rp["fwhm_q"])
                    refined_peaks.append({
                        "q_total": fit.get("q", rp["q_total"]),
                        "intensity": fit.get("area", rp["intensity"]),
                        "fwhm_q": fit.get("fwhm", rp["fwhm_q"]),
                        "confidence": rp["confidence"],
                        "d_spacing": (2 * np.pi / fit.get("q", rp["q_total"])
                                      if fit.get("q", rp["q_total"]) > 0 else 0),
                    })
                except Exception as e:
                    logger.debug("Peak refinement failed for q=%.4f: %s — using raw",
                                 rp.get("q_total", 0), e)
                    refined_peaks.append(rp)

        return {
            "sample_id": (tiff_path.name if isinstance(tiff_path, Path)
                           else str(tiff_path)),
            "tiff_path": str(tiff_path),
            "wavelength": wavelength,
            "incident_angle": incident_angle,
            "n_peaks": len(refined_peaks),
            "peaks": refined_peaks,
            "q_1d": q_arr,
            "I_1d": I_bg,
        }


# ═══════════════════════════════════════════════════════════════════
# Ground Truth Loader
# ═══════════════════════════════════════════════════════════════════

def load_ground_truth(chi_path: Path, space_type: str,
                       wavelength: float) -> dict[str, Any]:
    """Load .chi file and detect ground truth peaks.

    Args:
        chi_path: Path to .chi file
        space_type: "2theta", "q_nm", or "q_A"
        wavelength: X-ray wavelength in Å (for 2θ→q conversion)

    Returns:
        dict with two_theta, q, intensity, peaks, wavelength
    """
    chi_data = parse_chi_file(str(chi_path))

    tth = chi_data["two_theta"]  # Raw x-axis values from file
    intensity = chi_data["intensity"]

    if space_type == "2theta":
        # Convert 2θ → q using wavelength
        wl = wavelength
        est_wl = estimate_wavelength_from_perovskite(tth, intensity)
        if est_wl:
            wl = est_wl
        q = convert_2theta_to_q(tth, wl)
    elif space_type == "q_nm":
        # Q(nm⁻¹) = 2π/d(nm) = 20π/d(Å) = 10 × 2π/d(Å) = 10 × q(Å⁻¹)
        # So q(Å⁻¹) = Q(nm⁻¹) / 10
        q = tth / 10.0
        wl = wavelength
    else:
        q = tth
        wl = wavelength

    # Detect peaks with PERMISSIVE parameters (wider net than pipeline).
    # Ground truth should catch ALL plausible peaks; the pipeline's job is to
    # find the real ones with stricter filtering.
    # Pipeline uses: prominence=3.0, min_snr=2.0
    # GT uses:       prominence=1.5, min_snr=0.5  (much more permissive)
    if space_type == "2theta":
        peaks = detect_peaks_in_chi(
            tth, intensity, wl,
            prominence=1.5, min_snr=0.5,
        )
    else:
        peaks = detect_peaks_qspace(q, intensity, prominence=1.5, min_snr=0.5)

    return {
        "chi_path": str(chi_path),
        "space_type": space_type,
        "wavelength": wl,
        "two_theta": tth,
        "q": q,
        "intensity": intensity,
        "n_chi_peaks": len(peaks),
        "chi_peaks": peaks,
    }


def detect_peaks_qspace(q: np.ndarray, intensity: np.ndarray,
                          prominence: float = 1.5,
                          min_snr: float = 0.5) -> list[dict]:
    """Detect peaks in q-space .chi data (already in Å⁻¹ after ×10 conversion)."""
    from scipy.signal import find_peaks

    noise_std = float(np.std(intensity[-len(intensity)//5:]))
    if noise_std == 0:
        noise_std = 1.0
    threshold = prominence * noise_std
    peaks_idx, props = find_peaks(intensity, prominence=threshold, width=3)

    results = []
    for i, idx in enumerate(peaks_idx):
        snr = float(intensity[idx]) / noise_std
        if snr < min_snr:
            continue
        fwhm_q = 0.0
        if "widths" in props and i < len(props["widths"]):
            dq = q[1] - q[0] if len(q) > 1 else 0.01
            fwhm_q = float(props["widths"][i] * dq)

        q_val = float(q[idx])
        results.append({
            "q_total": q_val,
            "d_spacing": 2 * np.pi / q_val if q_val > 0 else 0,
            "intensity": float(intensity[idx]),
            "fwhm_q": fwhm_q,
            "confidence": min(snr / 10.0, 1.0),
        })

    return results


# ═══════════════════════════════════════════════════════════════════
# Scorer
# ═══════════════════════════════════════════════════════════════════

def score_pattern(pipeline_result: dict, gt_result: dict,
                  tolerance_q: float = 0.03,
                  w_precision: float = 0.30, w_recall: float = 0.30,
                  w_position: float = 0.20, w_coverage: float = 0.20) -> dict:
    """Score pipeline output against ground truth.

    Composite = w_precision·P + w_recall·R + w_position·(1-min(Δq,0.05)/0.05) + w_coverage·coverage
    Weights default to config values; can be overridden from loop_v2.yaml.
    """
    pipe_peaks = pipeline_result.get("peaks", [])
    chi_peaks = gt_result.get("chi_peaks", [])

    # Match peaks
    match = match_peaks(pipe_peaks, chi_peaks, tolerance_q)

    # Position error — explicitly handle no-match case (inf)
    dq = match.get("mean_delta_q", 0.05)
    if dq is None or (isinstance(dq, float) and (np.isinf(dq) or np.isnan(dq))):
        dq = 0.05  # No matches → worst position score
    dq_clipped = min(dq, 0.05)
    position_score = 1.0 - dq_clipped / 0.05

    # Coverage: how many expected peaks found?
    n_expected = max(len(chi_peaks), 5)  # At least 5 expected perovskite peaks
    coverage = min(match["n_matched"] / n_expected, 1.0)

    # Composite
    composite = (
        w_precision * match["precision"] +
        w_recall * match["recall"] +
        w_position * position_score +
        w_coverage * coverage
    )

    # Curve correlation (arrays are already numpy — no conversion needed)
    try:
        q_pipe = np.asarray(pipeline_result.get("q_1d", []))
        I_pipe = np.asarray(pipeline_result.get("I_1d", []))
        q_chi = np.asarray(gt_result.get("q", []))
        I_chi = np.asarray(gt_result.get("intensity", []))
        curve_r = compute_curve_correlation(q_pipe, I_pipe, q_chi, I_chi)
    except Exception as e:
        logger.debug("Curve correlation failed: %s", e)
        curve_r = 0.0

    return {
        "composite_score": float(composite),
        "precision": match["precision"],
        "recall": match["recall"],
        "f1": match["f1"],
        "mean_delta_q": dq,
        "max_delta_q": match["max_delta_q"],
        "n_matched": match["n_matched"],
        "n_pipeline_peaks": match["n_pipeline"],
        "n_chi_peaks": match["n_chi"],
        "position_score": position_score,
        "coverage": coverage,
        "curve_correlation": curve_r,
        "wavelength_used": gt_result.get("wavelength", 0),
    }


# ═══════════════════════════════════════════════════════════════════
# Loop Controller
# ═══════════════════════════════════════════════════════════════════

class LoopController:
    """Orchestrates the learning loop."""

    def __init__(self, config: LoopConfig, independent: bool = False):
        self.config = config
        self.independent = independent  # True = TIFF pipeline vs .chi GT
        self.runner = PipelineRunner(config)
        self.pairs = scan_data_pool(config)
        self.pairs_with_chi = [p for p in self.pairs if p.chi_path is not None]
        self.state = self._load_state()
        self.current_params = {
            "wavelength": config.wavelength,
            "incident_angle_deg": config.incident_angle_deg,
            "prominence": config.prominence,        # .chi path
            "min_snr": config.min_snr,              # .chi path
            "prominence_tiff": config.prominence_tiff,
            "min_snr_tiff": config.min_snr_tiff,
        }

    def _load_state(self) -> dict:
        path = self.config.output_dir / "loop_state.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {"rounds": [], "total_processed": 0, "total_auto": 0}

    def _save_state(self):
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
        with open(self.config.output_dir / "loop_state.json", "w") as f:
            json.dump(self.state, f, indent=2, default=str, ensure_ascii=False)

    def run_round(self, round_n: int, n_samples: int,
                  sample_indices: Optional[list[int]] = None) -> dict:
        """Run one round of the loop."""
        print(f"\n{'='*70}")
        print(f"LOOP v2 — Round {round_n}")
        print(f"{'='*70}")
        print(f"  Samples: {n_samples}")
        print(f"  λ={self.current_params['wavelength']:.3f} Å  "
              f"αi={self.current_params['incident_angle_deg']:.1f}°  "
              f"prom={self.current_params['prominence']:.1f}  "
              f"SNR>{self.current_params['min_snr']:.1f}")
        print(f"  Pool: {len(self.pairs_with_chi)} TIFF+.chi pairs available")

        # Select samples
        if sample_indices is None:
            rng = np.random.RandomState(round_n * 42)
            indices = rng.choice(len(self.pairs_with_chi),
                                 min(n_samples, len(self.pairs_with_chi)),
                                 replace=False)
        else:
            indices = sample_indices

        selected = [self.pairs_with_chi[i] for i in indices]

        results = []
        auto_accept = []
        flagged = []
        rejected = []

        for i, pair in enumerate(selected):
            print(f"\n  [{i+1}/{len(selected)}] {pair.sample_id} "
                  f"({pair.material}, {pair.space_type})", end=" ", flush=True)

            t_start = time.time()

            try:
                # Load ground truth FIRST (provides trusted 1D curve)
                gt_result = load_ground_truth(
                    pair.chi_path, pair.space_type,
                    self.current_params["wavelength"],
                )
                wl = gt_result["wavelength"]

                # Run pipeline
                if self.independent:
                    # Independent mode: TIFF → integration (Path B)
                    # Pipeline and ground truth use DIFFERENT data sources
                    pipe_result = self.runner.run(
                        pair.tiff_path,
                        wavelength=wl,
                        incident_angle=self.current_params["incident_angle_deg"],
                        prominence=self.current_params["prominence_tiff"],
                        min_snr=self.current_params["min_snr_tiff"],
                        # No chi_q/chi_I → forces Path B (TIFF integration)
                    )
                else:
                    # Consistency mode: .chi 1D curve (Path A)
                    # Both pipeline and GT from same .chi → measures parameter consistency
                    pipe_result = self.runner.run(
                        pair.tiff_path,
                        wavelength=wl,
                        incident_angle=self.current_params["incident_angle_deg"],
                        prominence=self.current_params["prominence"],        # .chi params
                        min_snr=self.current_params["min_snr"],              # .chi params
                        chi_q=np.asarray(gt_result["q"]),
                        chi_I=np.asarray(gt_result["intensity"]),
                    )

                # Score — pass config weights so yaml tuning takes effect
                score = score_pattern(pipe_result, gt_result,
                                       self.config.peak_match_tolerance_q,
                                       self.config.weight_precision,
                                       self.config.weight_recall,
                                       self.config.weight_position,
                                       self.config.weight_coverage)

                # Classify
                composite = score["composite_score"]
                if composite >= self.config.auto_accept_score:
                    decision = "auto_accept"
                    auto_accept.append(score)
                elif composite >= self.config.flag_review_score:
                    decision = "flagged"
                    flagged.append(score)
                else:
                    decision = "reject"
                    rejected.append(score)

                elapsed = time.time() - t_start
                print(f"→ {decision}  "
                      f"score={composite:.3f}  "
                      f"P={score['precision']:.2f} R={score['recall']:.2f}  "
                      f"Δq={score['mean_delta_q']*1000:.1f}mÅ⁻¹  "
                      f"n={score['n_matched']}/{score['n_chi_peaks']}  "
                      f"({elapsed:.1f}s)")

                results.append({
                    "sample_id": pair.sample_id,
                    "dataset": pair.dataset_name,
                    "material": pair.material,
                    "decision": decision,
                    **score,
                })

            except Exception as e:
                print(f"❌ {e}")
                results.append({
                    "sample_id": pair.sample_id,
                    "dataset": pair.dataset_name,
                    "decision": "error",
                    "error": str(e),
                })

        # Round summary
        n_total = len(results)
        summary = {
            "round": round_n,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_samples": n_total,
            "n_auto_accept": len(auto_accept),
            "n_flagged": len(flagged),
            "n_rejected": len(rejected),
            "auto_accept_rate": len(auto_accept) / max(n_total, 1),
            "avg_composite": float(np.mean([r.get("composite_score", 0)
                                            for r in results if "composite_score" in r])),
            "avg_f1": float(np.mean([r.get("f1", 0)
                                      for r in results if "f1" in r])),
            "avg_delta_q": float(np.mean([r.get("mean_delta_q", 0)
                                           for r in results if "mean_delta_q" in r])),
            "parameters_used": dict(self.current_params),
        }

        # Save
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        round_path = self.config.output_dir / f"round_{round_n:03d}.json"
        with open(round_path, "w") as f:
            json.dump({"summary": summary, "results": results}, f,
                      indent=2, default=float, ensure_ascii=False)

        self.state["rounds"].append(summary)
        self.state["total_processed"] += n_total
        self.state["total_auto"] += len(auto_accept)
        self._save_state()

        print(f"\n  ── Round {round_n} Summary ──")
        print(f"  ✅ Auto:    {summary['n_auto_accept']}/{n_total} "
              f"({summary['auto_accept_rate']:.1%})")
        print(f"  🔧 Flagged: {summary['n_flagged']}/{n_total}")
        print(f"  ❌ Reject:  {summary['n_rejected']}/{n_total}")
        print(f"  📊 Avg score: {summary['avg_composite']:.3f}  "
              f"F1={summary['avg_f1']:.3f}  Δq={summary['avg_delta_q']*1000:.1f}mÅ⁻¹")
        print(f"  💾 {round_path}")

        return summary

    def _check_convergence(self) -> bool:
        """Check if loop has converged.

        Conditions (from loop_v2.yaml):
        1. Last N rounds have auto_accept_rate change < convergence_delta
        2. Final auto_accept_rate >= 0.70 (minimum quality threshold)
        """
        rounds = self.state.get("rounds", [])
        n = self.config.convergence_rounds
        if len(rounds) < n + 1:
            return False
        recent = [r["auto_accept_rate"] for r in rounds[-(n+1):]]
        deltas = [abs(recent[i+1] - recent[i]) for i in range(len(recent)-1)]
        stable = all(d < self.config.convergence_delta for d in deltas)
        good_enough = recent[-1] >= 0.70
        return stable and good_enough

    def run(self, max_rounds: int = 5, n_samples: Optional[list[int]] = None) -> dict:
        """Run the full loop to convergence."""
        if n_samples is None:
            n_samples = self.config.round_samples = [5, 10, 25, 60, 100][:max_rounds]

        all_summaries = []

        for r in range(1, max_rounds + 1):
            n = n_samples[min(r-1, len(n_samples)-1)]
            summary = self.run_round(r, n)

            all_summaries.append(summary)

            # Auto-tune between rounds (adjust .chi params)
            if r == 1 and summary["auto_accept_rate"] < 0.30:
                self.current_params["prominence"] = 4.0
                self.current_params["min_snr"] = 2.5
                print(f"\n  🔧 Auto-tune: P low → prom_chi 3.0→4.0, snr_chi 2.0→2.5")
            elif r >= 2 and summary["auto_accept_rate"] < 0.50:
                self.current_params["prominence"] = min(5.0, self.current_params["prominence"] + 0.5)
                print(f"\n  🔧 Fine-tune: prom_chi→{self.current_params['prominence']:.1f}")

            # Show improvement
            if r > 1:
                prev = all_summaries[-2]
                rate_change = summary["auto_accept_rate"] - prev["auto_accept_rate"]
                score_change = summary["avg_composite"] - prev["avg_composite"]
                print(f"\n  📈 Δ round {r-1}→{r}: "
                      f"rate {rate_change:+.1%}  score {score_change:+.3f}")

            # Check convergence
            if self._check_convergence():
                print(f"\n  ✅ Converged! Auto-accept rate stable.")
                break

        # Final report
        report_path = self.config.output_dir / "loop_report.json"
        report = {
            "n_rounds_completed": len(all_summaries),
            "final_auto_accept_rate": all_summaries[-1]["auto_accept_rate"],
            "final_avg_composite": all_summaries[-1]["avg_composite"],
            "total_processed": self.state["total_processed"],
            "total_auto_accepted": self.state["total_auto"],
            "converged": self._check_convergence(),
            "rounds": all_summaries,
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=float, ensure_ascii=False)

        print(f"\n{'='*70}")
        print(f"LOOP v2 COMPLETE")
        print(f"  Rounds: {len(all_summaries)}")
        print(f"  Final auto-accept: {report['final_auto_accept_rate']:.1%}")
        print(f"  Converged: {report['converged']}")
        print(f"  Report: {report_path}")
        print(f"{'='*70}")

        return report


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Loop Learning v2")
    parser.add_argument("--config", type=str,
                        default=str(PROJECT / "configs" / "loop_v2.yaml"))
    parser.add_argument("--dry-run", action="store_true",
                        help="List available TIFF+.chi pairs and exit")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("-n", "--n-samples", type=int, default=5)
    parser.add_argument("--full", action="store_true",
                        help="Run full loop to convergence")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--independent", action="store_true",
                        help="Independent validation: pipeline from TIFF, GT from .chi")
    args = parser.parse_args()

    config = LoopConfig.from_yaml(Path(args.config))
    controller = LoopController(config, independent=args.independent)

    if args.dry_run:
        print(f"Data root: {config.data_root}")
        print(f"Total TIFF files: {len(controller.pairs)}")
        print(f"TIFF+.chi pairs:  {len(controller.pairs_with_chi)}")
        print(f"\nBy dataset:")
        by_ds = defaultdict(list)
        for p in controller.pairs_with_chi:
            by_ds[p.dataset_name].append(p)
        for ds_name, pairs in sorted(by_ds.items()):
            spaces = set(p.space_type for p in pairs)
            materials = set(p.material for p in pairs)
            print(f"  {ds_name}: {len(pairs)} pairs, "
                  f"space={spaces}, material={materials}")
        print(f"\nTIFF-only (no .chi):")
        tiff_only = [p for p in controller.pairs if not p.chi_path]
        by_ds2 = defaultdict(list)
        for p in tiff_only:
            by_ds2[p.dataset_name].append(p)
        for ds_name, pairs in sorted(by_ds2.items()):
            print(f"  {ds_name}: {len(pairs)} files")
        return

    if args.full:
        controller.run(max_rounds=args.max_rounds)
    else:
        controller.run_round(args.round, args.n_samples)


if __name__ == "__main__":
    main()
