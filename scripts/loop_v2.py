#!/usr/bin/env python3
"""
Compare radial detector integration or peak settings against a declared .chi reference.

Use --independent for the matched detector and reference paths. It requires a
matching .poni for every image. Agreement alone cannot establish independent accuracy.
The default mode processes the same reference twice with different peak settings.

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
    chi_profile,
    detection_width,
    ordered_profile,
    detect_peaks_in_chi,
    match_peaks,
    compute_curve_correlation,
)
from giwaxs_agent.tools.io_tools import (
    read_detector_image,
    integrate_1d_profile,
    load_calibration,
    resolve_wavelength,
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
    wavelength: Optional[float] = None
    wavelength_search: bool = False
    pixel_size_um: Optional[float] = None
    detector_distance_mm: Optional[float] = None
    incident_angle_deg: Optional[float] = None
    npt_qip: int = 500
    npt_qoop: int = 500
    npt_1d: int = 1000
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
            wavelength=beam.get("wavelength_angstrom"),
            wavelength_search=beam.get("wavelength_search", False),
            pixel_size_um=beam.get("pixel_size_um"),
            detector_distance_mm=beam.get("detector_distance_mm"),
            incident_angle_deg=beam.get("incident_angle_deg"),
            npt_qip=pipe["integration"]["npt_qip"],
            npt_qoop=pipe["integration"]["npt_qoop"],
            npt_1d=pipe["integration"].get("npt_1d", 1000),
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
            output_dir=Path(out["dir"]),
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
    poni_path: Optional[Path] = None


def scan_data_pool(config: LoopConfig) -> list[DataPair]:
    """Scan data directory for TIFF+.chi pairs."""
    pairs = []

    for ds in config.datasets:
        space_type = ds.get("space_type")
        if space_type not in ("2theta", "q_nm", "q_A"):
            raise ValueError("Each dataset needs space_type set to 2theta, q_nm or q_A")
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
            poni = None
            if ds.get("poni_subdir"):
                poni = config.data_root / ds["poni_subdir"] / f"{tiff_name}.poni"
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
                poni_path=poni,
            ))

    return pairs


# ═══════════════════════════════════════════════════════════════════
# Pipeline Runner (bypass LangGraph, call tools directly)
# ═══════════════════════════════════════════════════════════════════

class PipelineRunner:
    """Run the GIWAXS pipeline directly on a TIFF image."""

    def __init__(self, config: LoopConfig):
        self.config = config

    @staticmethod
    def _get_integrator(poni_path, wavelength, header):
        """Each frame needs its own explicitly matched geometry."""
        if not poni_path or not Path(poni_path).is_file():
            raise ValueError("Independent comparison requires the matching .poni for each image")
        calibration = load_calibration(str(poni_path))
        resolve_wavelength(calibration, wavelength, header)
        return calibration["ai"]

    def run(self, tiff_path: Path, wavelength: Optional[float],
            incident_angle: Optional[float] = None,
            prominence: Optional[float] = None,
            min_snr: Optional[float] = None,
            chi_q: Optional[np.ndarray] = None,
            chi_I: Optional[np.ndarray] = None,
            poni_path: Optional[Path] = None,
            ) -> dict[str, Any]:
        """Process one sample — either from TIFF or using .chi 1D curve directly.

        A paired chi_q/chi_I input checks consistency on an existing curve.
        An independent frame requires its own calibration for radial integration.
        """
        if incident_angle is None:
            incident_angle = self.config.incident_angle_deg
        if prominence is None:
            prominence = self.config.prominence
        if min_snr is None:
            min_snr = self.config.min_snr

        if (chi_q is None) != (chi_I is None):
            raise ValueError("Supply chi_q and chi_I together")
        use_chi_data = chi_q is not None
        if use_chi_data:
            q_1d, I_raw = ordered_profile(chi_q, chi_I)
        else:
            # Compare a radial reference with radial q, not a projection onto q_ip.
            frame = read_detector_image(str(tiff_path))
            ai = self._get_integrator(poni_path, wavelength, frame.get("header"))
            profile = integrate_1d_profile(frame["data"], ai, npt=self.config.npt_1d)
            q_1d, I_raw = ordered_profile(profile["q"], profile["I"])
            wavelength = ai.wavelength * 1e10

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
                fit = fit_peak_profile(q_arr, I_bg, rp["q_total"], rp["fwhm_q"])
                position = fit["q"]
                refined_peaks.append({
                    **rp,
                    "q_total": position,
                    "area": fit["area"],
                    "fwhm_q": fit["fwhm"] if fit["success"] else rp["fwhm_q"],
                    "method": "lmfit" if fit["success"] else "scipy",
                    "d_spacing": 2 * np.pi / position if position > 0 else 0,
                })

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
                       wavelength: Optional[float]) -> dict[str, Any]:
    """Load .chi file and detect ground truth peaks.

    Args:
        chi_path: Path to .chi file
        space_type: "2theta", "q_nm", or "q_A"
        wavelength: X-ray wavelength in Å (for 2θ→q conversion)

    Returns:
        dict with two_theta, q, intensity, peaks, wavelength
    """
    tth, q, intensity = chi_profile(parse_chi_file(chi_path), space_type, wavelength)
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
    """Detect peaks on an increasing q axis in inverse angstroms."""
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
        fwhm_q = detection_width(q, props, i)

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

    if not chi_peaks:
        raise ValueError("No reference peaks available to score")
    match = match_peaks(pipe_peaks, chi_peaks, tolerance_q)

    # No matched pair means a zero position score and an unknown error.
    dq = match["mean_delta_q"] if match["n_matched"] else None
    position_score = 1.0 - min(dq, 0.05) / 0.05 if dq is not None else 0.0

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

    curve_r = compute_curve_correlation(
        pipeline_result["q_1d"], pipeline_result["I_1d"], gt_result["q"], gt_result["intensity"]
    )

    return {
        "composite_score": float(composite),
        "precision": match["precision"],
        "recall": match["recall"],
        "f1": match["f1"],
        "mean_delta_q": dq,
        "max_delta_q": match["max_delta_q"] if match["n_matched"] else None,
        "n_matched": match["n_matched"],
        "n_pipeline_peaks": match["n_pipeline"],
        "n_chi_peaks": match["n_chi"],
        "position_score": position_score,
        "coverage": coverage,
        "curve_correlation": curve_r,
        "wavelength_used": pipeline_result.get("wavelength", gt_result.get("wavelength")),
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
        mode = "detector_vs_reference" if self.independent else "same_profile"
        print(f"  Comparison mode: {mode}")
        if self.config.wavelength_search:
            raise ValueError("Wavelength inference is disabled. Supply the measurement in wavelength_angstrom.")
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
        if not selected:
            raise ValueError("No paired images and .chi profiles selected")

        results = []
        auto_accept = []
        flagged = []
        rejected = []

        for i, pair in enumerate(selected):
            print(f"\n  [{i+1}/{len(selected)}] {pair.sample_id} "
                  f"({pair.material}, {pair.space_type})", end=" ", flush=True)

            t_start = time.time()

            try:
                if self.independent and (not pair.poni_path or not pair.poni_path.is_file()):
                    raise ValueError("Independent comparison needs the frame's .poni in poni_subdir")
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
                        poni_path=pair.poni_path,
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
                delta = score["mean_delta_q"]
                delta_text = f"{1000 * delta:.1f}mÅ⁻¹" if delta is not None else "unmatched"
                print(f"→ {decision}  "
                      f"score={composite:.3f}  "
                      f"P={score['precision']:.2f} R={score['recall']:.2f}  "
                      f"Δq={delta_text}  "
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
        scored = [r for r in results if "composite_score" in r]
        deltas = [r["mean_delta_q"] for r in scored if r["mean_delta_q"] is not None]
        summary = {
            "comparison_mode": mode,
            "n_scored": len(scored),
            "n_errors": n_total - len(scored),
            "n_with_matches": len(deltas),
            "round": round_n,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_samples": n_total,
            "n_auto_accept": len(auto_accept),
            "n_flagged": len(flagged),
            "n_rejected": len(rejected),
            "auto_accept_rate": len(auto_accept) / len(scored) if scored else None,
            "avg_composite": float(np.mean([r["composite_score"] for r in scored])) if scored else None,
            "avg_f1": float(np.mean([r["f1"] for r in scored])) if scored else None,
            "avg_delta_q": float(np.mean(deltas)) if deltas else None,
            "parameters_used": dict(self.current_params),
        }

        # Save
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        round_path = self.config.output_dir / f"round_{round_n:03d}.json"
        with open(round_path, "w") as f:
            json.dump({"summary": summary, "results": results}, f,
                      indent=2, default=float, ensure_ascii=False, allow_nan=False)

        if summary["n_errors"]:
            raise RuntimeError(
                f"Incomplete comparison ({len(scored)}/{n_total} scored). Check the round JSON before retrying."
            )
        self.state["rounds"].append(summary)
        self.state["total_processed"] += n_total
        self.state["total_auto"] += len(auto_accept)
        self._save_state()

        print(f"\n  ── Round {round_n} Summary ──")
        print(f"  ✅ Auto:    {summary['n_auto_accept']}/{n_total} "
              f"({summary['auto_accept_rate']:.1%})")
        print(f"  🔧 Flagged: {summary['n_flagged']}/{n_total}")
        print(f"  ❌ Reject:  {summary['n_rejected']}/{n_total}")
        delta = summary["avg_delta_q"]
        delta_text = f"{1000 * delta:.1f}mÅ⁻¹" if delta is not None else "unmatched"
        print(f"  Avg score {summary['avg_composite']:.3f}  F1={summary['avg_f1']:.3f}  Δq={delta_text}")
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
        mode = "detector_vs_reference" if self.independent else "same_profile"
        if any(r.get("comparison_mode") != mode for r in rounds[-(n+1):]):
            return False
        recent = [r["auto_accept_rate"] for r in rounds[-(n+1):]]
        deltas = [abs(recent[i+1] - recent[i]) for i in range(len(recent)-1)]
        stable = all(d < self.config.convergence_delta for d in deltas)
        good_enough = recent[-1] >= 0.70
        return stable and good_enough

    def run(self, max_rounds: int = 5, n_samples: Optional[list[int]] = None) -> dict:
        """Run the full loop to convergence."""
        if n_samples is None:
            n_samples = self.config.round_samples
        if not n_samples or max_rounds < 1:
            raise ValueError("Provide at least one round and a nonempty sample schedule")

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

def main(argv=None):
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
                        help="Compare radial image integration using matched .poni files against .chi profiles")
    args = parser.parse_args(argv)
    if min(args.round, args.n_samples, args.max_rounds) < 1:
        parser.error("Round and sample counts must be positive")
    try:
        config = LoopConfig.from_yaml(Path(args.config))
        controller = LoopController(config, independent=args.independent)
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        print(f"Data root: {config.data_root}")
        print(f"Total TIFF files: {len(controller.pairs)}")
        print(f"TIFF+.chi pairs:  {len(controller.pairs_with_chi)}")
        if args.independent:
            ready = sum(p.poni_path is not None and p.poni_path.is_file() for p in controller.pairs_with_chi)
            print(f"Matching .poni paths present (contents unchecked) {ready}/{len(controller.pairs_with_chi)}")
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

    try:
        if args.full:
            controller.run(max_rounds=args.max_rounds)
        else:
            controller.run_round(args.round, args.n_samples)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
