"""
GIWAXS Agent Nodes — 8 LangGraph agent node functions.

Each node:
  - Takes GIWAXSState, returns dict[str, Any] (partial state update)
  - Calls tools from giwaxs_agent.tools
  - Sets error state on failure (max 3 retries)
  - Reports confidence scores
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from giwaxs_agent.state.schema import (
    CalibrationResult,
    DetectedPeak,
    GIWAXSState,
    OrientationResult,
    PhaseAssignment,
    QualityMetrics,
    ReciprocalSpaceMap,
)
from giwaxs_agent.tools.io_tools import (
    apply_corrections,
    check_beam_damage,
    compute_d_spacings,
    compute_hermans_factor,
    detect_peaks_1d,
    estimate_snr,
    extract_tube_cut,
    fit_peak_profile,
    integrate_1d_profile,
    integrate_giwaxs_2d,
    load_calibration,
    match_phases_database,
    read_detector_image,
    save_calibration,
    subtract_background_snip,
)

logger = logging.getLogger(__name__)

# Default phase database shipped inside the Python package.
_DEFAULT_PHASE_DB = Path(__file__).resolve().parent.parent / "data" / "perovskite_phases.yaml"


# ===========================================================================
# AGENT 1: Entry Point / Image Ingestion
# ===========================================================================

def agent_ingestion(state: GIWAXSState) -> dict[str, Any]:
    """Read detector image via fabio, validate format, extract metadata.

    Sets: image_data, image_header, wavelength (if in header), error (if corrupt)
    """
    path = state.get("raw_image_path", "")
    if not path or not Path(path).exists():
        return {"error": f"Image not found: {path}", "pipeline_status": "failed"}

    try:
        result = read_detector_image(path)
        data = result["data"]
        header = result["header"]
        shape = result["shape"]
        fmt = result["format"]

        # Validate: reject empty or clearly corrupt frames
        if data is None or data.size == 0:
            return {"error": "Empty image data", "pipeline_status": "failed"}

        if np.all(data == 0) or np.all(np.isnan(data)):
            return {"error": "Image contains only zeros or NaN", "pipeline_status": "failed"}

        # Extract wavelength from header if available
        wavelength = None
        for key in ("Wavelength", "wavelength", "WaveLength", "MONOCHROMATOR_WAVELENGTH"):
            if key in header:
                wavelength = float(header[key])
                break

        logger.info(
            "Ingested %s: format=%s shape=%s wavelength=%s",
            Path(path).name, fmt, shape, wavelength,
        )

        return {
            "image_data": data,
            "image_header": header,
            "wavelength": wavelength or state.get("wavelength"),
            "retry_count": 0,
            "error": None,
        }

    except Exception as e:
        logger.error("Ingestion failed for %s: %s", path, e)
        retry = state.get("retry_count", 0) + 1
        if retry >= 3:
            return {"error": str(e), "pipeline_status": "failed", "retry_count": retry}
        return {"error": str(e), "retry_count": retry}


# ===========================================================================
# AGENT 2: Calibration
# ===========================================================================

def agent_calibration(state: GIWAXSState) -> dict[str, Any]:
    """Load or perform geometry calibration.

    If poni_path is in state, loads it.
    Otherwise, runs automated calibration from standard sample.

    Sets: calibration (CalibrationResult)
    """
    poni_path = state.get("calibration", {}).get("poni_path", "") if state.get("calibration") else ""

    try:
        if poni_path and Path(poni_path).exists():
            # Load existing calibration
            cal = load_calibration(poni_path)
            result: CalibrationResult = {
                "poni_path": poni_path,
                "residual_2theta": 0.0,  # pre-calibrated, residual unknown
                "geometry_params": cal["geometry_params"],
                "detector_name": cal.get("detector", "unknown"),
                "pixel_size": cal.get("pixel_size", 0.0),
            }
            return {"calibration": result, "wavelength": cal["wavelength"]}

        else:
            # No calibration file — flag for human review with standard sample
            # In production, this would trigger pyFAI.calibration workflow:
            #   preprocess → PeakPicker → ring assignment → SLSQP refinement
            calibrant = state.get("calibrant", "LaB6")
            return {
                "error": (
                    f"No .poni file found. Run pyFAI-calib2 with {calibrant} standard "
                    f"or provide a .poni path in state['calibration']['poni_path']."
                ),
                "pipeline_status": "paused",
                "human_pending": True,
            }

    except Exception as e:
        logger.error("Calibration failed: %s", e)
        retry = state.get("retry_count", 0) + 1
        return {"error": str(e), "retry_count": retry}


# ===========================================================================
# AGENT 3: Integration
# ===========================================================================

def agent_integration(state: GIWAXSState) -> dict[str, Any]:
    """Perform GIWAXS reciprocal-space integration.

    Promotes AzimuthalIntegrator → FiberIntegrator, applies corrections.
    Produces 2D reciprocal-space map + 1D integrated profile.

    Sets: reciprocal_map, integrated_1d
    """
    data = state.get("image_data")
    cal = state.get("calibration")
    incident_angle = state.get("incident_angle", 0.15)

    if data is None:
        return {"error": "No image data for integration", "pipeline_status": "failed"}

    if cal is None:
        return {"error": "No calibration for integration", "pipeline_status": "failed"}

    try:
        # Load AI from .poni
        cal_result = load_calibration(cal["poni_path"])
        ai = cal_result["ai"]

        # Apply corrections
        corrected = apply_corrections(data, ai)

        # 2D GIWAXS integration
        giwaxs_result = integrate_giwaxs_2d(
            corrected, ai, incident_angle=incident_angle,
        )

        q_ip = giwaxs_result["q_ip"]
        q_oop = giwaxs_result["q_oop"]
        intensity_2d = giwaxs_result["intensity"]

        # Background subtraction
        intensity_bgsub = subtract_background_snip(intensity_2d)

        # 1D integration (full ring)
        result_1d = integrate_1d_profile(data, ai)

        recip_map: ReciprocalSpaceMap = {
            "q_ip": q_ip,
            "q_oop": q_oop,
            "intensity": intensity_bgsub,
            "mask": None,
            "q_range": (float(np.min(q_ip)), float(np.max(q_ip))),
            "incident_angle": incident_angle,
        }

        logger.info(
            "Integration complete: q_ip=[%.3f, %.3f], q_oop=[%.3f, %.3f]",
            np.min(q_ip), np.max(q_ip), np.min(q_oop), np.max(q_oop),
        )

        return {
            "reciprocal_map": recip_map,
            "integrated_1d": result_1d,
            "error": None,
        }

    except Exception as e:
        logger.error("Integration failed: %s", e)
        retry = state.get("retry_count", 0) + 1
        return {"error": str(e), "retry_count": retry}


# ===========================================================================
# AGENT 4: Peak Detection
# ===========================================================================

def agent_peak_detection(state: GIWAXSState) -> dict[str, Any]:
    """Detect Bragg peaks using dual-strategy approach.

    Primary: gixi Faster R-CNN on 2D map (if available).
    Fallback: scipy peak finding + lmfit pseudo-Voigt fitting on 1D profile.

    Sets: detected_peaks (via Annotated[list, add])
    """
    recip = state.get("reciprocal_map")
    profile_1d = state.get("integrated_1d")

    if recip is None and profile_1d is None:
        return {"error": "No integration results for peak detection"}

    detected: list[DetectedPeak] = []

    try:
        # Strategy 1: Try gixi Faster R-CNN on 2D map
        if recip is not None:
            try:
                from giwaxs_agent.tools.io_tools import detect_peaks_1d as _unused  # placeholder
                # In production: import gixi; gixi_peaks = gixi.detect(recip["intensity"])
                # For now, fall through to scipy
                logger.info("gixi not available — falling back to scipy 1D detection")
            except ImportError:
                logger.info("gixi not installed — using scipy 1D detection")

        # Strategy 2: scipy + lmfit on 1D profile
        has_1d = (
            profile_1d is not None
            and profile_1d.get("q") is not None
            and profile_1d.get("I") is not None
        )

        if has_1d:
            q = np.asarray(profile_1d["q"])
            I = np.asarray(profile_1d["I"])

            # SNIP background subtraction on 1D
            I_clean = subtract_background_snip(I)

            # Find peaks
            raw_peaks = detect_peaks_1d(q, I_clean, prominence=3.0)

            # Refine each peak with lmfit
            for rp in raw_peaks:
                refined = fit_peak_profile(q, I_clean, rp["q_total"])
                d = 2 * np.pi / refined["q"] if refined["q"] > 0 else 0.0

                peak: DetectedPeak = {
                    "q_xy": rp.get("q_xy", 0.0),
                    "q_z": rp.get("q_z", 0.0),
                    "q_total": refined["q"],
                    "d_spacing": d,
                    "intensity": rp["intensity"],
                    "fwhm_q": refined["fwhm"] if refined["success"] else rp["fwhm_q"],
                    "confidence": float(rp["confidence"]),
                    "character": "ring",
                    "method": "lmfit" if refined["success"] else "scipy",
                }
                detected.append(peak)

        logger.info("Peak detection: found %d peaks", len(detected))

        return {
            "detected_peaks": detected,
            "error": None,
        }

    except Exception as e:
        logger.error("Peak detection failed: %s", e)
        retry = state.get("retry_count", 0) + 1
        return {"error": str(e), "retry_count": retry}


# ===========================================================================
# AGENT 5: Phase Identification
# ===========================================================================

def agent_phase_identification(state: GIWAXSState) -> dict[str, Any]:
    """Match detected peaks against perovskite phase database.

    Sets: phases (via Annotated[list, add])
    """
    peaks = state.get("detected_peaks", [])

    if not peaks:
        return {"error": "No peaks for phase identification"}

    try:
        d_spacings = [p["d_spacing"] for p in peaks if p.get("d_spacing", 0) > 0]
        intensities = [p["intensity"] for p in peaks]

        if not d_spacings:
            return {"phases": [], "error": "No valid d-spacings from peaks"}

        # Match against database
        db_path = _DEFAULT_PHASE_DB
        candidates = match_phases_database(d_spacings, intensities, str(db_path))

        phases: list[PhaseAssignment] = []
        for c in candidates:
            ph: PhaseAssignment = {
                "name": c["name"],
                "formula": c.get("formula", ""),
                "space_group": c.get("space_group", ""),
                "lattice": c.get("lattice", {}),
                "matching_score": c["matching_score"],
                "matched_peak_indices": c.get("matched_peak_indices", []),
                "confidence": c.get("confidence", 0.0),
            }
            phases.append(ph)

        # Flag ambiguity
        ambiguous = len(phases) > 1 and phases[0]["matching_score"] < 0.8

        logger.info(
            "Phase ID: %d candidates, top=%s (score=%.2f), ambiguous=%s",
            len(phases),
            phases[0]["name"] if phases else "none",
            phases[0]["matching_score"] if phases else 0,
            ambiguous,
        )

        return {
            "phases": phases,
            "error": None,
            "human_pending": ambiguous,
        }

    except Exception as e:
        logger.error("Phase identification failed: %s", e)
        return {"error": str(e)}


# ===========================================================================
# AGENT 6: Orientation Analysis
# ===========================================================================

def agent_orientation(state: GIWAXSState) -> dict[str, Any]:
    """Analyze crystallographic orientation.

    Extracts tube cuts, computes Herman's factor, classifies orientation.

    Sets: orientations (via Annotated[list, add])
    """
    recip = state.get("reciprocal_map")
    peaks = state.get("detected_peaks", [])
    phases = state.get("phases", [])

    if recip is None:
        return {"error": "No reciprocal map for orientation analysis"}

    if not peaks:
        return {"orientations": [], "error": "No peaks for orientation analysis"}

    try:
        q_ip = np.asarray(recip["q_ip"])
        q_oop = np.asarray(recip["q_oop"])
        intensity = np.asarray(recip["intensity"])

        orientations: list[OrientationResult] = []

        # Analyze orientation for each strong peak
        strong_peaks = [p for p in peaks if p.get("confidence", 0) > 0.5][:10]

        for pk in strong_peaks:
            q_center = pk["q_total"]
            if q_center <= 0:
                continue

            # Extract azimuthal tube cut
            tube = extract_tube_cut(q_ip, q_oop, intensity, q_center)

            if tube["chi"] is None or len(tube["chi"]) < 10:
                continue

            # Lorentz correction: multiply by sin(chi)
            chi_rad = np.radians(tube["chi"])
            sin_chi = np.abs(np.sin(chi_rad))
            sin_chi = np.where(sin_chi < 1e-6, 1e-6, sin_chi)  # avoid zero
            I_corrected = tube["I_subtracted"] * sin_chi

            # Compute Herman's factor
            hf_result = compute_hermans_factor(tube["chi"], I_corrected)

            # Estimate mosaic width (FWHM of orientation distribution)
            half_max = np.max(I_corrected) / 2
            above = I_corrected > half_max
            mosaic_width = (
                (np.max(tube["chi"][above]) - np.min(tube["chi"][above]))
                if np.any(above) else 90.0
            )

            # Determine reflection label from phase info
            reflection = f"q={q_center:.3f}"

            ori: OrientationResult = {
                "reflection": reflection,
                "hermans_factor": hf_result["hermans_f"],
                "chi_profile": {
                    "chi": tube["chi"].tolist(),
                    "intensity_corrected": I_corrected.tolist(),
                },
                "pole_figure": {
                    "chi": tube["chi"].tolist(),
                    "intensity": tube["I_subtracted"].tolist(),
                },
                "classification": hf_result["classification"],
                "mosaic_width": float(mosaic_width),
                "component_fractions": {},
            }
            orientations.append(ori)

        logger.info("Orientation analysis: %d reflections analyzed", len(orientations))

        return {
            "orientations": orientations,
            "error": None,
        }

    except Exception as e:
        logger.error("Orientation analysis failed: %s", e)
        return {"error": str(e)}


# ===========================================================================
# AGENT 7: Report Generation
# ===========================================================================

def agent_report(state: GIWAXSState) -> dict[str, Any]:
    """Generate structured analysis report.

    Synthesizes all upstream results into AnalysisReport with quality metrics.

    Sets: report, quality
    """
    peaks = state.get("detected_peaks", [])
    phases = state.get("phases", [])
    orientations = state.get("orientations", [])
    cal = state.get("calibration")
    image_data = state.get("image_data")

    try:
        # ---- Quality Metrics ----
        snr = 0.0
        if image_data is not None:
            snr = estimate_snr(image_data)

        artifacts: list[str] = []
        # Check for missing wedge (GI geometry inherent)
        artifacts.append("missing_wedge")

        cal_quality = 1.0
        if cal and cal.get("residual_2theta", 0) > 0:
            cal_quality = max(0.0, 1.0 - cal["residual_2theta"] / 0.02)

        phase_ambiguity = len(phases) > 1 and phases[0].get("matching_score", 0) < 0.8

        # Overall confidence
        peak_conf = np.mean([p["confidence"] for p in peaks]) if peaks else 0.0
        phase_conf = phases[0]["confidence"] if phases else 0.0
        overall = 0.3 * cal_quality + 0.3 * peak_conf + 0.2 * phase_conf + 0.2 * min(snr / 20, 1.0)

        quality: QualityMetrics = {
            "overall_confidence": round(float(overall), 3),
            "calibration_quality": round(cal_quality, 3),
            "snr_estimate": round(snr, 1),
            "peak_count": len(peaks),
            "potential_artifacts": artifacts,
            "phase_ambiguity_flag": phase_ambiguity,
            "beam_damage_detected": False,
        }

        # ---- Crystallite sizes via Scherrer ----
        crystal_sizes: dict[str, float] = {}
        for pk in peaks:
            fwhm = pk.get("fwhm_q", 0)
            if pk.get("method") == "lmfit" and fwhm > 0:
                K = 0.9
                size_nm = (2 * np.pi * K) / (fwhm * 10)  # convert A^-1 → nm
                crystal_sizes[f"q={pk['q_total']:.3f}"] = round(size_nm, 1)

        # ---- Build report ----
        # In production, VLM generates the summary.
        summary_parts = []
        if phases:
            top = phases[0]
            summary_parts.append(
                f"Leading phase candidate {top['name']} ({top['space_group']}), "
                f"matching score: {top['matching_score']:.2%}"
            )
        if orientations:
            classes = [o["classification"] for o in orientations]
            edge_on = classes.count("edge-on")
            face_on = classes.count("face-on")
            summary_parts.append(
                f"Orientation: {edge_on} edge-on, {face_on} face-on, "
                f"{len(classes) - edge_on - face_on} other"
            )
        summary_parts.append(f"Quality: {quality['overall_confidence']:.2%} confidence")

        from giwaxs_agent.state.schema import AnalysisReport
        report: AnalysisReport = {
            "summary": "; ".join(summary_parts),
            "phases": phases,
            "orientations": orientations,
            "crystallite_sizes": crystal_sizes,
            "quality": quality,
            "figure_paths": [],
            "raw_json": "{}",
        }

        logger.info("Report generated: overall_confidence=%.3f", overall)

        return {
            "report": report,
            "quality": quality,
            "pipeline_status": "completed",
            "error": None,
        }

    except Exception as e:
        logger.error("Report generation failed: %s", e)
        return {"error": str(e)}


# ===========================================================================
# AGENT 8: Supervisor / Router
# ===========================================================================

def agent_supervisor(state: GIWAXSState) -> dict[str, Any]:
    """Route work based on quality checks and pipeline state.

    Called at multiple points in the DAG. Decides:
    - Whether to proceed or pause for human review
    - Whether to route to error recovery
    - Which parallel branches to fan out

    Returns routing decision in pipeline_status.
    """
    error = state.get("error")
    quality = state.get("quality")
    retry = state.get("retry_count", 0)
    human_pending = state.get("human_pending", False)

    # Max retries exceeded → fail
    if retry >= 3:
        return {
            "pipeline_status": "failed",
            "human_pending": True,
            "error": error or "Max retries exceeded",
        }

    # Critical error
    if error:
        return {"pipeline_status": "paused", "human_pending": True}

    # Human already reviewing → stay paused
    if human_pending:
        return {"pipeline_status": "paused"}

    # Quality gate: calibration residual
    cal = state.get("calibration")
    if cal and cal.get("residual_2theta", 0) > 0.02:
        return {
            "pipeline_status": "paused",
            "human_pending": True,
            "error": f"Calibration residual {cal['residual_2theta']:.3f} deg exceeds 0.02 threshold",
        }

    # Quality gate: overall confidence
    if quality and quality.get("overall_confidence", 0) < 0.6:
        return {
            "pipeline_status": "paused",
            "human_pending": True,
        }

    return {"pipeline_status": "completed" if state.get("report") else "running"}


def router_after_integration(state: GIWAXSState) -> str:
    """Conditional routing: after integration, fan out to parallel branches or pause.

    Returns:
        "parallel_fanout" if quality passes, "human_review" otherwise.
    """
    recip = state.get("reciprocal_map")
    if recip is None:
        return "human_review"

    # Quick quality check on 2D map
    intensity = np.asarray(recip.get("intensity", np.zeros((1, 1))))
    if intensity.size == 0 or np.all(intensity == 0):
        return "human_review"

    snr = estimate_snr(intensity)
    if snr < 3.0:
        return "human_review"

    return "parallel_fanout"


def router_peak_quality(state: GIWAXSState) -> str:
    """After peak detection: route based on confidence.

    Returns:
        "phase_id" if good, "human_review" if poor.
    """
    peaks = state.get("detected_peaks", [])
    if not peaks:
        return "human_review"

    avg_conf = np.mean([p.get("confidence", 0) for p in peaks])
    if avg_conf < 0.5:
        return "human_review"

    return "phase_id"
