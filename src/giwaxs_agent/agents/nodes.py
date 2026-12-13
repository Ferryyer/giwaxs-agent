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
    QualityMetrics,
    ReciprocalSpaceMap,
)
from giwaxs_agent.tools.io_tools import (
    apply_corrections,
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
    phase_review_required,
    read_detector_image,
    resolve_wavelength,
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

    Sets: image_data, image_header, error (if corrupt)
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

        # Header wavelengths are cross-checks, not replacements for explicit inputs.
        logger.info("Ingested %s: format=%s shape=%s", Path(path).name, fmt, shape)
        return {
            "image_data": data,
            "image_header": header,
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

_MAX_RESIDUAL_DEG = 0.02


def _calibration_residual(calibration: dict[str, Any] | None) -> float | None:
    """Unknown is a distinct state from a measured zero."""
    value = (calibration or {}).get("residual_2theta")
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Calibration residual must be finite and nonnegative in degrees")
    try:
        residual = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Calibration residual must be finite and nonnegative in degrees") from None
    if not np.isfinite(residual) or residual < 0:
        raise ValueError("Calibration residual must be finite and nonnegative in degrees")
    if residual > _MAX_RESIDUAL_DEG:
        raise ValueError(f"Calibration residual {residual:g} deg exceeds {_MAX_RESIDUAL_DEG:g} threshold")
    return residual


def agent_calibration(state: GIWAXSState) -> dict[str, Any]:
    """Load experiment geometry without inventing a calibration residual."""
    supplied = state.get("calibration") or {}
    path = supplied.get("poni_path")
    if not path or not Path(path).is_file():
        return {"error": "An experiment-matched .poni file is required before integration.",
                "pipeline_status": "paused", "human_pending": True}
    try:
        residual = _calibration_residual(supplied)
        cal = load_calibration(path, expected_sha256=supplied.get("poni_sha256"))
        wavelength, source = resolve_wavelength(cal, state.get("wavelength"), state.get("image_header"))
        result: CalibrationResult = {
            "poni_path": path,
            "poni_sha256": cal["poni_sha256"],
            "residual_2theta": residual,
            "wavelength_source": source,
            "geometry_params": cal["geometry_params"],
            "detector_name": cal.get("detector", "unknown"),
            "pixel_size": cal["pixel_size"],
        }
        return {"calibration": result, "wavelength": wavelength, "error": None}
    except Exception as exc:
        logger.error("Calibration failed: %s", exc)
        return {"error": str(exc), "pipeline_status": "paused", "human_pending": True}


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
    incident_angle = state.get("incident_angle")

    if data is None:
        return {"error": "No image data for integration", "pipeline_status": "failed"}

    if cal is None:
        return {"error": "No calibration for integration", "pipeline_status": "failed"}

    try:
        if isinstance(incident_angle, (bool, np.bool_)):
            raise ValueError
        incident_angle = float(incident_angle)
        if not np.isfinite(incident_angle):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        return {"error": "Supply the experiment incident angle in degrees for 2D integration.",
                "pipeline_status": "paused", "human_pending": True}

    try:
        # A review may separate loading the geometry from this integration.
        _calibration_residual(cal)
        cal_result = load_calibration(cal["poni_path"], expected_sha256=cal.get("poni_sha256"))
        resolve_wavelength(cal_result, state.get("wavelength"), state.get("image_header"))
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
        # Keep placeholders so match indices still address the original peak list.
        d_spacings = [p.get("d_spacing", 0.0) for p in peaks]
        intensities = [p.get("intensity", 0.0) for p in peaks]
        if not any(d is not None and np.isfinite(d) and d > 0 for d in d_spacings):
            return {"phases": [], "error": "No valid d-spacings from peaks"}

        phases = match_phases_database(d_spacings, intensities, str(_DEFAULT_PHASE_DB))
        ambiguous = phase_review_required(phases)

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

        residual = _calibration_residual(cal)
        cal_quality = None if residual is None else max(0.0, 1.0 - residual / _MAX_RESIDUAL_DEG)
        phase_ambiguity = phase_review_required(phases)

        # The composite is undefined when one of its required terms is missing.
        overall = None
        if cal_quality is not None:
            peak_conf = np.mean([p["confidence"] for p in peaks]) if peaks else 0.0
            phase_conf = phases[0]["confidence"] if phases else 0.0
            score = 0.3 * cal_quality + 0.3 * peak_conf + 0.2 * phase_conf + 0.2 * min(snr / 20, 1.0)
            overall = round(float(score), 3) if np.isfinite(score) else None

        quality: QualityMetrics = {
            "overall_confidence": overall,
            "calibration_quality": round(cal_quality, 3) if cal_quality is not None else None,
            "snr_estimate": round(snr, 1),
            "peak_count": len(peaks),
            "potential_artifacts": artifacts,
            "phase_ambiguity_flag": phase_ambiguity,
            # A single frame provides no time series for the beam damage check.
            "beam_damage_detected": None,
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
            group = f" ({top['space_group']})" if top.get("space_group") else ""
            summary_parts.append(
                f"Leading phase candidate {top['name']}{group}, "
                f"reference coverage {top['matching_score']:.2%} "
                f"({top['matched_count']}/{top['total_ref_peaks']} distinct spacings)"
            )
        else:
            summary_parts.append("No matching phase candidates")
        if orientations:
            classes = [o["classification"] for o in orientations]
            edge_on = classes.count("edge-on")
            face_on = classes.count("face-on")
            summary_parts.append(
                f"Orientation: {edge_on} edge-on, {face_on} face-on, "
                f"{len(classes) - edge_on - face_on} other"
            )
        if residual is None:
            summary_parts.append("Calibration residual unavailable. Overall score withheld pending review")
        elif overall is None:
            summary_parts.append("Overall score unavailable")
        else:
            summary_parts.append(f"2θ residual {residual:g}° and heuristic quality score {overall:.2%}")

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

        logger.info("Report generated: overall_confidence=%s", overall)

        return {
            "report": report,
            "quality": quality,
            "pipeline_status": "paused" if overall is None else "completed",
            "human_pending": bool(state.get("human_pending")) or overall is None,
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

    try:
        residual = _calibration_residual(state.get("calibration"))
    except ValueError as exc:
        return {"pipeline_status": "paused", "human_pending": True, "error": str(exc)}

    if quality is not None:
        score = quality.get("overall_confidence")
        if residual is None or score is None or not np.isfinite(score) or score < 0.6:
            return {"pipeline_status": "paused", "human_pending": True}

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
