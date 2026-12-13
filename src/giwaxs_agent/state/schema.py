"""
GIWAXS Agent State Schema — TypedDict definitions for the LangGraph StateGraph.

All state flows through GIWAXSState, with sub-states for major subgraphs.
Parallel fan-in uses Annotated[list, add] reducers.
"""

from typing import Annotated, Any, Optional, TypedDict

import operator

import numpy as np
from langgraph.graph import add_messages


# ---------------------------------------------------------------------------
# Core Data Types
# ---------------------------------------------------------------------------

class CalibrationResult(TypedDict):
    """Geometry calibration result from pyFAI."""
    poni_path: str
    poni_sha256: str                      # exact .poni bytes used for this run
    residual_2theta: Optional[float]      # degrees, unknown unless supplied
    wavelength_source: str                # poni or provided
    geometry_params: dict[str, float]      # dist, poni1, poni2, rot1, rot2, rot3
    detector_name: str
    pixel_size: float                      # first detector axis, mm


class ReciprocalSpaceMap(TypedDict):
    """2D reciprocal-space map from FiberIntegrator."""
    q_ip: Any                              # np.ndarray (npt_qip,) — in-plane q (A^-1)
    q_oop: Any                             # np.ndarray (npt_qoop,) — out-of-plane q (A^-1)
    intensity: Any                         # np.ndarray (npt_qoop, npt_qip)
    mask: Optional[Any]                    # np.ndarray boolean mask
    q_range: tuple[float, float]           # (q_min, q_max)
    incident_angle: float                  # degrees


class DetectedPeak(TypedDict):
    """A single detected Bragg peak."""
    q_xy: float                            # A^-1
    q_z: float                             # A^-1 (0 if from 1D profile)
    q_total: float                         # A^-1 = sqrt(q_xy^2 + q_z^2)
    d_spacing: float                       # A
    intensity: float                       # arb. units
    fwhm_q: float                          # A^-1
    confidence: float                      # 0–1
    character: str                         # "ring" | "arc" | "spot"
    method: str                            # "gixi" | "scipy" | "lmfit"


class PhaseAssignment(TypedDict):
    """Phase identification result."""
    name: str                              # e.g. "alpha-FAPbI3"
    formula: str                           # e.g. "FAPbI3"
    space_group: str                       # e.g. "Pm-3m"
    lattice: dict[str, float]              # {"a": ..., "b": ..., "c": ..., "alpha": ..., "beta": ..., "gamma": ...}
    matching_score: float                  # unique matched / unique reference positions
    matched_peak_indices: list[int]        # indices into the original detected_peaks list
    matched_reference_indices: list[int]   # paired indices into the phase's d_spacings
    matched_count: int
    total_ref_peaks: int
    mean_relative_error: float
    meets_threshold: bool
    confidence: float                      # coverage alias, not a probability


class OrientationResult(TypedDict):
    """Orientation analysis result for one reflection."""
    reflection: str                        # e.g. "(100)"
    hermans_factor: float                  # -0.5 to 1.0
    chi_profile: dict[str, Any]            # {"chi": list[float], "intensity_corrected": list[float]}
    pole_figure: dict[str, Any]            # {"chi": list[float], "intensity": list[float]}
    classification: str                    # "edge-on" | "face-on" | "random" | "mixed"
    mosaic_width: float                    # degrees (FWHM of orientation distribution)
    component_fractions: dict[str, float]  # {"edge_on": 0.6, "face_on": 0.2, "random": 0.2}


class QualityMetrics(TypedDict):
    """Composite quality assessment."""
    overall_confidence: Optional[float]    # composite heuristic, unavailable without residual
    calibration_quality: Optional[float]   # based on residual
    snr_estimate: float
    peak_count: int
    potential_artifacts: list[str]         # e.g. ["beam_damage_PbI2", "missing_wedge"]
    phase_ambiguity_flag: bool
    beam_damage_detected: Optional[bool]   # no time series for a single frame


class AnalysisReport(TypedDict):
    """Final structured analysis report."""
    summary: str                           # VLM-generated natural language
    phases: list[PhaseAssignment]
    orientations: list[OrientationResult]
    crystallite_sizes: dict[str, float]    # nm per phase
    quality: QualityMetrics
    figure_paths: list[str]                # paths to generated plots
    raw_json: str                          # full structured output


# ---------------------------------------------------------------------------
# Main State Graph TypedDict
# ---------------------------------------------------------------------------

class GIWAXSState(TypedDict, total=False):
    """Central state flowing through the 8-agent DAG.

    Uses total=False so nodes can return partial dicts for state updates.
    Parallel branches use Annotated[list, add] to merge results.
    """

    # ---- Input ----
    raw_image_path: str
    image_data: Optional[Any]              # np.ndarray (H, W)
    image_header: Optional[dict[str, Any]] # metadata from fabio
    incident_angle: Optional[float]        # degrees, user-provided
    wavelength: Optional[float]            # Angstrom, from .poni or user
    calibrant: str                         # "LaB6" | "CeO2" | "AgBh"

    # ---- Calibration ----
    calibration: Optional[CalibrationResult]

    # ---- Integration ----
    reciprocal_map: Optional[ReciprocalSpaceMap]
    integrated_1d: Optional[dict[str, Any]]  # {"q": ndarray, "I": ndarray, "sigma": ndarray}

    # ---- Accumulated Analysis (Annotated with add() for parallel fan-in) ----
    detected_peaks: Annotated[list[DetectedPeak], operator.add]
    phases: Annotated[list[PhaseAssignment], operator.add]
    orientations: Annotated[list[OrientationResult], operator.add]

    # ---- Report ----
    report: Optional[AnalysisReport]
    quality: Optional[QualityMetrics]

    # ---- Control Flow ----
    retry_count: int
    error: Optional[str]
    orientation_error: Optional[str]       # separate channel for concurrent branch errors
    messages: Annotated[list[Any], add_messages]
    human_pending: bool                    # True when awaiting human input
    human_feedback: Optional[dict[str, Any]]
    pipeline_status: str                   # "running" | "paused" | "completed" | "failed"


# ---------------------------------------------------------------------------
# Subgraph States
# ---------------------------------------------------------------------------

class CalibrationState(TypedDict):
    """State for the calibration subgraph."""
    image_path: str
    calibrant: str
    wavelength: float
    residual: float
    convergence: bool
    human_approved: bool


class PeakDetectionState(TypedDict):
    """State for the peak detection subgraph."""
    reciprocal_intensity: Any             # np.ndarray 2D
    integrated_1d: Optional[dict[str, Any]]
    method: str                            # "gixi" | "scipy" | "both"
    detected: list[DetectedPeak]


class PhaseIDState(TypedDict):
    """State for the phase identification subgraph."""
    d_spacings: list[float]
    peak_intensities: list[float]
    tolerance: float                       # relative d-spacing tolerance
    candidates: list[PhaseAssignment]
    vlm_consulted: bool
    human_ranked: bool
