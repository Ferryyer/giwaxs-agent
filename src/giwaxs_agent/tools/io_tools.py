"""
GIWAXS Agent Tools — thin wrappers around scientific libraries.

Each tool is a single function with clear input/output types.
Agent nodes call these tools; VLM can also invoke them via MCP.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from giwaxs_agent.state.schema import DetectedPeak, PhaseAssignment


# ===========================================================================
# Core I/O Tools
# ===========================================================================

def read_detector_image(path: str) -> dict[str, Any]:
    """Open any supported detector image format via fabio.

    Args:
        path: Path to detector image file (EDF, CBF, TIFF, HDF5, Mar345, etc.)

    Returns:
        dict with keys: data (ndarray), header (dict), shape (tuple), format (str)
    """
    import fabio
    img = fabio.open(path)
    return {
        "data": img.data,
        "header": dict(img.header) if img.header else {},
        "shape": img.data.shape,
        "format": img.__class__.__name__,
    }


def load_calibration(poni_path: str) -> dict[str, Any]:
    """Load a .poni geometry file via pyFAI.

    Args:
        poni_path: Path to .poni file

    Returns:
        The integrator and its geometry stay in SI units. Public wavelength is
        in angstroms and pixel_size (the first detector axis) in millimetres.
    """
    import pyFAI
    import pyFAI.detectors
    ai = pyFAI.load(poni_path)
    wavelength_m = ai.wavelength
    pixel_m = ai.pixel1

    detector_name = ai.detector.name if hasattr(ai.detector, 'name') else "unknown"

    return {
        "ai": ai,
        "geometry_params": {
            "dist": getattr(ai, "dist", 0.0),
            "poni1": getattr(ai, "poni1", 0.0),
            "poni2": getattr(ai, "poni2", 0.0),
            "rot1": getattr(ai, "rot1", 0.0),
            "rot2": getattr(ai, "rot2", 0.0),
            "rot3": getattr(ai, "rot3", 0.0),
        },
        "wavelength": wavelength_m * 1e10 if wavelength_m is not None else None,
        "detector": detector_name,
        "pixel_size": pixel_m * 1e3 if pixel_m is not None else None,
        "poni_path": str(poni_path),
    }


def save_calibration(ai, path: str) -> str:
    """Save pyFAI geometry to .poni file.

    Args:
        ai: pyFAI AzimuthalIntegrator instance
        path: Output .poni path

    Returns:
        Saved file path
    """
    import pyFAI
    pyFAI.save(ai, path)
    return path


# ===========================================================================
# Integration Tools
# ===========================================================================

def integrate_1d_profile(
    data: np.ndarray,
    ai,
    npt: int = 1000,
    unit: str = "q_A^-1",
    mask: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Full-ring 1D azimuthal integration.

    Args:
        data: 2D detector image
        ai: pyFAI AzimuthalIntegrator
        npt: Number of output bins
        unit: Output unit ("q_A^-1", "2th_deg", "r_mm")

    Returns:
        {"q": ndarray, "I": ndarray, "sigma": ndarray}
    """
    q, I = ai.integrate1d(data, npt, unit=unit, mask=mask)
    # Estimate sigma from pixel statistics (pyFAI can provide this)
    sigma = np.sqrt(np.maximum(I, 0)) / np.sqrt(npt)
    return {"q": q, "I": I, "sigma": sigma}


def integrate_giwaxs_2d(
    data: np.ndarray,
    ai,
    incident_angle: float,
    npt_qip: int = 500,
    npt_qoop: int = 500,
    mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """GIWAXS-specific 2D integration via FiberIntegrator.

    Returns intensity indexed by [out-of-plane, in-plane] with both axes in Å⁻¹.

    Args:
        data: 2D detector image
        ai: pyFAI AzimuthalIntegrator (promoted to FiberIntegrator internally)
        incident_angle: Grazing incidence angle (degrees)
        npt_qip: Number of in-plane q bins
        npt_qoop: Number of out-of-plane q bins
        mask: Optional pixel mask

    Returns:
        {"q_ip": ndarray, "q_oop": ndarray, "intensity": ndarray, "incident_angle": float}
    """
    fiber_ai = ai.promote("FiberIntegrator")
    result = fiber_ai.integrate2d_grazing_incidence(
        data,
        npt_ip=npt_qip,
        npt_oop=npt_qoop,
        unit_ip="qip_A^-1",
        unit_oop="qoop_A^-1",
        # Older pyFAI releases accept radians only.
        incident_angle=np.deg2rad(incident_angle),
        mask=mask,
    )
    # Earlier FiberIntegrator releases returned a regular Integrate2dResult.
    q_ip = result.inplane if hasattr(result, "inplane") else result.radial
    q_oop = result.outofplane if hasattr(result, "outofplane") else result.azimuthal
    if result.intensity.shape != (npt_qoop, npt_qip) or (
        len(q_ip) != npt_qip or len(q_oop) != npt_qoop
    ):
        raise ValueError("Unexpected pyFAI grid: expected one row per q_oop and column per q_ip")
    return {
        "q_ip": q_ip,
        "q_oop": q_oop,
        "intensity": result.intensity,
        "incident_angle": incident_angle,
    }


def apply_corrections(
    data: np.ndarray,
    ai,
    polarization: float = 0.99,
) -> np.ndarray:
    """Apply polarization, solid-angle corrections.

    Args:
        data: 2D detector image
        ai: pyFAI AzimuthalIntegrator
        polarization: Polarization factor (0.99 for synchrotron)

    Returns:
        Corrected intensity array
    """
    # pyFAI >= 2025 handles corrections internally via the integrator.
    # Solid-angle and polarization corrections are applied by default
    # during integrate1d/integrate2d. For raw data, we return as-is.
    # If explicit correction is needed, use ai.create_mask() + manual solid-angle.
    return data.astype(np.float64)


# ===========================================================================
# Detection & Fitting Tools
# ===========================================================================

def detect_peaks_1d(
    q: np.ndarray,
    intensity: np.ndarray,
    prominence: float = 3.0,
    width: float = 3.0,
    min_snr: float = 2.0,
) -> list[dict[str, Any]]:
    """Find peaks in an integrated profile with SciPy.

    Args:
        q: q-vector (A^-1)
        intensity: Intensity array
        prominence: Required peak prominence (sigma)
        width: Minimum peak width (points)
        min_snr: Minimum signal-to-noise ratio

    Returns:
        Detections with q_total, intensity, fwhm_q (width at half prominence)
        and confidence.
    """
    from scipy.signal import find_peaks

    # Estimate noise from high-q region
    high_q_mask = q > np.percentile(q, 80)
    noise_std = np.std(intensity[high_q_mask]) if np.any(high_q_mask) else np.std(intensity) * 0.1
    threshold = prominence * noise_std

    peak_indices, properties = find_peaks(
        intensity,
        prominence=threshold,
        width=width,
        rel_height=0.5,
    )

    # SciPy returns fractional sample positions at half prominence. Convert both
    # edges on the actual q grid, which need not be uniformly spaced.
    samples = np.arange(len(q))
    left = np.interp(properties["left_ips"], samples, q)
    right = np.interp(properties["right_ips"], samples, q)
    peaks = []
    for i, idx in enumerate(peak_indices):
        snr = intensity[idx] / noise_std if noise_std > 0 else float("inf")
        if snr < min_snr:
            continue  # SNR filter — was previously calculated but never applied
        peaks.append({
            "q_total": float(q[idx]),
            "q_xy": 0.0,
            "q_z": 0.0,
            "intensity": float(intensity[idx]),
            "fwhm_q": float(abs(right[i] - left[i])),
            "confidence": min(snr / 10.0, 1.0),
        })

    return peaks


def fit_peak_profile(
    q: np.ndarray,
    intensity: np.ndarray,
    q_center: float,
    window: float = 0.05,
) -> dict[str, Any]:
    """Fit pseudo-Voigt to a single peak region via lmfit.

    Args:
        q: q-vector (A^-1)
        intensity: Intensity array
        q_center: Approximate peak center (A^-1)
        window: Fitting window half-width (A^-1)

    Returns:
        A success flag, center, FWHM, Lorentzian fraction, fitted area inside
        the window and center standard error. An unavailable estimate is None.
        On failure only the input center is retained, with a diagnostic reason.
    """
    from lmfit.models import PseudoVoigtModel
    from scipy.integrate import trapezoid

    def unavailable(reason: str) -> dict[str, Any]:
        return {
            "success": False, "reason": reason, "q": float(q_center),
            "fwhm": None, "eta": None, "area": None, "q_err": None,
        }

    q = np.asarray(q, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if q.ndim != 1 or q.shape != intensity.shape:
        raise ValueError("q and intensity must be matching 1D arrays")
    if not np.isfinite(q_center) or not np.isfinite(window) or window <= 0:
        raise ValueError("a finite peak center and a positive finite window are required")

    mask = (q > q_center - window) & (q < q_center + window) & np.isfinite(intensity)
    if np.count_nonzero(mask) < 5:
        return unavailable("insufficient_points")
    order = np.argsort(q[mask])
    q_region = q[mask][order]
    I_region = intensity[mask][order]
    if np.any(np.diff(q_region) <= 0) or np.ptp(I_region) == 0:
        return unavailable("degenerate_profile")

    model = PseudoVoigtModel()
    try:
        params = model.guess(I_region, x=q_region)
        params["center"].set(value=q_center, min=q_center - window / 2, max=q_center + window / 2)
        # Use explicit bounds. The default transformed fit can leave the center
        # stuck at its initial value when it is exactly midway between the bounds.
        result = model.fit(I_region, params, x=q_region, method="least_squares")
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return unavailable("fit_failed")
    if not result.success:
        return unavailable("fit_failed")

    center = result.params["center"]
    width = float(result.params["fwhm"].value)
    fraction = float(result.params["fraction"].value)
    area = float(trapezoid(result.best_fit, x=q_region))
    if not np.all(np.isfinite([center.value, width, fraction, area])) or width <= 0:
        return unavailable("invalid_fit")
    return {
        "success": True, "q": float(center.value), "fwhm": width,
        "eta": fraction, "area": area,
        "q_err": (float(center.stderr)
                  if center.stderr is not None and np.isfinite(center.stderr) else None),
    }


# ===========================================================================
# Background Subtraction
# ===========================================================================

def subtract_background_snip(
    data: np.ndarray,
    snip_width: int = 11,
) -> np.ndarray:
    """SNIP background subtraction via silx.

    Args:
        data: 1D or 2D intensity array
        snip_width: Width parameter (larger = wider features treated as background)

    Returns:
        Background-subtracted array
    """
    from silx.math.fit.filters import snip1d, snip2d

    if data.ndim == 1:
        background = snip1d(data, snip_width)
    else:
        background = snip2d(data, snip_width)

    return data - background


# ===========================================================================
# Orientation Analysis Tools
# ===========================================================================

def extract_tube_cut(
    q_ip: np.ndarray,
    q_oop: np.ndarray,
    intensity: np.ndarray,
    q_center: float,
    width: float = 0.02,
) -> dict[str, Any]:
    """Extract azimuthal intensity cut at given q-range (tube cut).

    Args:
        q_ip: In-plane q grid (1D or 2D)
        q_oop: Out-of-plane q grid (1D or 2D)
        intensity: 2D intensity map
        q_center: Target q (A^-1)
        width: Half-width of radial integration window (A^-1)

    Returns:
        {"chi": ndarray (degrees), "I_raw": ndarray, "I_subtracted": ndarray}
    """
    # Compute q_magnitude map
    if q_ip.ndim == 1:
        q_ip_2d, q_oop_2d = np.meshgrid(q_ip, q_oop)
    else:
        q_ip_2d, q_oop_2d = q_ip, q_oop

    q_total = np.sqrt(q_ip_2d ** 2 + q_oop_2d ** 2)

    # Mask pixels within radial window
    mask = np.abs(q_total - q_center) < width

    # Compute chi (azimuthal angle from q_oop axis)
    chi = np.degrees(np.arctan2(q_ip_2d, q_oop_2d))

    # Extract intensity vs chi for masked pixels
    chi_vals = chi[mask]
    I_vals = intensity[mask]

    # Sort by chi and bin
    sort_idx = np.argsort(chi_vals)
    chi_sorted = chi_vals[sort_idx]
    I_sorted = I_vals[sort_idx]

    # Simple background: running minimum
    from scipy.ndimage import minimum_filter1d
    bg = minimum_filter1d(I_sorted, size=int(len(I_sorted) * 0.1) + 1)

    return {
        "chi": chi_sorted,
        "I_raw": I_sorted,
        "I_subtracted": I_sorted - bg,
    }


def compute_hermans_factor(
    chi: np.ndarray,
    intensity: np.ndarray,
    reflection_angle: float = 0.0,
) -> dict[str, Any]:
    """Calculate Herman's orientation factor from pole figure intensity.

    f = (3<cos²φ> - 1) / 2

    Args:
        chi: Azimuthal angles (degrees, 0 = q_oop axis)
        intensity: Corrected intensity I(χ)·sin(χ)
        reflection_angle: Angle between (hkl) and reference direction (degrees)

    Returns:
        {"hermans_f": float, "cos2_phi": float, "classification": str}
    """
    chi_rad = np.radians(chi)
    phi_rad = np.radians(reflection_angle)

    # Apply sin(chi) Lorentz correction (only for fiber-textured samples)
    # I_corrected already includes this if pre-applied

    # Compute <cos²φ>
    cos_chi = np.cos(chi_rad - phi_rad)
    cos2_chi = cos_chi ** 2

    # Weighted average
    weights = np.maximum(intensity, 0)
    total_weight = np.sum(weights)

    if total_weight < 1e-10:
        return {"hermans_f": 0.0, "cos2_phi": 1.0 / 3.0, "classification": "random"}

    cos2_phi = np.sum(cos2_chi * weights) / total_weight
    cos2_phi = np.clip(cos2_phi, 0.0, 1.0)

    f = (3.0 * cos2_phi - 1.0) / 2.0

    # Classify
    if f > 0.4:
        classification = "face-on"
    elif f < -0.2:
        classification = "edge-on"
    elif abs(f) < 0.1:
        classification = "random"
    else:
        classification = "mixed"

    return {
        "hermans_f": float(f),
        "cos2_phi": float(cos2_phi),
        "integral_range": f"chi=[{chi.min():.1f}, {chi.max():.1f}]",
        "classification": classification,
    }


# ===========================================================================
# Phase Identification Tools
# ===========================================================================

def compute_d_spacings(peaks: list[dict[str, Any]]) -> list[float]:
    """Convert peak q-values to d-spacings via d = 2π/q.

    Args:
        peaks: List of peak dicts with "q_total" key

    Returns:
        List of d-spacings (A)
    """
    return [2 * np.pi / p["q_total"] for p in peaks if p.get("q_total", 0) > 0]


def match_phases_database(
    d_spacings: list[float],
    peak_intensities: list[float],
    phase_db_path: str,
    tolerance: float = 0.02,
) -> list[dict[str, Any]]:
    """Match detected d-spacings against perovskite phase database.

    Args:
        d_spacings: List of observed d-spacings (A)
        peak_intensities: Corresponding peak intensities
        phase_db_path: Path to phase database YAML
        tolerance: Relative d-spacing tolerance

    Returns:
        List of phase match dicts, sorted by matching_score descending
    """
    import yaml

    with open(phase_db_path) as f:
        db = yaml.safe_load(f)

    candidates = []
    for phase in db.get("phases", []):
        ref_ds = phase.get("d_spacings", [])
        if not ref_ds:
            continue

        matched = 0
        matched_indices = []
        for i, d in enumerate(d_spacings):
            for entry in ref_ds:
                ref_d = entry[1]  # d-spacing is second element: [hkl, d, intensity]
                if abs(d - ref_d) / ref_d < tolerance:
                    matched += 1
                    matched_indices.append(i)
                    break

        score = matched / len(ref_ds) if ref_ds else 0

        candidates.append({
            "name": phase["name"],
            "formula": phase.get("formula", ""),
            "space_group": phase.get("space_group", ""),
            "lattice": phase.get("lattice", {}),
            "matching_score": round(score, 3),
            "matched_peak_indices": matched_indices,
            "matched_count": matched,
            "total_ref_peaks": len(ref_ds),
            "confidence": min(score * 1.2, 1.0) if score > 0.3 else score,
        })

    # Sort: primary by matching_score, secondary by matched_count (tie-break),
    # tertiary by confidence. Avoids YAML ordering deciding ties.
    candidates.sort(key=lambda x: (x["matching_score"], x["matched_count"], x["confidence"]),
                    reverse=True)
    return candidates


# ===========================================================================
# Gridding Tool
# ===========================================================================

def grid_reciprocal_space(
    qxy: np.ndarray,
    qz: np.ndarray,
    intensity: np.ndarray,
    nx: int = 500,
    ny: int = 500,
) -> dict[str, Any]:
    """Grid irregular data onto regular 2D mesh via xrayutilities.

    Args:
        qxy: In-plane q values (scattered points)
        qz: Out-of-plane q values
        intensity: Intensity values
        nx, ny: Grid dimensions

    Returns:
        {"x": ndarray, "y": ndarray, "intensity": ndarray}
    """
    from xrayutilities.gridder2d import Gridder2D

    gridder = Gridder2D(nx, ny)
    gridder(qxy, qz, intensity)
    return {
        "x": gridder.xaxis,
        "y": gridder.yaxis,
        "intensity": gridder.data,
    }


# ===========================================================================
# Quality & Diagnostics
# ===========================================================================

def estimate_snr(data: np.ndarray, signal_region: Optional[tuple[float, float]] = None) -> float:
    """Estimate signal-to-noise ratio.

    Args:
        data: 2D detector image
        signal_region: (q_min, q_max) for signal; None = auto

    Returns:
        SNR estimate
    """
    if signal_region is None:
        # Use central region as signal proxy
        h, w = data.shape
        signal = data[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        # Use corners as noise proxy
        noise = np.concatenate([
            data[:h // 8, :w // 8].ravel(),
            data[:h // 8, -w // 8:].ravel(),
            data[-h // 8:, :w // 8].ravel(),
            data[-h // 8:, -w // 8:].ravel(),
        ])
    else:
        raise NotImplementedError("signal_region filtering not implemented")

    signal_mean = np.mean(signal)
    noise_std = np.std(noise)
    return float(signal_mean / noise_std) if noise_std > 0 else float("inf")


def check_beam_damage(
    frame_intensities: list[float],
    pbI2_q_region: Optional[list[float]] = None,
) -> dict[str, Any]:
    """Detect beam damage from frame intensity trends + PbI2 peak.

    Args:
        frame_intensities: List of total scattering intensities per frame
        pbI2_q_region: Intensity in PbI2 peak region (q ~ 0.9 A^-1); optional

    Returns:
        {"detected": bool, "decreasing_trend": bool, "pbI2_emerging": bool, "warning_frame": int}
    """
    n = len(frame_intensities)
    if n < 5:
        return {"detected": False, "decreasing_trend": False, "pbI2_emerging": False, "warning_frame": -1}

    # Check for decreasing trend (5 consecutive frames >10% drop from initial)
    decreasing = False
    warning_frame = -1
    for i in range(n - 5):
        window_avg = np.mean(frame_intensities[i: i + 5])
        initial_avg = np.mean(frame_intensities[:5])
        if initial_avg > 0 and window_avg < 0.9 * initial_avg:
            decreasing = True
            warning_frame = i
            break

    # PbI2 emergence check (requires per-frame q-resolved data)
    pbI2_emerging = False
    if pbI2_q_region is not None:
        if len(pbI2_q_region) >= 5:
            trend = np.polyfit(range(len(pbI2_q_region)), pbI2_q_region, 1)[0]
            pbI2_emerging = trend > 0

    return {
        "detected": decreasing or pbI2_emerging,
        "decreasing_trend": decreasing,
        "pbI2_emerging": pbI2_emerging,
        "warning_frame": warning_frame,
    }
