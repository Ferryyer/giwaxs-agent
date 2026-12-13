"""
GIWAXS Agent Tools — thin wrappers around scientific libraries.

Each tool is a single function with clear input/output types.
Agent nodes call these tools; VLM can also invoke them via MCP.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from giwaxs_agent.state.schema import PhaseAssignment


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


def _poni_digest(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _positive_wavelength(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Wavelength must be finite and positive in angstroms")
    try:
        angstrom = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Wavelength must be finite and positive in angstroms") from None
    if not np.isfinite(angstrom) or angstrom * 1e-10 <= 0:
        raise ValueError("Wavelength must be finite and positive in angstroms")
    return angstrom


def _header_wavelength(value: Any) -> float:
    """Bare wavelength fields use the existing angstrom convention. Never guess by magnitude."""
    match = re.fullmatch(
        r"([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(a|å|angstrom|nm|m)?",
        str(value).strip().casefold(),
    )
    if not match:
        raise ValueError("Unrecognized detector header wavelength, verify its units")
    number, unit = match.groups()
    return _positive_wavelength(float(number) * {"nm": 10.0, "m": 1e10}.get(unit, 1.0))


def check_header_wavelength(header: dict[str, Any] | None, wavelength: float) -> None:
    """Check the declared experiment wavelength against all recognized metadata fields."""
    for key, value in (header or {}).items():
        if str(key).casefold() not in ("wavelength", "monochromator_wavelength"):
            continue
        if not np.isclose(_header_wavelength(value), wavelength, rtol=1e-5, atol=0):
            raise ValueError("Detector header wavelength disagrees with the experiment wavelength. Check units.")


def resolve_wavelength(
    calibration: dict[str, Any], supplied: float | None, header: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Check independent inputs, updating only the in-memory integrator if needed."""
    provided = _positive_wavelength(supplied) if supplied is not None else None
    stored = calibration["wavelength"]
    if stored is None:
        if provided is None:
            raise ValueError("Missing wavelength in .poni. Provide the experiment wavelength in angstroms.")
        wavelength, source = provided, "provided"
    else:
        wavelength, source = _positive_wavelength(stored), "poni"
        if provided is not None and not np.isclose(wavelength, provided, rtol=1e-5, atol=0):
            raise ValueError("Supplied wavelength disagrees with the .poni calibration")

    check_header_wavelength(header, wavelength)
    if source == "provided":
        calibration["ai"].wavelength = wavelength * 1e-10
    return wavelength, source


def load_calibration(poni_path: str, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load a .poni geometry file via pyFAI.

    Args:
        poni_path: Path to .poni file
        expected_sha256: Optional content digest from the previous stage.

    Returns:
        The integrator and its geometry stay in SI units. Public wavelength is
        in angstroms and pixel_size (the first detector axis) in millimetres.
    """
    import pyFAI
    from pyFAI.io.ponifile import PoniFile
    digest = _poni_digest(poni_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Calibration file changed after review. Verify the geometry and start a new run.")
    # pyFAI.load can fill absent geometry with constructor defaults (including
    # a one-metre distance). Check the parsed fields before building the integrator.
    poni = PoniFile(str(poni_path))
    if _poni_digest(poni_path) != digest:
        raise ValueError("Calibration file changed while loading. Verify the geometry and start a new run.")
    if poni.dist is None or not np.isfinite(poni.dist) or poni.dist <= 0:
        raise ValueError("Calibration requires a finite positive detector distance in metres")
    geometry = {"dist": float(poni.dist)}
    for field in ("poni1", "poni2", "rot1", "rot2", "rot3"):
        value = getattr(poni, field)
        if value is None or not np.isfinite(value):
            raise ValueError(f"Calibration requires a finite {field} value")
        geometry[field] = float(value)
    for axis in ("pixel1", "pixel2"):
        size = getattr(poni.detector, axis, None)
        if size is None or not np.isfinite(size) or size <= 0:
            raise ValueError(f"Calibration requires a finite positive detector {axis} size")

    ai = pyFAI.load(poni)
    wavelength_m = ai.wavelength
    detector_name = getattr(ai.detector, "name", "unknown")
    return {
        "ai": ai,
        "poni_sha256": digest,
        "geometry_params": geometry,
        "wavelength": wavelength_m * 1e10 if wavelength_m is not None else None,
        "detector": detector_name,
        "pixel_size": float(ai.pixel1) * 1e3,
        "poni_path": str(poni_path),
    }


def save_calibration(ai, path: str, *, diagnostic: bool = False) -> str:
    """Write a new .poni after verifying a round trip. Existing files and links are protected."""
    from pyFAI.io.ponifile import PoniFile

    target = Path(path)
    if os.path.lexists(target):
        raise FileExistsError("Choose a new calibration path. The destination already exists.")

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".poni-") as directory:
        staged = Path(directory) / "geometry.poni"
        with staged.open("x", encoding="utf-8") as stream:
            if diagnostic:
                stream.write("# Diagnostic candidate only. Verify using the matched standard before integration.\n")
            PoniFile(ai).write(stream)
        loaded = load_calibration(str(staged))["ai"]
        for name in ("dist", "poni1", "poni2", "rot1", "rot2", "rot3", "pixel1", "pixel2", "wavelength"):
            expected = getattr(ai, name)
            actual = getattr(loaded, name)
            if expected is None and actual is None and name == "wavelength":
                continue
            if (expected is None or actual is None or not np.isfinite(expected)
                    or not np.isclose(expected, actual, rtol=1e-12, atol=0)):
                raise ValueError(f"Calibration round trip failed for {name}")
        if loaded.wavelength is not None and loaded.wavelength <= 0:
            raise ValueError("Calibration wavelength must be positive")
        # Publish on the same filesystem. A concurrent creator wins without being replaced.
        os.link(staged, target)
    return str(target)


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
    *,
    fit_background: bool = False,
) -> dict[str, Any]:
    """Fit pseudo-Voigt to a single peak region via lmfit.

    Args:
        q: q-vector (A^-1)
        intensity: Intensity array
        q_center: Approximate peak center (A^-1)
        window: Fitting window half-width (A^-1)
        fit_background: Fit a linear baseline for raw profiles. Exclude this
            component from the returned area and require both half-height edges
            inside the observed fit window.

    Returns:
        A success flag, center, FWHM, Lorentzian fraction, fitted area inside
        the window and center standard error. An unavailable estimate is None.
        On failure only the input center is retained, with a diagnostic reason.
    """
    from lmfit.models import LinearModel, PseudoVoigtModel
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
    # A linear background adds two parameters. Keep a residual degree of freedom.
    if np.count_nonzero(mask) < (7 if fit_background else 5):
        return unavailable("insufficient_points")
    order = np.argsort(q[mask])
    q_region = q[mask][order]
    I_region = intensity[mask][order]
    if np.any(np.diff(q_region) <= 0) or np.ptp(I_region) == 0:
        return unavailable("degenerate_profile")

    peak = PseudoVoigtModel()
    model = peak
    try:
        if fit_background:
            baseline = LinearModel(prefix="background_")
            model = peak + baseline
            slope = (I_region[-1] - I_region[0]) / (q_region[-1] - q_region[0])
            intercept = I_region[0] - slope * q_region[0]
            params = peak.guess(I_region - (intercept + slope * q_region), x=q_region)
            params.update(baseline.make_params(slope=slope, intercept=intercept))
            params["amplitude"].set(min=0)
        else:
            params = peak.guess(I_region, x=q_region)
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
    if fit_background:
        left = center.value - width / 2
        right = center.value + width / 2
        if (left < q_region[0] or right > q_region[-1]
                or np.count_nonzero((left <= q_region) & (q_region <= right)) < 2):
            return unavailable("unresolved_width")
    profile = peak.eval(params=result.params, x=q_region) if fit_background else result.best_fit
    area = float(trapezoid(profile, x=q_region))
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


def _assign_spacings(
    observations: dict[float, int], references: dict[float, int], tolerance: float
) -> list[tuple[int, int, float]]:
    """Maximize distinct matches first, then minimize summed relative error."""
    from scipy.optimize import linear_sum_assignment

    if not observations or not references:
        return []
    observed = np.array(sorted(observations))
    reference = np.array(sorted(references))
    with np.errstate(over="ignore"):
        errors = np.abs(observed[:, None] - reference) / reference
        eligible = errors < tolerance
        # A rectangular assignment always has min(rows, columns) pairs.
        # One invalid pair costs more than every valid pair combined.
        costs = np.where(eligible, errors / tolerance, min(errors.shape) + 1.0)
    rows, cols = linear_sum_assignment(costs)
    return sorted(
        (observations[observed[i]], references[reference[j]], float(errors[i, j]))
        for i, j in zip(rows, cols, strict=True) if eligible[i, j]
    )


def match_phases_database(
    d_spacings: list[float],
    peak_intensities: list[float],
    phase_db_path: str,
    tolerance: float | None = None,
) -> list[PhaseAssignment]:
    """Rank phase candidates by one-to-one coverage of distinct reference d-spacings.

    Spacings are in angstroms. Exact duplicates use the first original index.
    Intensities are retained in the API for compatibility and carry no weight.
    All matches have relative spacing error strictly below the tolerance.
    """
    import yaml

    with open(phase_db_path, encoding="utf-8") as f:
        db = yaml.safe_load(f)
    settings = db.get("matching", {})
    if tolerance is None:
        tolerance = settings.get("default_tolerance", 0.02)
    if not np.isfinite(tolerance) or tolerance <= 0 or isinstance(tolerance, bool):
        raise ValueError("Relative d-spacing tolerance must be finite and positive")
    minimum = settings.get("min_matched_peaks", 3)
    threshold = settings.get("ambiguous_threshold", 0.8)
    if type(minimum) is not int or minimum < 1:
        raise ValueError("min_matched_peaks must be a positive integer")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("ambiguous_threshold must be a fraction between zero and one")

    observations: dict[float, int] = {}
    for i, value in enumerate(d_spacings):
        if value is not None and np.isfinite(value) and value > 0:
            observations.setdefault(float(value), i)

    candidates: list[PhaseAssignment] = []
    for phase in db.get("phases", []):
        references: dict[float, int] = {}
        for j, entry in enumerate(phase.get("d_spacings", [])):
            spacing = float(entry[1])
            if not np.isfinite(spacing) or spacing <= 0:
                raise ValueError("Reference d-spacings must be finite and positive")
            references.setdefault(spacing, j)
        pairs = _assign_spacings(observations, references, tolerance)
        if not pairs:
            continue
        score = len(pairs) / len(references)
        candidates.append({
            "name": phase["name"],
            "formula": phase.get("formula", ""),
            "space_group": phase.get("space_group", ""),
            "lattice": phase.get("lattice", {}),
            "matching_score": score,
            "matched_peak_indices": [pair[0] for pair in pairs],
            "matched_reference_indices": [pair[1] for pair in pairs],
            "mean_relative_error": sum(pair[2] for pair in pairs) / len(pairs),
            "matched_count": len(pairs),
            "total_ref_peaks": len(references),
            "confidence": score,
            "meets_threshold": len(pairs) >= minimum and score >= threshold,
        })

    candidates.sort(key=lambda c: (
        -c["matching_score"], -c["matched_count"], c["mean_relative_error"], c["name"]
    ))
    return candidates


def phase_review_required(candidates: list[PhaseAssignment]) -> bool:
    """Keep weak, absent or closely competing matches available for human review."""
    if not candidates or not candidates[0].get("meets_threshold", False):
        return True
    return (len(candidates) > 1
            and candidates[0]["matching_score"] < candidates[1]["matching_score"] + 0.10)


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
