"""
.chi File Parser — Read Dioptas/Fit2D integration files as ground truth.

Supported Fit2D/Dioptas-style .chi files contain:
  Line 1: Source file path + scan type (e.g. "2-theta Scan")
  Line 2: Column headers ("2-Theta Angle (Degrees)")
  Line 3: Blank line
  Line 4: Number of data points (e.g. "       3072")
  Line 5+: Two columns: 2θ (degrees), Intensity (counts)

Encoding: Latin-1 (Windows simplified Chinese paths in header).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import numpy as np


def parse_chi_file(path: str | Path) -> dict:
    """Parse a .chi integration file.

    Args:
        path: Path to .chi file

    Returns:
        dict with:
          - source_file: original data file path from header
          - scan_type: e.g. "2-theta Scan"
          - two_theta: np.ndarray of 2θ values (degrees)
          - intensity: np.ndarray of intensity values
          - n_points: number of data points
          - two_theta_range: (min, max) in degrees
          - q_range: None (call convert_2theta_to_q to compute)
    """
    with open(path, "rb") as f:
        raw = f.read()

    # Decode as Latin-1 (handles Windows Chinese paths)
    text = raw.decode("latin-1")
    lines = text.strip().split("\n")

    if len(lines) < 5:
        raise ValueError(f"Invalid .chi file ({len(lines)} lines): {path}")

    # Line 1: source path + scan type
    header = lines[0].strip()
    scan_type = "2-theta Scan"
    if ":" in header:
        source_file = header.split(":")[0].strip()
        scan_type = header.split(":")[1].strip() if ":" in header else scan_type
    else:
        source_file = header

    # Line 2: column description (skip)
    # Line 3: blank (skip)
    # Line 4: n_points
    n_points = int(lines[3].strip())

    # Remaining lines: data
    two_theta = []
    intensity = []
    for line in lines[4:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                two_theta.append(float(parts[0]))
                intensity.append(float(parts[1]))
            except ValueError:
                continue

    two_theta = np.array(two_theta, dtype=np.float64)
    intensity = np.array(intensity, dtype=np.float64)

    return {
        "source_file": source_file,
        "scan_type": scan_type,
        "two_theta": two_theta,
        "intensity": intensity,
        "n_points": len(two_theta),
        "two_theta_range": (float(two_theta.min()), float(two_theta.max())),
        "q_range": None,  # needs wavelength
    }


def convert_2theta_to_q(two_theta: np.ndarray, wavelength: float) -> np.ndarray:
    """Convert 2θ (degrees) to q (Å⁻¹).

    q = 4π · sin(θ) / λ

    Args:
        two_theta: 2θ array in degrees
        wavelength: X-ray wavelength in Ångstrom

    Returns:
        q array in Å⁻¹
    """
    theta_rad = np.radians(two_theta / 2.0)
    return (4.0 * np.pi * np.sin(theta_rad)) / wavelength


def detect_peaks_in_chi(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    wavelength: float,
    prominence: float = 3.0,
    width: float = 3.0,
    min_snr: float = 2.0,
) -> list[dict]:
    """Detect peaks in .chi data using scipy (mirrors io_tools.detect_peaks_1d).

    Args:
        two_theta: 2θ array in degrees
        intensity: intensity array
        wavelength: X-ray wavelength in Å
        prominence: sigma threshold for scipy.signal.find_peaks
        width: minimum peak width in points
        min_snr: minimum signal-to-noise ratio

    Returns:
        List of peak dicts with q, two_theta, d, intensity, fwhm_2theta, confidence
    """
    from scipy.signal import find_peaks

    # Convert to q for consistency with pipeline peaks
    q = convert_2theta_to_q(two_theta, wavelength)

    # Noise estimation from high-2θ region
    high_idx = len(intensity) // 5
    noise_region = intensity[-high_idx:] if high_idx > 0 else intensity
    noise_std = float(np.std(noise_region))

    if noise_std == 0:
        noise_std = 1.0

    threshold = prominence * noise_std
    peaks_idx, props = find_peaks(intensity, prominence=threshold, width=width)

    results = []
    for i, idx in enumerate(peaks_idx):
        peak_height = float(intensity[idx])
        snr = peak_height / noise_std

        if snr < min_snr:
            continue

        # FWHM in 2θ
        fwhm_2theta = 0.0
        if "widths" in props and i < len(props["widths"]):
            d2theta = two_theta[1] - two_theta[0] if len(two_theta) > 1 else 0.01
            fwhm_2theta = float(props["widths"][i] * d2theta)

        q_val = float(q[idx])
        d_val = 2.0 * np.pi / q_val if q_val > 0 else 0.0

        results.append({
            "q_total": q_val,
            "two_theta": float(two_theta[idx]),
            "d_spacing": d_val,
            "intensity": peak_height,
            "fwhm_2theta": fwhm_2theta,
            "fwhm_q": fwhm_2theta * (2.0 * np.pi / wavelength) * 0.5 if fwhm_2theta > 0 else 0.0,
            "snr": snr,
            "confidence": min(snr / 10.0, 1.0),
        })

    return results


def match_peaks(
    pipeline_peaks: list[dict],
    chi_peaks: list[dict],
    tolerance_q: float = 0.03,
) -> dict:
    """Match pipeline-detected peaks against .chi ground truth peaks.

    Uses greedy nearest-neighbor matching within tolerance.

    Args:
        pipeline_peaks: from detect_peaks_1d + fit_peak_profile
        chi_peaks: from detect_peaks_in_chi
        tolerance_q: maximum |Δq| for a match (Å⁻¹)

    Returns:
        dict with:
          - n_pipeline: number of pipeline peaks
          - n_chi: number of .chi ground truth peaks
          - n_matched: number of matched pairs
          - matched_pairs: [(pipeline_peak_idx, chi_peak_idx, Δq)]
          - unmatched_pipeline: indices of unmatched pipeline peaks
          - unmatched_chi: indices of unmatched .chi peaks
          - precision: n_matched / n_pipeline
          - recall: n_matched / n_chi
          - f1: 2 * P * R / (P + R)
          - mean_delta_q: mean |Δq| across matched pairs
          - max_delta_q: max |Δq| across matched pairs
    """
    n_pipeline = len(pipeline_peaks)
    n_chi = len(chi_peaks)

    if n_pipeline == 0 or n_chi == 0:
        return {
            "n_pipeline": n_pipeline,
            "n_chi": n_chi,
            "n_matched": 0,
            "matched_pairs": [],
            "unmatched_pipeline": list(range(n_pipeline)),
            "unmatched_chi": list(range(n_chi)),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_delta_q": float("inf"),
            "max_delta_q": float("inf"),
        }

    # Build distance matrix
    q_pipe = np.array([p.get("q_total", p.get("q", 0)) for p in pipeline_peaks])
    q_chi = np.array([c["q_total"] for c in chi_peaks])

    # Greedy matching: for each pipeline peak, find closest .chi peak
    matched_pipe = set()
    matched_chi = set()
    matched_pairs = []

    # Sort pipeline peaks by intensity (match strongest first)
    pipe_order = sorted(
        range(n_pipeline),
        key=lambda i: pipeline_peaks[i].get("intensity", 0),
        reverse=True,
    )

    for pi in pipe_order:
        best_j = -1
        best_dist = float("inf")
        for cj in range(n_chi):
            if cj in matched_chi:
                continue
            dist = abs(q_pipe[pi] - q_chi[cj])
            if dist < best_dist and dist < tolerance_q:
                best_dist = dist
                best_j = cj

        if best_j >= 0:
            matched_pipe.add(pi)
            matched_chi.add(best_j)
            matched_pairs.append((pi, best_j, float(best_dist)))

    unmatched_pipeline = [i for i in range(n_pipeline) if i not in matched_pipe]
    unmatched_chi = [j for j in range(n_chi) if j not in matched_chi]

    n_matched = len(matched_pairs)
    precision = n_matched / n_pipeline if n_pipeline > 0 else 0.0
    recall = n_matched / n_chi if n_chi > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    delta_qs = [d for _, _, d in matched_pairs]
    mean_dq = float(np.mean(delta_qs)) if delta_qs else float("inf")
    max_dq = float(np.max(delta_qs)) if delta_qs else float("inf")

    return {
        "n_pipeline": n_pipeline,
        "n_chi": n_chi,
        "n_matched": n_matched,
        "matched_pairs": matched_pairs,
        "unmatched_pipeline": unmatched_pipeline,
        "unmatched_chi": unmatched_chi,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_delta_q": mean_dq,
        "max_delta_q": max_dq,
    }


def compute_curve_correlation(
    pipeline_q: np.ndarray,
    pipeline_I: np.ndarray,
    chi_q: np.ndarray,
    chi_I: np.ndarray,
) -> float:
    """Compute Pearson correlation between pipeline and .chi 1D curves.

    Interpolates to common q-grid for comparison.

    Args:
        pipeline_q: q values from pipeline integration
        pipeline_I: intensity from pipeline
        chi_q: q values from .chi (after 2θ→q conversion)
        chi_I: intensity from .chi

    Returns:
        Pearson r correlation coefficient
    """
    # Find overlapping q-range
    q_min = max(pipeline_q.min(), chi_q.min())
    q_max = min(pipeline_q.max(), chi_q.max())

    if q_min >= q_max:
        return 0.0

    # Common grid
    q_common = np.linspace(q_min, q_max, 500)

    pipe_interp = np.interp(q_common, pipeline_q, pipeline_I)
    chi_interp = np.interp(q_common, chi_q, chi_I)

    # Pearson r
    pipe_mean = pipe_interp.mean()
    chi_mean = chi_interp.mean()
    pipe_std = pipe_interp.std()
    chi_std = chi_interp.std()

    if pipe_std == 0 or chi_std == 0:
        return 0.0

    r = np.mean((pipe_interp - pipe_mean) * (chi_interp - chi_mean)) / (pipe_std * chi_std)
    return float(max(-1.0, min(1.0, r)))


def estimate_wavelength_from_perovskite(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    expected_q: float = 1.00,  # Perovskite (100) at q≈1.0 Å⁻¹
    search_2theta_range: tuple[float, float] = (3.0, 8.0),
) -> Optional[float]:
    """Estimate X-ray wavelength by locating the perovskite (100) peak.

    Finds the strongest peak in the expected 2θ range and assumes it's
    the perovskite (100) reflection at q=1.00 Å⁻¹.

    Args:
        two_theta: 2θ array
        intensity: intensity array
        expected_q: expected q for the dominant peak (Å⁻¹)
        search_2theta_range: 2θ range to search for the peak

    Returns:
        Estimated wavelength in Å, or None if no clear peak found
    """
    from scipy.signal import find_peaks

    mask = (two_theta >= search_2theta_range[0]) & (two_theta <= search_2theta_range[1])
    if mask.sum() < 5:
        return None

    tth_region = two_theta[mask]
    I_region = intensity[mask]
    noise_std = float(np.std(I_region[-len(I_region)//4:]))

    peaks, props = find_peaks(I_region, prominence=3.0 * noise_std)
    if len(peaks) == 0:
        return None

    best_idx = peaks[np.argmax(I_region[peaks])]
    tth_peak = float(tth_region[best_idx])

    # q = 4π·sin(θ)/λ → λ = 4π·sin(θ)/q
    theta = np.radians(tth_peak / 2.0)
    wavelength = 4.0 * np.pi * np.sin(theta) / expected_q

    # Sanity check: synchrotron wavelengths are typically 0.5-2.0 Å
    if 0.3 < wavelength < 3.0:
        return wavelength
    return None
