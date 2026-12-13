#!/usr/bin/env python3
"""Analyze a calibrated detector frame or an explicitly labelled 1D .chi profile."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from giwaxs_agent.tools.chi_parser import convert_2theta_to_q, parse_chi_file
from giwaxs_agent.tools.io_tools import (
    detect_peaks_1d,
    fit_peak_profile,
    integrate_1d_profile,
    load_calibration,
    match_phases_database,
    phase_review_required,
    read_detector_image,
)

# ═══════════════════════════════════════════════════════
# Peak detection parameters by data source
# ═══════════════════════════════════════════════════════
PROJECT = Path(__file__).resolve().parents[1]
PEAK_PARAMS = {
    "chi": {
        # .chi files: smooth 1D curves, clean signal
        "prominence": 3.0,
        "min_snr": 2.0,
        "min_width": 3,
    },
    "tiff": {
        # TIFF integration: noisier, needs higher threshold
        # TPE-optimized values
        "prominence": 6.2,
        "min_snr": 2.3,
        "min_width": 2,
    },
}

# Known perovskite q positions (Å⁻¹) — used to filter non-perovskite peaks
PEROVSKITE_Q = {
    "MAPbI3 (110)/(002)": 1.00, "α-FAPbI3 (100)": 0.99,
    "α-FAPbI3 (110)": 1.40, "MAPbI3 (200)": 1.50,
    "α-FAPbI3 (111)": 1.71, "α-FAPbI3 (200)": 1.98,
    "MAPbI3 (210)": 2.00, "α-FAPbI3 (210)": 2.21,
    "MAPbI3 (211)": 2.22, "MAPbI3 (220)": 2.80,
    "α-FAPbI3 (220)": 2.80, "PbI2 (001)": 0.90,
    "PbI2 (100)": 1.59, "PbI2 (110)": 2.76,
    "δ-FAPbI3 (100)": 0.84, "MAPbI3 (310)": 3.10,
}
PEROVSKITE_Q_TOLERANCE = 0.08  # Å⁻¹ — wider at high q where peaks shift more


def detect_profile_peaks(q: np.ndarray, intensity: np.ndarray, source: str) -> list[dict]:
    """Fit isolated peak windows in inverse angstroms for either input path."""
    q = np.asarray(q, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if (q.ndim != 1 or len(q) < 3 or q.shape != intensity.shape
            or not np.isfinite(q).all() or not np.isfinite(intensity).all()):
        raise ValueError("Expected finite q and intensity arrays with at least three paired points")
    if np.all(np.diff(q) < 0):
        q, intensity = q[::-1], intensity[::-1]
    if np.any(np.diff(q) <= 0):
        raise ValueError("Profile coordinates must be strictly monotonic")

    params = PEAK_PARAMS[source]
    raw = detect_peaks_1d(
        q, intensity, prominence=params["prominence"],
        width=params["min_width"], min_snr=params["min_snr"],
    )
    peaks = []
    for index, detection in enumerate(raw):
        center = detection["q_total"]
        if center < 0.5:
            continue

        # Stop at the midpoint to each neighbouring detection. Closely spaced
        # peaks may have too few samples to support a single-peak fit.
        window = 0.05
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(raw):
                window = min(window, abs(center - raw[neighbour]["q_total"]) / 2)
        fit = fit_peak_profile(q, intensity, center, window, fit_background=True)
        position = float(fit["q"])
        name = min(PEROVSKITE_Q, key=lambda label: abs(PEROVSKITE_Q[label] - position))
        distance = abs(position - PEROVSKITE_Q[name])
        matched = distance < PEROVSKITE_Q_TOLERANCE
        if source == "tiff" and not matched:
            continue
        peaks.append({
            "q_total": position, "d_spacing": 2 * np.pi / position,
            "intensity": detection["intensity"], "confidence": float(detection["confidence"]),
            "width_half_prominence_q": detection["fwhm_q"],
            "fwhm_q": fit["fwhm"] if fit["success"] else None,
            "method": "lmfit" if fit["success"] else "scipy",
            "fit_status": "ok" if fit["success"] else fit["reason"],
            "hkl": name if matched else "unknown", "matched": matched,
            "delta_q": round(distance, 4) if matched else None,
        })
    return peaks


def detect_peaks_chi(chi_path: str, wavelength: float,
                     space_type: str | None = None) -> list[dict]:
    """Convert the declared axis before detecting or fitting peaks."""
    if space_type not in ("2theta", "q_nm", "q_A"):
        raise ValueError("Set --chi-space to 2theta, q_nm or q_A for the supplied profile")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Wavelength must be finite and positive in angstroms")
    chi = parse_chi_file(chi_path)
    axis = chi["two_theta"]
    if space_type == "q_nm":
        q = axis / 10.0
    elif space_type == "2theta":
        q = convert_2theta_to_q(axis, wavelength)
    else:
        q = axis
    return detect_profile_peaks(q, chi["intensity"], "chi")


def compute_scherrer_size(fwhm_q: float | None, q_val: float = 1.0) -> float | None:
    """Approximate size in nm from a fitted FWHM in inverse angstroms.

    The legacy screening limits are retained. There is no instrument or strain
    correction. The q_val argument is kept for callers of earlier releases.
    """
    if fwhm_q is None or not np.isfinite(fwhm_q) or fwhm_q < 0.005:
        return None
    size_nm = 2 * np.pi * 0.9 / (fwhm_q * 10)
    return round(float(size_nm), 1) if 2 <= size_nm <= 500 else None


def match_perovskite_phase(peaks: list[dict], db_path: str) -> list[dict]:
    """Match original peak indices against distinct reference spacings for each phase."""
    if not peaks:
        return []

    d_list = [2 * np.pi / q if q is not None and np.isfinite(q) and q > 0 else 0.0
              for q in (peak.get("q_total") for peak in peaks)]
    intensities = [peak.get("intensity", 1.0) for peak in peaks]
    return match_phases_database(d_list, intensities, db_path)


def analyze(
    tiff_path: str,
    chi_path: str | None = None,
    poni_path: str | None = None,
    wavelength: float | None = None,
    chi_space: str | None = None,
    phase_db_path: str | None = None,
) -> dict:
    """Run complete single-image analysis."""

    if wavelength is None or not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Wavelength must be finite and positive in angstroms")
    phase_db_path = phase_db_path or str(PROJECT / "configs" / "perovskite_phases.yaml")

    if chi_path is not None:
        peaks = detect_peaks_chi(chi_path, wavelength, space_type=chi_space)
        peak_source = f".chi ({Path(chi_path).name})"
        calibration = {"source": "not used for .chi-only analysis", "file": None}
    else:
        if not poni_path:
            raise ValueError("TIFF integration requires a user-provided --poni calibration")
        calibration_data = load_calibration(poni_path)
        ai = calibration_data["ai"]
        calibrated = calibration_data["wavelength"]
        if calibrated is None:
            ai.wavelength = wavelength * 1e-10
        elif not np.isclose(calibrated, wavelength, rtol=1e-5, atol=0):
            raise ValueError("Supplied wavelength disagrees with the .poni calibration")
        frame = read_detector_image(tiff_path)
        profile = integrate_1d_profile(frame["data"], ai)
        peaks = detect_profile_peaks(profile["q"], profile["I"], "tiff")
        peak_source = f"Detector integration ({Path(tiff_path).name})"
        calibration = {"source": "user-provided", "file": Path(poni_path).name}

    # ═══ Phase ID ═══
    candidates = match_perovskite_phase(peaks, phase_db_path)

    # ═══ Beam damage ═══
    pbi2 = any(abs(p['q_total'] - 0.90) < 0.03 for p in peaks)
    delta_fapi = any(abs(p['q_total'] - 0.84) < 0.03 for p in peaks)

    # ═══ Scherrer sizes ═══
    sizes = {}
    labels = Counter(p["hkl"] for p in peaks)
    for index, peak in enumerate(peaks):
        size = compute_scherrer_size(peak["fwhm_q"]) if peak["method"] == "lmfit" else None
        peak["size_nm"] = size
        if size is not None:
            label = peak["hkl"]
            key = label if labels[label] == 1 else f"{label} [peak {index + 1}]"
            sizes[key] = size

    # ═══ Quality ═══
    # Composite confidence score:
    #   0.30 × peak_detection_quality (avg peak confidence)
    #   0.30 × phase_id_quality (top phase matching score)
    #   0.20 × crystallite_size_quality (Scherrer reasonableness)
    #   0.20 × peak_count_quality (are there enough peaks?)
    top = candidates[0] if candidates else {'name': 'none', 'matching_score': 0}
    avg_conf = np.mean([p.get('confidence', 0.5) for p in peaks]) if peaks else 0

    # Crystallite size quality: penalize if most sizes are None/unphysical
    n_sizes = len([s for s in sizes.values() if s is not None])
    size_quality = min(n_sizes / max(len(peaks), 1), 1.0) if peaks else 0.0

    # Peak count quality: 5+ peaks = 1.0, 3-4 = 0.7, 1-2 = 0.4, 0 = 0
    n_peaks = len(peaks)
    if n_peaks >= 5:
        count_quality = 1.0
    elif n_peaks >= 3:
        count_quality = 0.7
    elif n_peaks >= 1:
        count_quality = 0.4
    else:
        count_quality = 0.0

    composite = (0.30 * avg_conf
                 + 0.30 * top['matching_score']
                 + 0.20 * size_quality
                 + 0.20 * count_quality)

    # ═══ Phase ambiguity ═══
    ambiguous = phase_review_required(candidates)
    missing_widths = sum(p["fwhm_q"] is None for p in peaks)

    return {
        "sample": Path(tiff_path).name,
        "peak_source": peak_source,
        "wavelength_A": wavelength,
        "n_peaks": len(peaks),
        "peaks": [{"q": float(p['q_total']), "d_A": round(float(2*np.pi/p['q_total']), 2),
                    "intensity": float(p.get('intensity', 0)),
                    "fwhm_q": p["fwhm_q"], "width_half_prominence_q": p["width_half_prominence_q"],
                    "method": p["method"], "fit_status": p["fit_status"], "size_nm": p["size_nm"],
                    "confidence": float(p.get('confidence', 0)),
                    "hkl": p.get('hkl', ''),
                    "matched": p.get('matched', True)} for p in peaks],
        "primary_phase": top['name'],
        "phase_score": top['matching_score'],
        "phase_candidates": [{"name": c['name'], "score": c['matching_score'],
                               "matched_peak_indices": c["matched_peak_indices"],
                               "matched_reference_indices": c["matched_reference_indices"],
                               "matched_count": c["matched_count"],
                               "total_ref_peaks": c["total_ref_peaks"],
                               "mean_relative_error": c["mean_relative_error"],
                               "space_group": c.get('space_group', '?')}
                             for c in candidates[:5]],
        "phase_ambiguous": ambiguous,
        "beam_damage_pbI2": pbi2,
        "delta_fapi_detected": delta_fapi,
        "crystallite_sizes_nm": sizes,
        "composite_confidence": round(float(composite), 3),
        "missing_fitted_widths": missing_widths,
        "verdict": (
            "auto_accept" if composite >= 0.70 and not ambiguous and not missing_widths
            else "needs_review"
        ),
        "calibration": calibration,
        "chi_space": chi_space if chi_path is not None else None,
        "size_estimate": "Scherrer K=0.9, fitted FWHM, no instrument or strain correction",
    }


def report(result: dict):
    """Print analysis report."""
    print(f"\n{'='*65}")
    print("  GIWAXS 分析报告")
    print(f"{'='*65}")
    print(f"""
  样品:        {result['sample']}
  峰来源:      {result['peak_source']}
  波长:        {result['wavelength_A']} Å

  检测峰:      {result['n_peaks']} 个 Bragg 峰
""")
    for p in result['peaks']:
        width = f"{p['fwhm_q']:.5g} Å⁻¹" if p["fwhm_q"] is not None else "未取得"
        size = f"{p['size_nm']} nm" if p["size_nm"] is not None else "不估算"
        print(f"    q={p['q']:.4f} Å⁻¹  d={p['d_A']:.2f} Å  {p['hkl']}  "
              f"拟合半高宽 {width}  尺寸 {size}  [{p['fit_status']}]")
    print("  尺寸按 Scherrer 公式估算，K=0.9，未经仪器和应变展宽校正。")

    print(f"""
  排名第一的候选相:  {result['primary_phase']} (参考峰覆盖率 {result['phase_score']:.1%})
""")
    for i, c in enumerate(result['phase_candidates'][1:4]):
        print(f"  候选 [{i+2}]:   {c['name']} ({c['score']:.1%})")

    print(f"""
  物相需复核:  {'是' if result['phase_ambiguous'] else '否'}
  PbI₂ 附近信号: {'需复核' if result['beam_damage_pbI2'] else '未检出'}
  δ-FAPbI₃ 附近信号: {'需复核' if result['delta_fapi_detected'] else '未检出'}
  综合评分:    {result['composite_confidence']:.1%}
  判定:        {'✅ 自动通过' if result['verdict'] == 'auto_accept' else '👤 需人工审核'}
""")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GIWAXS Single-Image Analysis")
    parser.add_argument("tiff", help="TIFF image path")
    parser.add_argument("--chi", help="Optional integrated .chi file path")
    parser.add_argument("--poni", help=".poni file path")
    parser.add_argument("--wavelength", type=float, required=True, help="X-ray wavelength in Å")
    parser.add_argument("--chi-space", choices=["2theta", "q_nm", "q_A"],
                        help="Coordinate type of the .chi x-axis")
    parser.add_argument("--phase-db", default=str(PROJECT / "configs" / "perovskite_phases.yaml"),
                        help="Phase database YAML")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data" / "outputs")
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()

    try:
        result = analyze(
            args.tiff,
            args.chi,
            args.poni,
            args.wavelength,
            args.chi_space,
            args.phase_db,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        report(result)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / f"analysis_{Path(args.tiff).stem}.json"
        with out.open('w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n💾 {out}")
