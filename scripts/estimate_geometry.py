#!/usr/bin/env python3
"""
Estimate detector geometry by matching TIFF integration against .chi ground truth.

Grid-searches over distance and pixel size to maximize curve correlation
between pyFAI-integrated I(q) and .chi ground truth I(q).
"""

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.tools.io_tools import read_detector_image
from giwaxs_agent.tools.chi_parser import (
    parse_chi_file,
    convert_2theta_to_q,
    compute_curve_correlation,
    estimate_wavelength_from_perovskite,
)


def estimate_geometry(tiff_path: str, chi_path: str, wavelength: float):
    """Estimate detector geometry by matching TIFF integration to .chi."""
    print(f"TIFF: {Path(tiff_path).name}")
    print(f".chi: {Path(chi_path).name}")

    # Read TIFF
    img = read_detector_image(tiff_path)
    data = img["data"]
    h, w = data.shape
    print(f"Image shape: {h}x{w}")

    # Read .chi ground truth
    chi = parse_chi_file(chi_path)
    tth_chi = chi["two_theta"]
    I_chi = chi["intensity"]

    wl = wavelength
    print(f"Using user-provided λ: {wl:.4f} Å ({12.398/wl:.1f} keV)")

    # Convert .chi to q-space
    q_chi = convert_2theta_to_q(tth_chi, wl)
    print(f"q_chi range: [{q_chi.min():.4f}, {q_chi.max():.4f}] Å⁻¹")

    # Grid search over geometry
    best_score = -1
    best_params = None
    results = []

    # Search ranges — wider grid for better chance of matching
    # Detector size = 3072 * pixel. Typical pixel: 59µm (EIGER-like) to 172µm (Pilatus)
    # At dist=200mm, perovskite (100) ring (2θ≈11.3°) is at r=200*tan(11.3°)=40mm from center
    distances_mm = [150, 180, 200, 220, 250, 280, 300, 350]
    pixel_sizes_um = [55, 59, 75, 100, 130, 172]
    # Beam center: near image center, scan a few positions
    centers = [(w//2, h//2), (int(w*0.48), int(h*0.48)), (int(w*0.52), int(h*0.52))]
    # Also try slight rotations (typical GIWAXS has small rot1 for incident angle)
    rotations = [(0, 0, 0), (0.003, 0, 0)]  # rot1 ~ incident_angle in rad

    import pyFAI
    ai_class = None
    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
        ai_class = AzimuthalIntegrator
    except ImportError:
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
        ai_class = AzimuthalIntegrator

    for dist_mm in distances_mm:
        for px_um in pixel_sizes_um:
            for cx, cy in centers:
                for r1, r2, r3 in rotations:
                        try:
                            ai = ai_class(
                                dist=dist_mm * 1e-3,
                                poni1=cx * px_um * 1e-6,
                                poni2=cy * px_um * 1e-6,
                                rot1=r1, rot2=r2, rot3=r3,
                                pixel1=px_um * 1e-6,
                                pixel2=px_um * 1e-6,
                                wavelength=wl * 1e-10,
                            )
                            q_tiff, I_tiff = ai.integrate1d(data, 500, unit="q_A^-1")

                            score = compute_curve_correlation(q_tiff, I_tiff, q_chi, I_chi)

                            results.append({
                                "dist_mm": dist_mm, "px_um": px_um,
                                "cx": cx, "cy": cy,
                                "r1": r1, "score": score,
                                "q_range": (float(q_tiff.min()), float(q_tiff.max())),
                            })

                            if score > best_score:
                                best_score = score
                                best_params = {
                                    "dist_mm": dist_mm, "px_um": px_um,
                                    "cx": cx, "cy": cy,
                                    "rot1": r1, "rot2": r2, "rot3": r3,
                                    "wavelength_A": wl,
                                    "shape": (h, w),
                                }
                        except Exception:
                            continue

    # Sort and show top results
    results.sort(key=lambda r: -r["score"])

    print(f"\n{'='*60}")
    print(f"Top 10 geometry estimates (by curve correlation):")
    print(f"{'Rank':<5} {'Dist':<8} {'Pixel':<8} {'Center':<15} {'Score':<8} {'q_range'}")
    for i, r in enumerate(results[:10]):
        center_str = f"({r['cx']:.0f},{r['cy']:.0f})"
        print(f"{i+1:<5} {r['dist_mm']:<6.0f}mm {r['px_um']:<6.0f}µm {center_str:<15} {r['score']:.4f}   [{r['q_range'][0]:.2f}, {r['q_range'][1]:.2f}]")

    print(f"\n{'='*60}")
    print(f"BEST GEOMETRY (score={best_score:.4f}):")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # Verify: the perovskite (100) peak at q≈1.0 should be prominent
    ai = ai_class(
        dist=best_params["dist_mm"] * 1e-3,
        poni1=best_params["cx"] * best_params["px_um"] * 1e-6,
        poni2=best_params["cy"] * best_params["px_um"] * 1e-6,
        rot1=best_params.get("rot1", 0), rot2=best_params.get("rot2", 0), rot3=best_params.get("rot3", 0),
        pixel1=best_params["px_um"] * 1e-6,
        pixel2=best_params["px_um"] * 1e-6,
        wavelength=best_params["wavelength_A"] * 1e-10,
    )
    q, I = ai.integrate1d(data, 1000, unit="q_A^-1")

    from scipy.signal import find_peaks
    noise_std = float(np.std(I[-len(I)//5:])) or 1.0
    peaks, props = find_peaks(I, prominence=3*noise_std, width=3)
    print(f"\nDetected peaks in TIFF integration:")
    for i in sorted(peaks, key=lambda i: -I[i])[:8]:
        print(f"  q={q[i]:.4f} Å⁻¹  d={2*np.pi/q[i]:.2f} Å  I={I[i]:.0f}")

    return best_params, ai


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Estimate candidate detector geometry from an image and trusted .chi curve."
    )
    parser.add_argument("tiff", help="Detector image path")
    parser.add_argument("chi", help="Trusted integrated .chi path")
    parser.add_argument("--wavelength", type=float, required=True, help="X-ray wavelength in Å")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "data" / "calibration" / "estimated.poni",
        help="Output .poni path",
    )
    args = parser.parse_args()

    best, ai = estimate_geometry(args.tiff, args.chi, args.wavelength)

    # Save .poni
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ai.save(str(args.output))
    print(f"\nSaved: {args.output}")
