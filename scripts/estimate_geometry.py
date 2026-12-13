#!/usr/bin/env python3
"""Compare diagnostic detector geometries with a trusted radial .chi profile."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.tools.chi_parser import chi_profile, compute_curve_correlation, parse_chi_file
from giwaxs_agent.tools.io_tools import check_header_wavelength, read_detector_image, save_calibration


def _candidate_grid(shape, pixel_size_um=None):
    """Explore square pixels, PONI positions in pixels and a small axis-1 rotation."""
    height, width = shape
    distances_mm = (150, 180, 200, 220, 250, 280, 300, 350)
    pixels_um = (55, 59, 75, 100, 130, 172) if pixel_size_um is None else (pixel_size_um,)
    for distance, pixel, fraction, rotation in product(distances_mm, pixels_um, (0.5, 0.48, 0.52), (0, 0.003)):
        yield distance, pixel, width * fraction, height * fraction, rotation


def estimate_geometry(tiff_path, chi_path, wavelength, *, chi_space=None, pixel_size_um=None):
    """Rank trial geometries. A high correlation does not verify the detector calibration."""
    if chi_space not in ("2theta", "q_nm", "q_A"):
        raise ValueError("Declare --chi-space as 2theta, q_nm or q_A")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Expected a finite positive wavelength in angstroms")
    if pixel_size_um is not None and (not np.isfinite(pixel_size_um) or pixel_size_um <= 0):
        raise ValueError("Expected a finite positive square pixel size in micrometres")
    _, reference_q, reference_I = chi_profile(parse_chi_file(chi_path), chi_space, wavelength)
    if np.ptp(reference_I) == 0:
        raise ValueError("Constant intensity has no Pearson correlation")

    frame = read_detector_image(str(tiff_path))
    data = frame["data"]
    if data.ndim != 2 or data.size == 0:
        raise ValueError("Expected one nonempty 2D detector frame")
    check_header_wavelength(frame.get("header"), wavelength)
    results = []
    skipped = 0
    best_ai = None
    best = None
    for distance, pixel, cx, cy, rot1 in _candidate_grid(data.shape, pixel_size_um):
        pitch = pixel * 1e-6
        ai = AzimuthalIntegrator(
            dist=distance * 1e-3, poni1=cy * pitch, poni2=cx * pitch, rot1=rot1,
            pixel1=pitch, pixel2=pitch, wavelength=wavelength * 1e-10,
        )
        q, intensity = ai.integrate1d(data, 500, unit="q_A^-1")
        try:
            score = compute_curve_correlation(q, intensity, reference_q, reference_I)
        except ValueError:
            skipped += 1
            continue
        item = {
            "dist_mm": distance, "px_um": pixel, "cx": cx, "cy": cy,
            "rot1": rot1, "rot2": 0, "rot3": 0, "wavelength_A": wavelength,
            "shape": data.shape, "score": score,
            "overlap": (max(float(q.min()), reference_q[0]), min(float(q.max()), reference_q[-1])),
        }
        results.append(item)
        if best is None or score > best["score"]:
            best, best_ai = item, ai

    if best is None or best["score"] <= 0:
        raise ValueError(f"No usable positive correlation ({len(results)} scored, {skipped} unscorable)")
    print(f"Diagnostic candidates only. Scored {len(results)}, unscorable {skipped}.")
    if pixel_size_um is None:
        print("Pixel pitch and distance can have the same ratio. Verify the absolute scale independently.")
    print("Distance (mm)  Pixel (um)  PONI x,y (px)  rot1 (rad)  Pearson r  q overlap (A^-1)")
    for row in sorted(results, key=lambda r: -r["score"])[:10]:
        lo, hi = row["overlap"]
        print(f"{row['dist_mm']:>13g}  {row['px_um']:>10g}  {row['cx']:6.1f},{row['cy']:6.1f}  "
              f"{row['rot1']:10.3f}  {row['score']:9.5f}  {lo:.4f}–{hi:.4f}")
    return best, best_ai


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiff", help="Detector image")
    parser.add_argument("chi", help="Trusted radial profile from the same experiment")
    parser.add_argument("--chi-space", choices=["2theta", "q_nm", "q_A"], required=True)
    parser.add_argument("--wavelength", type=float, required=True, help="Measured wavelength in angstroms")
    parser.add_argument("--pixel-size-um", type=float, help="Known square pixel pitch in micrometres")
    parser.add_argument("--output", type=Path, help="Optionally save a diagnostic candidate to a new .poni path")
    args = parser.parse_args(argv)
    try:
        _, ai = estimate_geometry(args.tiff, args.chi, args.wavelength, chi_space=args.chi_space,
                                  pixel_size_um=args.pixel_size_um)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            save_calibration(ai, str(args.output), diagnostic=True)
            print("Saved a diagnostic candidate. Verify with the matching standard before analysis.")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
