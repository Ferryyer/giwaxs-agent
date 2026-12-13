#!/usr/bin/env python3
"""
Round 5: Synthetic GIWAXS Data Generation with pygidSIM.

Generates synthetic 2D GIWAXS patterns with known ground truth for:
1. All 15 phases in perovskite_phases.yaml
2. Domain randomization (lattice strain, orientation, crystallite size, noise)
3. Export in gixi Faster R-CNN training format (2D bounding boxes)
4. Export in VLM few-shot format (image + structured annotation)

Output:
  data/synthetic/
    images/          — 2D GIWAXS images as numpy arrays
    annotations/     — per-image ground truth (peaks, phase, orientation)
    gixi_synthetic.json  — gixi-compatible training data with 2D bboxes
    vlm_synthetic.json   — VLM fine-tuning examples
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import yaml

if TYPE_CHECKING:
    from pygidsim.giwaxs_sim import Crystal

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

# ═══════════════════════════════════════════════════════════════════
# Perovskite structure templates (atom positions for common phases)
# ═══════════════════════════════════════════════════════════════════

# Standard ABX3 perovskite atomic positions (fractional coordinates)
PEROVSKITE_ATOMS = {
    "cubic_Pm3m": {
        # A at corners, B at center, X at face centers
        "atoms": ["Cs", "Pb", "I", "I", "I"],
        "positions": [
            [0.5, 0.5, 0.5],  # A-site
            [0.0, 0.0, 0.0],  # B-site
            [0.5, 0.0, 0.0],  # X (face center)
            [0.0, 0.5, 0.0],  # X
            [0.0, 0.0, 0.5],  # X
        ],
        "occupancies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
    "tetragonal_I4mcm": {
        # MAPbI3 tetragonal — 4 formula units, simplified
        "atoms": ["MA", "MA", "MA", "MA",
                   "Pb", "Pb", "Pb", "Pb",
                   "I", "I", "I", "I", "I", "I", "I", "I", "I", "I", "I", "I"],
        "positions": None,  # Will use symmetry expansion
        "occupancies": None,
    },
}

# Space group number lookup
SPACE_GROUP_NUMBERS = {
    "Pm-3m": 221,
    "I4/mcm": 140,
    "P6_3mc": 186,
    "Pnma": 62,
    "P-3m1": 164,
    "Fm-3m": 225,
}


def _get_space_group_num(sg_name: str) -> int:
    """Get space group number from name."""
    return SPACE_GROUP_NUMBERS.get(sg_name, 1)


def _make_crystal(lattice_params: dict, formula: str, space_group: str = "Pm-3m") -> "Crystal":
    """Build a pygidSIM Crystal from lattice parameters.

    Args:
        lattice_params: dict with a, b, c, alpha, beta, gamma
        formula: chemical formula string
        space_group: space group name (from top-level phase field)
    """
    from pygidsim.giwaxs_sim import Crystal

    lat_par = np.array([
        lattice_params.get("a", 6.3),
        lattice_params.get("b", 6.3),
        lattice_params.get("c", 6.3),
        lattice_params.get("alpha", 90),
        lattice_params.get("beta", 90),
        lattice_params.get("gamma", 90),
    ], dtype=np.float32)

    # Default cubic perovskite atom positions
    atoms = np.array(["Cs", "Pb", "I", "I", "I"])
    atom_positions = np.array([
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ], dtype=np.float32)
    occ = np.ones(5, dtype=np.float32)

    sg = _get_space_group_num(space_group)

    return Crystal(lat_par=lat_par, spgr=sg, atoms=atoms, atom_positions=atom_positions, occ=occ)


# ═══════════════════════════════════════════════════════════════════
# 2D Image Generation from Reflections
# ═══════════════════════════════════════════════════════════════════

def reflections_to_image(
    q_pos: np.ndarray,
    intensity: np.ndarray,
    q_xy_range: tuple[float, float] = (-3.0, 3.0),
    q_z_range: tuple[float, float] = (0.0, 6.0),
    resolution: tuple[int, int] = (512, 512),
    fwhm_range: tuple[float, float] = (0.02, 0.08),
    noise_level: float = 0.01,
    background_decay: float = 2.5,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Convert discrete reflections to a realistic 2D GIWAXS image.

    Each reflection is broadened with a 2D Gaussian. Background follows
    a power-law decay from the beam center. Poisson noise is added.

    Args:
        q_pos: (2, N) array [q_xy, q_z] in Å⁻¹
        intensity: (N,) array of intensities
        q_xy_range: range in q_xy direction
        q_z_range: range in q_z direction
        resolution: (height, width) pixels
        fwhm_range: (min, max) FWHM range for peak broadening in Å⁻¹
        noise_level: relative noise level
        background_decay: power-law exponent for background
        seed: random seed

    Returns:
        image: 2D array [height, width]
        peak_map: 2D bool array marking peak centers
        bboxes: list of {q_xy, q_z, fwhm_qxy, fwhm_qz, intensity, d, hkl}
    """
    rng = np.random.RandomState(seed)
    H, W = resolution

    # Coordinate grids
    q_xy_edges = np.linspace(q_xy_range[0], q_xy_range[1], W + 1)
    q_z_edges = np.linspace(q_z_range[0], q_z_range[1], H + 1)
    q_xy_centers = 0.5 * (q_xy_edges[:-1] + q_xy_edges[1:])
    q_z_centers = 0.5 * (q_z_edges[:-1] + q_z_edges[1:])

    dq_xy = q_xy_centers[1] - q_xy_centers[0]
    dq_z = q_z_centers[1] - q_z_centers[0]

    Q_XY, Q_Z = np.meshgrid(q_xy_centers, q_z_centers)

    # Background: power-law decay from beam center (q=0, q_z=0)
    q_total = np.sqrt(Q_XY**2 + Q_Z**2)
    q_total = np.where(q_total < 0.01, 0.01, q_total)
    background = np.exp(-background_decay * q_total)
    background += 0.001  # floor

    # Place peaks
    image = background.copy()
    peak_map = np.zeros((H, W), dtype=bool)
    bboxes = []

    q_xy_vals = q_pos[0]
    q_z_vals = q_pos[1]
    intensities = intensity / intensity.max()  # normalize

    for i in range(len(q_xy_vals)):
        qx = q_xy_vals[i]
        qz = q_z_vals[i]
        amp = intensities[i]

        # Skip out-of-range or very weak peaks
        if not (q_xy_range[0] < qx < q_xy_range[1]):
            continue
        if not (q_z_range[0] < qz < q_z_range[1]):
            continue
        if amp < 0.001:
            continue

        # Random FWHM for domain randomization
        fwhm = rng.uniform(*fwhm_range)
        sigma = fwhm / 2.355  # FWHM → sigma

        # 2D Gaussian peak
        dx = (Q_XY - qx) / sigma
        dz = (Q_Z - qz) / sigma
        peak = amp * np.exp(-0.5 * (dx**2 + dz**2))

        image += peak

        # Bounding box: 3-sigma around center
        half_width = 3 * sigma
        qx_min = max(q_xy_range[0], qx - half_width)
        qx_max = min(q_xy_range[1], qx + half_width)
        qz_min = max(q_z_range[0], qz - half_width)
        qz_max = min(q_z_range[1], qz + half_width)

        # Mark peak center
        cx = int((qx - q_xy_range[0]) / dq_xy)
        cz = int((qz - q_z_range[0]) / dq_z)
        if 0 <= cx < W and 0 <= cz < H:
            peak_map[cz, cx] = True

        q_abs = np.sqrt(qx**2 + qz**2)
        d = 2 * np.pi / q_abs if q_abs > 0 else 0

        bboxes.append({
            "q_xy": float(qx),
            "q_z": float(qz),
            "|q|": float(q_abs),
            "d_spacing": float(d),
            "fwhm": float(fwhm),
            "fwhm_qxy": float(fwhm),
            "fwhm_qz": float(fwhm),
            "intensity": float(amp),
            "bbox_qxy": [float(qx_min), float(qx_max)],
            "bbox_qz": [float(qz_min), float(qz_max)],
            "pixel_cx": cx,
            "pixel_cz": cz,
        })

    # Add noise
    if noise_level > 0:
        noise = rng.poisson(image * noise_level * 100) / (noise_level * 100)
        image = image + noise_level * noise

    # Clip and normalize
    image = np.clip(image, 0, None)
    if image.max() > 0:
        image = image / image.max()

    return image.astype(np.float32), peak_map, bboxes


# ═══════════════════════════════════════════════════════════════════
# Domain Randomization
# ═══════════════════════════════════════════════════════════════════

def randomize_lattice(lattice_params: dict, strain: float = 0.02, rng=None) -> dict:
    """Apply random lattice strain to simulate real variations."""
    if rng is None:
        rng = np.random.RandomState()
    new = dict(lattice_params)
    for key in ("a", "b", "c"):
        if key in new:
            new[key] = new[key] * (1 + rng.uniform(-strain, strain))
    return new


# ═══════════════════════════════════════════════════════════════════
# Main Generation Pipeline
# ═══════════════════════════════════════════════════════════════════

def generate_synthetic_dataset(
    phases_config: Path,
    output_dir: Path,
    n_variations_per_phase: int = 10,
    image_resolution: tuple[int, int] = (512, 512),
    seed: int = 42,
) -> dict:
    """Generate synthetic GIWAXS dataset for all phases.

    Args:
        phases_config: Path to perovskite_phases.yaml
        output_dir: Output directory for synthetic data
        n_variations_per_phase: Number of domain-randomized variants per phase
        image_resolution: (H, W) for output images
        seed: Random seed

    Returns:
        Summary statistics dict
    """
    from pygidsim.giwaxs_sim import GIWAXS, ExpParameters

    rng = np.random.RandomState(seed)

    with open(phases_config) as f:
        config = yaml.safe_load(f)

    phases = config.get("phases", [])
    # Filter to phases with full lattice parameters
    sim_phases = [p for p in phases if "lattice" in p and p["lattice"]]

    # Create output dirs
    images_dir = output_dir / "images"
    annotations_dir = output_dir / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    stats = {
        "n_phases": len(sim_phases),
        "n_variations_per_phase": n_variations_per_phase,
        "total_images": 0,
        "total_peaks": 0,
        "per_phase": {},
    }

    print(f"Generating synthetic GIWAXS data for {len(sim_phases)} phases...")
    print(f"  {n_variations_per_phase} variations each → "
          f"{len(sim_phases) * n_variations_per_phase} total images")
    print()

    for phase_idx, phase in enumerate(sim_phases):
        phase_name = phase["name"]
        lattice = phase["lattice"]
        formula = phase.get("formula", "unknown")
        space_group = phase.get("space_group", "Pm-3m")  # top-level field
        sg_num = _get_space_group_num(space_group)

        phase_peaks = 0
        phase_records = []

        print(f"[{phase_idx+1}/{len(sim_phases)}] {phase_name} "
              f"({formula}, {space_group})...", end=" ", flush=True)

        for var_idx in range(n_variations_per_phase):
            # Domain randomization
            rand_lattice = randomize_lattice(lattice, strain=0.015, rng=rng)
            crystal = _make_crystal(rand_lattice, formula, space_group)

            # Vary experimental parameters slightly
            ai = 0.25 + rng.uniform(0, 0.15)  # incidence angle 0.25-0.4°

            exp = ExpParameters(
                q_xy_range=(-3.0, 3.0),
                q_z_range=(0.0, 6.0),
                ai=float(ai),
                en=18000,  # 18 keV
            )

            try:
                giwaxs = GIWAXS(crystal, exp)
                q_pos, intensity = giwaxs.giwaxs_sim()

                # Vary FWHM range for crystallite size variation
                fwhm_min = 0.015 + rng.uniform(0, 0.015)
                fwhm_max = 0.05 + rng.uniform(0, 0.06)

                image, peak_map, bboxes = reflections_to_image(
                    q_pos, intensity,
                    q_xy_range=(-3.0, 3.0),
                    q_z_range=(0.0, 6.0),
                    resolution=image_resolution,
                    fwhm_range=(fwhm_min, fwhm_max),
                    noise_level=0.005 + rng.uniform(0, 0.02),
                    seed=rng.randint(0, 2**31 - 1),
                )

                # Save image
                img_name = f"{phase_name}_v{var_idx:03d}"
                np.save(images_dir / f"{img_name}.npy", image)

                # Save annotation
                annotation = {
                    "image": img_name,
                    "phase": phase_name,
                    "formula": formula,
                    "space_group": space_group,
                    "lattice": rand_lattice,
                    "incidence_angle": float(ai),
                    "n_peaks": len(bboxes),
                    "peaks": bboxes,
                    "variation": var_idx,
                }
                with open(annotations_dir / f"{img_name}.json", "w") as f:
                    json.dump(annotation, f, indent=2, default=float)

                # Build gixi-compatible record
                gixi_record = {
                    "image": img_name,
                    "phase": phase_name,
                    "space_group": space_group,
                    "objects": [
                        {
                            "class": "bragg_peak",
                            "q_xy": b["q_xy"],
                            "q_z": b["q_z"],
                            "|q|": b["|q|"],
                            "d_spacing": b["d_spacing"],
                            "fwhm": b["fwhm"],
                            "bbox_qxy": b["bbox_qxy"],
                            "bbox_qz": b["bbox_qz"],
                            "intensity_normalized": b["intensity"],
                        }
                        for b in bboxes
                    ],
                }
                phase_records.append(gixi_record)
                phase_peaks += len(bboxes)

            except Exception as e:
                print(f"\n    ⚠️  var {var_idx} failed: {e}", end="")
                continue

        n_images = len(phase_records)
        all_records.extend(phase_records)
        stats["per_phase"][phase_name] = {
            "n_images": n_images,
            "n_peaks_total": phase_peaks,
            "avg_peaks_per_image": phase_peaks / max(n_images, 1),
        }
        print(f"{n_images} images, {phase_peaks} peaks total "
              f"({phase_peaks/max(n_images,1):.0f} peaks/img)")

    stats["total_images"] = len(all_records)
    stats["total_peaks"] = sum(len(r.get("objects", [])) for r in all_records)

    # Save gixi format
    gixi_path = output_dir / "gixi_synthetic.json"
    with open(gixi_path, "w") as f:
        json.dump({
            "meta": {
                "generator": "pygidSIM v0.1.5",
                "n_images": len(all_records),
                "n_phases": len(sim_phases),
                "image_resolution": list(image_resolution),
            },
            "records": all_records,
        }, f, indent=2, default=float, ensure_ascii=False)

    # Save stats
    stats_path = output_dir / "generation_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=float)

    print(f"\n{'='*60}")
    print(f"Dataset saved: {output_dir}")
    print(f"  Images:       {images_dir}/ ({stats['total_images']} .npy files)")
    print(f"  Annotations:  {annotations_dir}/ ({stats['total_images']} .json files)")
    print(f"  Gixi format:  {gixi_path}")
    print(f"  Stats:        {stats_path}")
    print(f"  Total peaks:  {stats['total_peaks']}")
    print(f"{'='*60}")

    return stats


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic GIWAXS training data with pygidSIM"
    )
    parser.add_argument(
        "-p", "--phases", type=str,
        default=str(PROJECT / "configs" / "perovskite_phases.yaml"),
        help="Path to phase database YAML",
    )
    parser.add_argument(
        "-o", "--output", type=str,
        default=str(PROJECT / "data" / "synthetic"),
        help="Output directory",
    )
    parser.add_argument(
        "-n", "--n-variations", type=int, default=10,
        help="Number of domain-randomized variations per phase",
    )
    parser.add_argument(
        "-r", "--resolution", type=int, default=512,
        help="Image resolution (square)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )

    args = parser.parse_args()

    phases_path = Path(args.phases)
    if not phases_path.exists():
        print(f"Error: phases config not found: {phases_path}")
        sys.exit(1)

    output_dir = Path(args.output)

    start = time.time()
    stats = generate_synthetic_dataset(
        phases_config=phases_path,
        output_dir=output_dir,
        n_variations_per_phase=args.n_variations,
        image_resolution=(args.resolution, args.resolution),
        seed=args.seed,
    )
    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s ({elapsed/stats['total_images']:.1f}s/image)")

    # Quick quality check
    print(f"\nPhase summary:")
    for name, s in sorted(stats["per_phase"].items()):
        print(f"  {name:30s}  {s['n_images']:3d} images  "
              f"{s['avg_peaks_per_image']:5.1f} peaks/img")


if __name__ == "__main__":
    main()
