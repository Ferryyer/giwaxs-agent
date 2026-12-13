"""
End-to-end integration test: synthetic GIWAXS data → full pipeline.

Creates a realistic synthetic detector image with Debye-Scherrer rings
matching alpha-FAPbI3 perovskite, then runs the full agent pipeline.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Add project src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_synthetic_giwaxs_image(
    shape: tuple[int, int] = (500, 500),
    wavelength: float = 1.0,                # A
    distance: float = 0.20,                 # m
    pixel_size: float = 172e-6,             # m
    incident_angle: float = 0.15,           # deg
    add_noise: bool = True,
) -> tuple[np.ndarray, dict]:
    """Create a synthetic GIWAXS detector image with perovskite Bragg rings."""
    H, W = shape

    # Beam center at center of detector (transmission geometry approximation)
    beam_y = H // 2
    beam_x = W // 2

    # Pixel grid in meters from beam center
    y_idx, x_idx = np.mgrid[0:H, 0:W]
    dy = (y_idx - beam_y) * pixel_size
    dx = (x_idx - beam_x) * pixel_size

    # Radial distance from beam center
    r = np.sqrt(dx**2 + dy**2)

    # Scattering angle 2θ
    two_theta = np.arctan2(r, distance)

    # q = 4π sin(θ) / λ
    q_map = 4 * np.pi * np.sin(two_theta / 2) / wavelength

    # --- Simulate alpha-FAPbI3 Bragg rings ---
    peaks_fapbi3 = [
        (100, 1.01, 1.0, 0.03),
        (110, 1.43, 0.7, 0.03),
        (111, 1.75, 0.4, 0.035),
        (200, 2.02, 0.5, 0.035),
        (220, 2.86, 0.4, 0.04),
    ]

    # Smooth background
    background = 100 * np.exp(-q_map / 0.5) + 20 + 10 * np.exp(-q_map / 2.0)

    # Add Bragg rings as Gaussian rings in q-space
    image = background.copy()
    for hkl, q0, intensity, sigma in peaks_fapbi3:
        ring = intensity * 300 * np.exp(-0.5 * ((q_map - q0) / sigma) ** 2)
        image += ring

    # Add Poisson noise
    if add_noise:
        image = np.random.default_rng(42).poisson(np.maximum(image, 1)).astype(np.float64)

    metadata = {
        "wavelength": wavelength,
        "distance": distance,
        "pixel_size": pixel_size,
        "beam_center": (beam_y, beam_x),
        "incident_angle": incident_angle,
        "detector": "Pilatus1M",
        "shape": shape,
        "peaks": peaks_fapbi3,
    }

    return image, metadata


def create_poni_file(
    path: str,
    wavelength: float = 1.0,
    distance: float = 0.20,
    pixel1: float = 172e-6,
    pixel2: float = 172e-6,
    poni1: float = 0.043,
    poni2: float = 0.043,
    rot1: float = 0.0,
    rot2: float = 0.0,
    rot3: float = 0.0,
):
    """Create a minimal .poni file that pyFAI.load() can parse."""
    import json
    content = f"""# PyFAI .poni file — synthetic test
distance: {distance}
poni1: {poni1}
poni2: {poni2}
rot1: {rot1}
rot2: {rot2}
rot3: {rot3}
wavelength: {wavelength}e-10
detector: Detector
detector_config: {{"pixel1": {pixel1}, "pixel2": {pixel2}, "max_shape": [500, 500]}}
"""
    with open(path, "w") as f:
        f.write(content)
    return path


# ===========================================================================
# Test: Full Pipeline with Synthetic Data
# ===========================================================================

def test_full_pipeline_with_synthetic_data():
    """Run the full pipeline with synthetic GIWAXS data."""
    print("=" * 60)
    print("GIWAXS AGENT — Full Pipeline Integration Test")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- Step 1: Generate synthetic data ---
        print("\n[1/6] Generating synthetic GIWAXS image (alpha-FAPbI3)...")
        image, meta = create_synthetic_giwaxs_image()
        print(f"  Image shape: {image.shape}")
        print(f"  Wavelength: {meta['wavelength']} A")
        print(f"  Distance: {meta['distance']} m")
        print(f"  Incident angle: {meta['incident_angle']} deg")
        print(f"  Peak range: {image.min():.0f} – {image.max():.0f}")

        # Save as EDF
        import fabio
        edf_path = os.path.join(tmpdir, "test_giwaxs.edf")
        fabio.edfimage.EdfImage(data=image.astype(np.int32)).write(edf_path)
        print(f"  Saved: {edf_path}")

        # --- Step 2: Create .poni file ---
        print("\n[2/6] Creating calibration (.poni) file...")
        poni_path = os.path.join(tmpdir, "test_calib.poni")
        create_poni_file(poni_path,
                         wavelength=meta["wavelength"],
                         distance=meta["distance"],
                         pixel1=meta["pixel_size"],
                         pixel2=meta["pixel_size"])
        print(f"  Saved: {poni_path}")

        # --- Step 3: Run agent_ingestion ---
        print("\n[3/6] AGENT 1: Ingestion...")
        from giwaxs_agent.agents.nodes import agent_ingestion
        result = agent_ingestion({
            "raw_image_path": edf_path,
            "incident_angle": meta["incident_angle"],
            "retry_count": 0,
            "error": None,
            "human_pending": False,
            "pipeline_status": "running",
            "detected_peaks": [],
            "phases": [],
            "orientations": [],
        })
        assert result.get("image_data") is not None, f"Ingestion failed: {result.get('error')}"
        img_data = result["image_data"]
        print(f"  Image loaded: shape={img_data.shape}, dtype={img_data.dtype}")
        print(f"  Header keys: {list(result.get('image_header', {}).keys())[:5]}")

        # --- Step 4: Run agent_calibration ---
        print("\n[4/6] AGENT 2: Calibration...")
        from giwaxs_agent.agents.nodes import agent_calibration
        cal_state = {
            "raw_image_path": edf_path,
            "image_data": img_data,
            "incident_angle": meta["incident_angle"],
            "wavelength": meta["wavelength"],
            "calibration": {"poni_path": poni_path},
            "calibrant": "LaB6",
            "retry_count": 0,
            "error": None,
            "human_pending": False,
            "pipeline_status": "running",
            "detected_peaks": [],
            "phases": [],
            "orientations": [],
        }
        cal_result = agent_calibration(cal_state)
        assert cal_result.get("calibration"), cal_result.get("error")
        cal = cal_result["calibration"]
        assert np.isclose(cal["geometry_params"]["dist"], meta["distance"])
        print(f"  Calibration loaded: detector={cal.get('detector_name', 'unknown')}")
        print(f"  Geometry: dist={cal.get('geometry_params', {}).get('dist', 'N/A')}")
        print(f"  Wavelength: {cal_result.get('wavelength', 'N/A')} A")

        # --- Step 5: Run agent_integration ---
        print("\n[5/6] AGENT 3: Integration...")
        from giwaxs_agent.agents.nodes import agent_integration
        int_state = {
            "raw_image_path": edf_path,
            "image_data": img_data,
            "incident_angle": meta["incident_angle"],
            "wavelength": meta["wavelength"],
            "calibration": cal,
            "retry_count": 0,
            "error": None,
            "human_pending": False,
            "pipeline_status": "running",
            "detected_peaks": [],
            "phases": [],
            "orientations": [],
        }
        int_result = agent_integration(int_state)
        assert not int_result.get("error"), int_result.get("error")
        recip = int_result["reciprocal_map"]
        assert recip["intensity"].shape == (len(recip["q_oop"]), len(recip["q_ip"]))
        assert np.any(np.isfinite(recip["intensity"]) & (recip["intensity"] > 0))
        print(f"  Intensity shape: {recip['intensity'].shape}")

        profile_1d = int_result["integrated_1d"]
        assert len(profile_1d["q"]) == len(profile_1d["I"]) > 0
        assert np.all(np.diff(profile_1d["q"]) > 0)
        print(f"  1D profile: {len(profile_1d['q'])} points")

        # --- Step 6: Run peak detection + phase ID ---
        print("\n[6/6] AGENT 4+5: Peak Detection → Phase Identification...")
        peak_state = {
            "raw_image_path": edf_path,
            "image_data": img_data,
            "incident_angle": meta["incident_angle"],
            "wavelength": meta["wavelength"],
            "calibration": cal,
            "reciprocal_map": recip,
            "integrated_1d": profile_1d,
            "retry_count": 0,
            "error": None,
            "human_pending": False,
            "pipeline_status": "running",
            "detected_peaks": [],
            "phases": [],
            "orientations": [],
        }

        from giwaxs_agent.agents.nodes import agent_peak_detection
        peak_result = agent_peak_detection(peak_state)
        peaks = peak_result.get("detected_peaks", [])
        assert peaks, peak_result.get("error")
        # The strongest synthetic ring is within the detector's q range.
        assert any(abs(p["q_total"] - meta["peaks"][0][1]) < 0.03 for p in peaks)
        print(f"  Peaks detected: {len(peaks)}")
        for p in peaks[:8]:
            print(f"    q={p['q_total']:.3f} A^-1  d={p['d_spacing']:.2f} A  "
                  f"I={p['intensity']:.0f}  conf={p['confidence']:.2f}")

        phases = []
        if peaks:
            from giwaxs_agent.agents.nodes import agent_phase_identification
            phase_state = {**peak_state, "detected_peaks": peaks}
            phase_result = agent_phase_identification(phase_state)
            phases = phase_result.get("phases", [])
            print(f"\n  Phase candidates:")
            for ph in phases[:3]:
                n_matched = len(ph.get('matched_peak_indices', []))
                print(f"    {ph['name']} ({ph['space_group']}): "
                      f"score={ph['matching_score']:.0%} "
                      f"({n_matched} peaks matched) "
                      f"conf={ph['confidence']:.2f}")

        # --- Summary ---
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print(f"  Ingestion:     ✅")
        print(f"  Calibration:   ✅ (loaded .poni)")
        print(f"  Integration:   {'✅' if recip else '❌'}")
        print(f"  Peak Detection: {len(peaks)} peaks found")
        print(f"  Phase ID:      {phases[0]['name'] if phases else 'no match'} (score={phases[0]['matching_score']:.0%})" if phases else "  Phase ID:      no match")
        print("=" * 60)

if __name__ == "__main__":
    test_full_pipeline_with_synthetic_data()
