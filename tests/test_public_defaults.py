from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from loop_v2 import load_ground_truth

from giwaxs_agent.tools.peak_filters import BraggFilter


def test_packaged_phase_database_is_available() -> None:
    phase_filter = BraggFilter()
    assert len(phase_filter.reflections) > 10


def test_q_angstrom_chi_axis_is_not_rescaled() -> None:
    q = np.linspace(0.5, 1.5, 201)
    intensity = 10 + 200 * np.exp(-0.5 * ((q - 1.0) / 0.02) ** 2)
    rows = "\n".join(f"{x:.6f} {y:.6f}" for x, y in zip(q, intensity))
    payload = f"synthetic:q scan\nq intensity\n\n{len(q)}\n{rows}\n"

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.chi"
        path.write_text(payload, encoding="latin-1")
        result = load_ground_truth(path, "q_A", wavelength=1.0)

    assert np.allclose(result["q"], q)
    assert any(abs(peak["q_total"] - 1.0) < 0.03 for peak in result["chi_peaks"])


def test_loop_keeps_peak_height_separate_from_fitted_area(monkeypatch, tmp_path):
    import loop_v2

    q = np.linspace(0.8, 1.2, 201)
    profile = 100 * np.exp(-0.5 * ((q - 1.0) / 0.01) ** 2)
    config = loop_v2.LoopConfig(data_root=tmp_path, datasets=[])
    runner = loop_v2.PipelineRunner(config)
    # Supply an already computed synthetic profile, with no geometry or detector I/O.
    from types import SimpleNamespace
    monkeypatch.setattr(runner, "_get_integrator", lambda *args: SimpleNamespace(wavelength=1e-10))
    monkeypatch.setattr(loop_v2, "read_detector_image", lambda *args: {"data": profile[None, :]})
    monkeypatch.setattr(
        loop_v2, "integrate_1d_profile", lambda *args, **kwargs: {"I": profile, "q": q}
    )
    monkeypatch.setattr(loop_v2, "subtract_background_snip", lambda data: data)
    (peak,) = runner.run(tmp_path / "synthetic.tiff", wavelength=1.0)["peaks"]
    assert peak["method"] == "lmfit"
    assert peak["intensity"] == 100
    assert 2 < peak["area"] < 3
    assert peak["fwhm_q"] > 0

    monkeypatch.setattr(
        loop_v2, "fit_peak_profile", lambda *args: {"success": False, "area": None, "q": 1.0}
    )
    (peak,) = runner.run(tmp_path / "synthetic.tiff", wavelength=1.0)["peaks"]
    assert peak["method"] == "scipy"
    assert peak["intensity"] == 100
    assert peak["area"] is None and peak["fwhm_q"] > 0
