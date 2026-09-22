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
