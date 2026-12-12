"""Verify the units and grid consumed by the orientation node on synthetic data."""

from unittest.mock import Mock

import numpy as np
import pyFAI
import pytest
from test_pipeline_e2e import create_poni_file, create_synthetic_giwaxs_image

from giwaxs_agent.agents.nodes import agent_calibration
from giwaxs_agent.tools.io_tools import integrate_giwaxs_2d, load_calibration


def test_calibration_reports_angstroms_and_millimetres_without_changing_pyfai(tmp_path):
    path = create_poni_file(str(tmp_path / "synthetic.poni"), wavelength=1.23)
    loaded = load_calibration(path)
    assert loaded["ai"].wavelength == pytest.approx(1.23e-10, abs=1e-18)
    assert loaded["ai"].pixel1 == pytest.approx(172e-6)
    result = agent_calibration({"calibration": {"poni_path": path}})
    assert result["wavelength"] == pytest.approx(1.23)
    assert result["calibration"]["pixel_size"] == pytest.approx(0.172)


def test_fiber_map_matches_independent_nm_grid_with_asymmetric_bins(tmp_path):
    image, meta = create_synthetic_giwaxs_image(add_noise=False)
    path = create_poni_file(str(tmp_path / "synthetic.poni"), wavelength=meta["wavelength"])
    angle = meta["incident_angle"]
    mask = np.zeros(image.shape, dtype=bool)
    mask[:200, :100] = True

    result = integrate_giwaxs_2d(
        image, pyFAI.load(path), angle, npt_qip=121, npt_qoop=83, mask=mask
    )
    # Exercise the reference directly in radians and reciprocal nanometres.
    reference = (
        pyFAI.load(path)
        .promote("FiberIntegrator")
        .integrate2d_grazing_incidence(
            image,
            npt_ip=121,
            npt_oop=83,
            unit_ip="qip_nm^-1",
            unit_oop="qoop_nm^-1",
            incident_angle=np.deg2rad(angle),
            mask=mask,
        )
    )
    assert result["intensity"].shape == (83, 121)
    assert result["incident_angle"] == angle
    _, ip, oop = reference[:3]
    np.testing.assert_allclose(result["q_ip"], ip / 10, atol=1e-12)
    np.testing.assert_allclose(result["q_oop"], oop / 10, atol=1e-12)
    np.testing.assert_allclose(result["intensity"], reference.intensity)


def test_incompatible_grid_is_rejected():
    ai = Mock()
    fiber = ai.promote.return_value
    result = fiber.integrate2d_grazing_incidence.return_value
    result.inplane = np.arange(4)
    result.outofplane = np.arange(2)
    result.intensity = np.ones((4, 2))
    with pytest.raises(ValueError, match="grid"):
        integrate_giwaxs_2d(np.ones((8, 8)), ai, 0.15, npt_qip=4, npt_qoop=2)
