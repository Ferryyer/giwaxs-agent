"""Synthetic peak locations, widths and integrated areas on known q grids."""

import numpy as np
import pytest

from giwaxs_agent.agents import nodes
from giwaxs_agent.tools.io_tools import detect_peaks_1d, fit_peak_profile


def synthetic_peak(q):
    # Unit-area Gaussian and Lorentzian with the same 0.018 inverse angstrom FWHM.
    x = (q - 1.002) / 0.009
    gaussian = np.sqrt(np.log(2) / np.pi) * np.exp(-np.log(2) * x**2)
    lorentzian = 1.0 / (np.pi * (1 + x**2))
    return (2.0 / 0.009) * (0.69 * gaussian + 0.31 * lorentzian)


@pytest.mark.parametrize("descending", [False, True])
def test_fit_recovers_offset_center_width_and_window_area(descending):
    q = 0.94 + 0.12 * np.linspace(0, 1, 401) ** 1.2
    intensity = synthetic_peak(q)
    mask = (q > 0.95) & (q < 1.05)
    y = intensity[mask]
    expected_area = np.sum(np.diff(q[mask]) * (y[1:] + y[:-1]) / 2)
    if descending:
        q, intensity = q[::-1], intensity[::-1]
    result = fit_peak_profile(q, intensity, 1.0)
    assert result["success"]
    assert result["q"] == pytest.approx(1.002, abs=1e-7)
    assert result["fwhm"] == pytest.approx(0.018, rel=1e-5)
    assert result["eta"] == pytest.approx(0.31, rel=1e-5)
    assert result["area"] == pytest.approx(expected_area, rel=1e-5)
    assert result["area"] < 2.0


@pytest.mark.parametrize("descending", [False, True])
def test_raw_half_prominence_width_uses_both_edges_on_the_q_grid(descending):
    q = np.array([0.9, 0.95, 0.97, 1, 1.04, 1.05, 1.06])
    intensity = np.array([0, 0, 2, 4, 2, 0, 0])
    if descending:
        q, intensity = q[::-1], intensity[::-1]
    (peak,) = detect_peaks_1d(q, intensity, width=1)
    assert peak["fwhm_q"] == pytest.approx(0.07)


def test_fit_failure_cannot_turn_the_peak_height_into_an_area(monkeypatch):
    from lmfit.models import PseudoVoigtModel

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic nonconvergence")

    monkeypatch.setattr(PseudoVoigtModel, "fit", fail)
    q = np.linspace(0.94, 1.06, 401)
    intensity = synthetic_peak(q)
    result = fit_peak_profile(q, intensity, 1.0)
    assert not result["success"] and result["reason"] == "fit_failed"
    assert result["area"] is result["fwhm"] is result["q_err"] is None
    monkeypatch.setattr(nodes, "subtract_background_snip", lambda data: data)
    (raw,) = detect_peaks_1d(q, intensity)
    detected = nodes.agent_peak_detection({"integrated_1d": {"q": q, "I": intensity}})
    (peak,) = detected["detected_peaks"]
    assert peak["method"] == "scipy"
    assert peak["fwhm_q"] == raw["fwhm_q"] > 0
    assert peak["intensity"] == raw["intensity"]
    assert peak["q_total"] == raw["q_total"]


def test_insufficient_data_do_not_produce_a_width_or_area():
    q = np.linspace(0.97, 1.03, 6)
    intensity = synthetic_peak(q)
    intensity[1:3] = np.nan
    result = fit_peak_profile(q, intensity, 1.0)
    assert result["reason"] == "insufficient_points"
    assert result["fwhm"] is result["area"] is None
    flat = fit_peak_profile(q, np.ones_like(q), 1.0)
    assert not flat["success"] and flat["reason"] == "degenerate_profile"
    with pytest.raises(ValueError, match="matching 1D"):
        fit_peak_profile(q, intensity[:-1], 1.0)
