"""Calibrated synthetic detector data and analytic profiles for the single-image CLI."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import fabio
import numpy as np
import pytest
from scipy.integrate import trapezoid
from test_pipeline_e2e import create_poni_file, create_synthetic_giwaxs_image

from giwaxs_agent.tools.io_tools import fit_peak_profile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_image.py"
SPEC = importlib.util.spec_from_file_location("single_image", SCRIPT)
assert SPEC and SPEC.loader
single = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(single)


def gaussian(q, center=1.0, width=0.018):
    return 100 * np.exp(-np.log(2) * (2 * (q - center) / width) ** 2)


def chi_file(tmp_path, x, intensity):
    rows = "\n".join(f"{v:.13g} {y:.13g}" for v, y in zip(x, intensity, strict=True))
    path = tmp_path / "scan.chi"
    path.write_text(f"synthetic:profile\naxis intensity\n\n{len(x)}\n{rows}\n", encoding="ascii")
    return str(path)


@pytest.mark.parametrize("space", ["2theta", "q_A", "q_nm"])
@pytest.mark.parametrize("descending", [True, False])
def test_nonuniform_profiles_have_the_same_width_in_all_declared_units(tmp_path, space, descending):
    q = 0.8 + 0.5 * np.linspace(0, 1, 801) ** 1.35
    if descending:
        q = q[::-1]
    wavelength = 1.24
    axes = {
        "q_A": q,
        "q_nm": 10 * q,
        "2theta": np.degrees(2 * np.arcsin(q * wavelength / (4 * np.pi))),
    }
    path = chi_file(tmp_path, axes[space], 3 + 8 * q + gaussian(q))
    result = single.analyze("label", path, "unused.poni", wavelength, space)
    peak, = result["peaks"]
    assert peak["q"] == pytest.approx(1.0, abs=1e-6)
    assert peak["fwhm_q"] == pytest.approx(0.018, rel=1e-4)
    assert peak["method"] == "lmfit" and peak["fit_status"] == "ok"
    assert peak["width_half_prominence_q"] > 0
    assert peak["size_nm"] == pytest.approx(31.4)
    assert result["missing_fitted_widths"] == 0
    assert result["calibration"]["file"] is None
    assert result["chi_space"] == space
    json.dumps(result, allow_nan=False)


def test_calibrated_detector_width_comes_from_the_generated_ring(tmp_path):
    data, meta = create_synthetic_giwaxs_image(add_noise=False)
    frame = str(tmp_path / "synthetic.edf")
    fabio.edfimage.EdfImage(data=data.astype(np.int32)).write(frame)
    poni = create_poni_file(
        str(tmp_path / "geometry.poni"),
        wavelength=meta["wavelength"],
        distance=meta["distance"],
        pixel1=meta["pixel_size"],
        pixel2=meta["pixel_size"],
    )
    result = single.analyze(frame, poni_path=poni, wavelength=meta["wavelength"])
    _, center, _, sigma = meta["peaks"][0]
    peak = min(result["peaks"], key=lambda item: abs(item["q"] - center))
    expected_width = 2 * np.sqrt(2 * np.log(2)) * sigma
    assert peak["q"] == pytest.approx(center, abs=0.004)
    assert peak["fwhm_q"] == pytest.approx(expected_width, rel=0.04)
    assert peak["size_nm"] == pytest.approx(2 * np.pi * 0.9 / (10 * expected_width), rel=0.05)
    assert peak["method"] == "lmfit"
    with pytest.raises(ValueError, match="disagrees"):
        single.analyze(frame, poni_path=poni, wavelength=2 * meta["wavelength"])


def test_fit_excludes_sloping_background_and_rejects_an_unresolved_width():
    q = np.linspace(0.85, 1.15, 601)
    mask = (q > 0.95) & (q < 1.05)
    signal = gaussian(q)
    fit = fit_peak_profile(q, signal + 100 + 20 * q, 1, fit_background=True)
    assert fit["success"]
    assert fit["area"] == pytest.approx(trapezoid(signal[mask], x=q[mask]), rel=1e-4)
    clipped = fit_peak_profile(q, gaussian(q, width=0.15) + 4, 1, fit_background=True)
    assert not clipped["success"]
    assert clipped["fwhm"] is None and clipped["area"] is None


def test_failed_fits_have_detection_widths_but_no_sizes(tmp_path, monkeypatch, capsys):
    q = np.linspace(0.8, 1.2, 401)
    path = chi_file(tmp_path, q, gaussian(q))

    def unavailable(_q, _intensity, center, *_args, **_kwargs):
        return {"success": False, "q": center, "fwhm": None, "reason": "fit_failed"}

    monkeypatch.setattr(single, "fit_peak_profile", unavailable)
    result = single.analyze("label", path, wavelength=1, chi_space="q_A")
    peak, = result["peaks"]
    assert peak["method"] == "scipy" and peak["fit_status"] == "fit_failed"
    assert peak["width_half_prominence_q"] > 0
    assert peak["size_nm"] is None and peak["fwhm_q"] is None
    assert result["missing_fitted_widths"] == 1
    assert result["crystallite_sizes_nm"] == {}
    assert result["verdict"] == "needs_review"
    single.report(result)
    assert "不估算" in capsys.readouterr().out
    json.dumps(result, allow_nan=False)


def test_two_similar_labels_do_not_overwrite_each_others_size(tmp_path):
    q = np.linspace(0.8, 1.25, 1001)
    path = chi_file(tmp_path, q, gaussian(q, 1.005, 0.009) + gaussian(q, 1.055, 0.014))
    result = single.analyze("label", path, wavelength=1, chi_space="q_A")
    a, b = result["peaks"]
    assert a["hkl"] == b["hkl"]
    assert a["size_nm"] != b["size_nm"]
    assert list(result["crystallite_sizes_nm"].values()) == [a["size_nm"], b["size_nm"]]


def test_missing_profile_or_units_do_not_fall_back_to_another_input(tmp_path, monkeypatch):
    monkeypatch.setattr(single, "read_detector_image", lambda _: pytest.fail("unexpected frame"))
    with pytest.raises(ValueError, match="chi-space"):
        single.analyze("label", "missing.chi", wavelength=1)
    with pytest.raises(FileNotFoundError):
        single.analyze("label", str(tmp_path / "missing.chi"), wavelength=1, chi_space="q_nm")
    for invalid in (None, 0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="Wavelength"):
            single.analyze("label", wavelength=invalid)
    with pytest.raises(ValueError, match="monotonic"):
        single.detect_profile_peaks(np.array([0, 2, 1]), np.array([0, 2, 0]), "chi")


def test_explicit_wavelength_is_used_when_geometry_omits_it(monkeypatch):
    ai = SimpleNamespace(wavelength=None)
    monkeypatch.setattr(single, "load_calibration", lambda _: {"ai": ai, "wavelength": None})
    monkeypatch.setattr(single, "read_detector_image", lambda _: {"data": np.ones((5, 5))})

    def synthetic_profile(_data, integrator):
        assert integrator is ai
        assert integrator.wavelength * 1e10 == pytest.approx(1.24)
        q = np.linspace(0.8, 1.3, 501)
        return {"q": q, "I": gaussian(q)}

    monkeypatch.setattr(single, "integrate_1d_profile", synthetic_profile)
    result = single.analyze("label", poni_path="geometry.poni", wavelength=1.24)
    assert result["wavelength_A"] == 1.24
    assert result["peaks"][0]["fwhm_q"] == pytest.approx(0.018, rel=1e-4)
