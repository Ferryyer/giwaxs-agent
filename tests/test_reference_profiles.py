"""Check diagnostic curve comparisons on generated inputs in explicit units."""

from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from test_pipeline_e2e import create_poni_file, create_synthetic_giwaxs_image

from giwaxs_agent.tools.chi_parser import compute_curve_correlation, parse_chi_file
from giwaxs_agent.tools.io_tools import load_calibration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import estimate_geometry as diagnostic
import loop_v2 as loop


def write_profile(path, x, intensity):
    data = "".join(f"{a:.15g} {b:.15g}\n" for a, b in zip(x, intensity, strict=True))
    path.write_text(f"synthetic:scan\naxis intensity\n\n{len(x)}\n" + data, encoding="ascii")
    return path


@pytest.mark.parametrize("row", ["2 missing", "bad 5", "2", "nan 5", "2 inf", ""])
def test_bad_rows_never_shift_an_axis_or_shorten_a_declared_scan(tmp_path, row):
    path = tmp_path / "example.chi"
    path.write_text(f"generated:scan\ncolumns\n\n3\n1 4\n{row}\n3 9\n")
    with pytest.raises(ValueError):
        parse_chi_file(path)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("space", ["2theta", "q_A", "q_nm"])
def test_reference_loaders_keep_the_measured_wavelength_and_paired_axis(tmp_path, space, order):
    tth = np.linspace(2.0, 12.0, 501)
    intensity = 20 + 100 * np.exp(-0.5 * ((tth - 6) / 0.15) ** 2)
    wavelength = 1.21
    q = 4 * np.pi * np.sin(np.deg2rad(tth / 2)) / wavelength
    x = {"2theta": tth, "q_A": q, "q_nm": q * 10.0}[space]
    path = write_profile(tmp_path / "fixture.chi", x[::order], intensity[::order])
    result = loop.load_ground_truth(path, space, wavelength)
    assert result["wavelength"] == wavelength
    np.testing.assert_allclose(result["q"], q, rtol=1e-12)
    np.testing.assert_allclose(result["intensity"], intensity)
    assert result["chi_peaks"][0]["q_total"] == pytest.approx(q[200], abs=0.003)


def test_unknown_units_and_unpaired_input_stop_before_detector_io(tmp_path, monkeypatch):
    path = write_profile(tmp_path / "ref.chi", [1, 2, 3], [0, 3, 0])
    with pytest.raises(ValueError, match="space"):
        loop.load_ground_truth(path, "unknown", 1.23)
    read = Mock(side_effect=AssertionError("unexpected detector I/O"))
    monkeypatch.setattr(diagnostic, "read_detector_image", read)
    with pytest.raises(ValueError, match="space"):
        diagnostic.estimate_geometry("unused", path, 1.23)
    runner = loop.PipelineRunner(loop.LoopConfig(data_root=tmp_path, datasets=[]))
    monkeypatch.setattr(loop, "read_detector_image", read)
    with pytest.raises(ValueError, match="together"):
        runner.run(tmp_path / "unused", 1.23, chi_q=np.arange(3))
    read.assert_not_called()


def test_correlation_needs_finite_ordered_pairs_with_overlap_and_variation():
    x = np.linspace(0.1, 1.2, 257)
    y = np.sin(4 * x)
    assert compute_curve_correlation(x, y, x[::-1], y[::-1]) == pytest.approx(1.0)
    assert compute_curve_correlation(x, y, x, 9 - 3 * y) == pytest.approx(-1.0)
    assert compute_curve_correlation(x, y * 1e200, x, y * 1e-200) == pytest.approx(1.0)
    for axis, values in [(x, y * np.nan), (x, y[:-1]), (x * 0, y), (x, y * 0),
                         (x + 10, y), (x + 1.098, y), (x[:2], y[:2])]:
        with pytest.raises(ValueError):
            compute_curve_correlation(x, y, axis, values)


def test_estimator_uses_rows_for_poni1_and_columns_for_poni2(tmp_path, monkeypatch):
    import fabio

    image, meta = create_synthetic_giwaxs_image(shape=(408, 608), add_noise=False)
    image = image.astype(np.int32)
    detector = tmp_path / "rectangular.edf"
    fabio.edfimage.EdfImage(data=image).write(str(detector))
    pixel = meta["pixel_size"]
    known = create_poni_file(str(tmp_path / "reference.poni"), wavelength=meta["wavelength"],
                             distance=meta["distance"], pixel1=pixel, pixel2=pixel,
                             poni1=204 * pixel, poni2=304 * pixel)
    q, intensity = load_calibration(known)["ai"].integrate1d(image, 500, unit="q_A^-1")
    reference = write_profile(tmp_path / "ref.chi", q[::-1] * 10, intensity[::-1])
    monkeypatch.setattr(diagnostic, "_candidate_grid", lambda shape, pixel: [
        (200, 172, 304, 204, 0), (200, 172, 204, 304, 0),
    ])
    result, ai = diagnostic.estimate_geometry(detector, reference, 1.0, chi_space="q_nm")
    assert result["score"] == pytest.approx(1.0, abs=1e-6)
    assert (result["cx"], result["cy"]) == (304, 204)
    assert ai.poni1 == pytest.approx(204 * pixel)
    assert ai.poni2 == pytest.approx(304 * pixel)
    output = tmp_path / "candidate.poni"
    args = [str(detector), str(reference), "--wavelength", "1.0", "--chi-space", "q_nm"]
    assert diagnostic.main(args) == 0
    assert not output.exists()
    assert diagnostic.main([*args, "--output", str(output)]) == 0
    assert "diagnostic" in output.read_text().lower()
    before = output.read_bytes()
    with pytest.raises(SystemExit) as stopped:
        diagnostic.main([*args, "--output", str(output)])
    assert stopped.value.code == 2 and output.read_bytes() == before


def test_no_usable_geometry_is_a_clear_failure(tmp_path, monkeypatch):
    reference = write_profile(tmp_path / "ref.chi", [1, 2, 3], [0, 1, 0])
    monkeypatch.setattr(diagnostic, "read_detector_image", lambda _: {"data": np.ones((5, 9))})
    monkeypatch.setattr(diagnostic, "_candidate_grid", lambda shape, pixel: [(200, 100, 4.5, 2.5, 0)])
    with pytest.raises(ValueError, match="No usable"):
        diagnostic.estimate_geometry("unused", reference, 1.0, chi_space="q_A")


def test_independent_integrator_does_not_guess_or_reuse_a_geometry(tmp_path):
    first = create_poni_file(str(tmp_path / "first.poni"), wavelength=1.1, distance=0.16)
    second = create_poni_file(str(tmp_path / "second.poni"), wavelength=1.2, distance=0.18)
    runner = loop.PipelineRunner(loop.LoopConfig(data_root=tmp_path, datasets=[]))
    with pytest.raises(ValueError, match="poni"):
        runner._get_integrator(None, 1.1, {})
    with pytest.raises(ValueError, match="wavelength"):
        runner._get_integrator(first, 1.2, {})
    assert runner._get_integrator(first, 1.1, {}).dist == pytest.approx(0.16)
    assert runner._get_integrator(second, 1.2, {}).dist == pytest.approx(0.18)


def test_failed_independent_integration_never_turns_into_a_zero_curve(tmp_path, monkeypatch):
    runner = loop.PipelineRunner(loop.LoopConfig(data_root=tmp_path, datasets=[]))
    monkeypatch.setattr(loop, "read_detector_image", lambda _: {"data": np.ones((4, 6))})
    monkeypatch.setattr(runner, "_get_integrator", lambda *args: None)
    monkeypatch.setattr(loop, "integrate_1d_profile", Mock(side_effect=ValueError("failed integration")))
    with pytest.raises(ValueError, match="failed integration"):
        runner.run(tmp_path / "frame.edf", 1.2, poni_path=tmp_path / "matched.poni")


def test_missing_matches_keep_the_position_penalty_but_no_fictitious_error():
    q = np.linspace(0.1, 1, 20)
    measured = {"q_1d": q, "I_1d": q, "peaks": [], "wavelength": 1.21}
    target = {"q": q, "intensity": q, "chi_peaks": [{"q_total": 0.3}]}
    result = loop.score_pattern(measured, target)
    assert result["position_score"] == 0
    assert result["mean_delta_q"] is None and result["max_delta_q"] is None
    assert result["wavelength_used"] == 1.21
    with pytest.raises(ValueError, match="reference peaks"):
        loop.score_pattern(measured, {**target, "chi_peaks": []})


def test_width_is_on_the_local_axis_in_all_units(tmp_path):
    axis = np.linspace(0, 1, 2001)
    q = 0.4 + 1.3 * axis ** 2
    intensity = 25 + 300 * np.exp(-4 * np.log(2.0) * ((q - 1.0) / 0.026) ** 2)
    for space, x in [("q_A", q), ("q_nm", q * 10), ("2theta", np.rad2deg(2 * np.arcsin(q / (4 * np.pi))))]:
        path = write_profile(tmp_path / "nonuniform.chi", x[::-1], intensity[::-1])
        result = loop.load_ground_truth(path, space, 1.0)
        assert result["chi_peaks"][0]["fwhm_q"] == pytest.approx(0.026, abs=5e-5)


def _pair_fixture(root, n=1):
    for folder in ("detector", "curves", "geometry"):
        (root / folder).mkdir()
    for index in range(n):
        name = f"frame.{index}.edf"
        (root / "detector" / name).touch()
        x = np.linspace(0.1, 1.5, 501)
        y = 25 + 200 * np.exp(-0.5 * ((x - 1) / 0.02) ** 2)
        write_profile(root / "curves" / (name + ".chi"), x, y)
    return loop.LoopConfig(
        data_root=root, output_dir=root / "report", datasets=[{
            "name": "generated", "tiff_subdir": "detector", "chi_subdir": "curves",
            "poni_subdir": "geometry", "space_type": "q_A",
        }],
    )


def test_same_curve_consistency_needs_no_geometry_and_is_labeled(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path)
    read = Mock(side_effect=AssertionError("unexpected detector access"))
    monkeypatch.setattr(loop, "read_detector_image", read)
    controller = loop.LoopController(config)
    result = controller.run_round(1, 1)
    assert result["comparison_mode"] == "same_profile" and result["n_scored"] == 1
    assert result["n_errors"] == 0 and result["n_with_matches"] == 1
    read.assert_not_called()


@pytest.mark.parametrize("n_good", [0, 1])
def test_incomplete_comparisons_are_reported_without_tuning_or_convergence(tmp_path, n_good):
    import json

    config = _pair_fixture(tmp_path, 2)
    for index in range(n_good, 2):
        (tmp_path / "curves" / f"frame.{index}.edf.chi").write_text("truncated")
    controller = loop.LoopController(config)
    with pytest.raises(RuntimeError, match="Incomplete comparison"):
        controller.run_round(1, 2)
    report = (config.output_dir / "round_001.json").read_text(encoding="utf-8")
    assert "NaN" not in report and "Infinity" not in report
    summary = json.loads(report)["summary"]
    assert (summary["n_scored"], summary["n_errors"]) == (n_good, 2 - n_good)
    assert (summary["avg_f1"] is not None) == bool(n_good)
    assert controller.state["rounds"] == []
    assert not (config.output_dir / "loop_state.json").exists()


def test_independent_mode_requires_exact_pair_and_uses_radial_integration(tmp_path):
    import fabio

    config = _pair_fixture(tmp_path)
    controller = loop.LoopController(config, independent=True)
    pair = controller.pairs_with_chi[0]
    assert pair.poni_path == tmp_path / "geometry" / "frame.0.edf.poni"
    with pytest.raises(RuntimeError, match="Incomplete comparison"):
        controller.run_round(1, 1)
    assert "poni_subdir" in (config.output_dir / "round_001.json").read_text()
    image, meta = create_synthetic_giwaxs_image(add_noise=False)
    data = image.astype(np.int32)
    fabio.edfimage.EdfImage(data=data).write(str(pair.tiff_path))
    create_poni_file(str(pair.poni_path), wavelength=meta["wavelength"], distance=meta["distance"],
                     pixel1=meta["pixel_size"], pixel2=meta["pixel_size"])
    q, intensity = load_calibration(str(pair.poni_path))["ai"].integrate1d(data, 1000, unit="q_A^-1")
    write_profile(pair.chi_path, q, intensity)
    actual = controller.runner.run(pair.tiff_path, None, poni_path=pair.poni_path)
    np.testing.assert_allclose(actual["q_1d"], q)
    assert actual["wavelength"] == pytest.approx(meta["wavelength"])
    result = controller.run_round(2, 1)
    assert result["comparison_mode"] == "detector_vs_reference"
    assert result["n_scored"] == 1 and result["n_errors"] == 0


def test_tuning_and_single_image_paths_reuse_the_converted_axis(tmp_path):
    import bayesian_tune

    q = np.linspace(0.3, 1.5, 300)
    intensity = 25 + 125 * np.exp(-0.5 * ((q - 1) / 0.03) ** 2)
    path = write_profile(tmp_path / "curve.chi", q[::-1] * 10, intensity[::-1])
    result = bayesian_tune.ObjectiveFunction._prepare_curve(None, parse_chi_file(path), "q_nm", None)
    np.testing.assert_allclose(result["q"], q)
    np.testing.assert_allclose(result["I_raw"], intensity)
    assert result["gt_peaks"][0]["q_total"] == pytest.approx(1.0, abs=0.005)


def test_configuration_and_dry_run_count_matching_files_without_loading_them(tmp_path, capsys):
    import yaml

    config = _pair_fixture(tmp_path, 2)
    existing = tmp_path / "geometry" / "frame.1.edf.poni"
    existing.touch()
    content = yaml.safe_load((Path(loop.PROJECT) / "configs/loop_v2.yaml").read_text(encoding="utf-8"))
    content["data"] = {"new_data_root": str(tmp_path), "datasets": config.datasets}
    content["output"]["dir"] = str(config.output_dir)
    file = tmp_path / "local.yaml"
    file.write_text(yaml.safe_dump(content), encoding="utf-8")
    loop.main(["--config", str(file), "--dry-run", "--independent"])
    assert "1/2" in capsys.readouterr().out
    assert not config.output_dir.exists()
    with pytest.raises(SystemExit) as status:
        loop.main(["--config", str(file), "--independent"])
    assert status.value.code == 1
    assert "Incomplete comparison" in capsys.readouterr().err
