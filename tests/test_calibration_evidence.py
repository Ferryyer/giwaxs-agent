"""Synthetic experiments only. A loaded geometry does not supply a measured residual."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from test_pipeline_e2e import create_poni_file

from giwaxs_agent.agents import nodes


@pytest.fixture
def geometry(tmp_path):
    return Path(create_poni_file(str(tmp_path / "synthetic.poni"), wavelength=1.23))


def test_loading_a_poni_does_not_invent_calibration_or_beam_damage_evidence(geometry):
    result = nodes.agent_calibration({"calibration": {"poni_path": str(geometry)}})
    calibration = result["calibration"]
    assert calibration["residual_2theta"] is None
    assert calibration["wavelength_source"] == "poni"
    output = nodes.agent_report(result)
    assert output["quality"]["calibration_quality"] is None
    assert output["quality"]["overall_confidence"] is None
    assert output["quality"]["beam_damage_detected"] is None
    assert "residual unavailable" in output["report"]["summary"]
    assert output["human_pending"] is True
    final = {**result, **output}
    final.update(nodes.agent_supervisor(final))
    assert final["pipeline_status"] == "paused" and final["human_pending"]


@pytest.mark.parametrize("value,score", [(0.0, 1.0), (0.011, 0.45), (0.02, 0.0)])
def test_supplied_residual_in_degrees_is_preserved(geometry, value, score):
    state = {"calibration": {"poni_path": str(geometry), "residual_2theta": value}}
    result = nodes.agent_calibration(state)
    assert result["calibration"]["residual_2theta"] == value
    output = nodes.agent_report(result)
    assert output["quality"]["calibration_quality"] == pytest.approx(score)
    assert output["quality"]["overall_confidence"] == pytest.approx(round(0.3 * score, 3))
    assert "residual unavailable" not in output["report"]["summary"]


@pytest.mark.parametrize("value", [-0.01, np.inf, np.nan, False, "invalid", 0.021])
def test_invalid_or_excessive_residual_cannot_pass_the_gate(geometry, value):
    state = {"calibration": {"poni_path": str(geometry), "residual_2theta": value}}
    result = nodes.agent_calibration(state)
    assert result["pipeline_status"] == "paused" and result["human_pending"]
    assert "residual" in result["error"].lower()
    assert nodes.agent_supervisor(state)["pipeline_status"] == "paused"


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, True, 1.8])
def test_invalid_or_conflicting_wavelength_does_not_get_overwritten(geometry, value):
    state = {"calibration": {"poni_path": str(geometry)}, "wavelength": value}
    result = nodes.agent_calibration(state)
    assert result["pipeline_status"] == "paused" and result["human_pending"]
    assert "wavelength" in result["error"].lower()


def test_header_can_cross_check_but_never_replace_explicit_input(geometry, monkeypatch):
    record = {"header": {"Wavelength": "1.23"}, "data": np.ones((2, 3)), "shape": (2, 3), "format": "EDF"}
    monkeypatch.setattr(nodes, "read_detector_image", lambda _: record)
    state = {"raw_image_path": str(geometry), "wavelength": 1.5, "calibration": {"poni_path": str(geometry)}}
    state.update(nodes.agent_ingestion(state))
    assert state["wavelength"] == 1.5
    assert "disagrees" in nodes.agent_calibration(state)["error"]
    state["wavelength"] = 1.23
    for header in ("1.23", "1.23 A", "0.123 nm", "1.23 Å", "1.23e-10 m"):
        state["image_header"] = {"Wavelength": header}
        assert nodes.agent_calibration(state)["wavelength"] == pytest.approx(1.23)
    state["image_header"]["WaveLength"] = "1.5"
    assert "header" in nodes.agent_calibration(state)["error"]


def test_explicit_wavelength_is_applied_to_the_reloaded_integrator_only(geometry, monkeypatch):
    geometry.write_text("\n".join(line for line in geometry.read_text().splitlines()
                                  if not line.startswith("wavelength:")) + "\n")
    before = geometry.read_bytes()
    state = {"calibration": {"poni_path": str(geometry)}, "image_header": {"Wavelength": "1.23"}}
    assert "wavelength" in nodes.agent_calibration(state)["error"].lower()
    state.update(wavelength=1.23, incident_angle=0.15, image_data=np.ones((2, 3)))
    state.update(nodes.agent_calibration(state))
    assert state["calibration"]["wavelength_source"] == "provided"
    observed = []

    def stop(data, ai):
        observed.append(ai.wavelength)
        raise RuntimeError("stop at correction")

    monkeypatch.setattr(nodes, "apply_corrections", stop)
    assert "stop at correction" in nodes.agent_integration(state)["error"]
    assert observed == pytest.approx([1.23e-10], abs=1e-18)
    assert geometry.read_bytes() == before


def test_changed_calibration_between_stages_blocks_integration(geometry, monkeypatch):
    state = nodes.agent_calibration({"calibration": {"poni_path": str(geometry)}})
    state.update(image_data=np.ones((2, 3)), incident_angle=0.15)
    before = geometry.read_text()
    geometry.write_text(before.replace("distance: 0.2", "distance: 0.3"))
    assert geometry.read_text() != before
    correction = Mock(side_effect=AssertionError("unexpected correction"))
    monkeypatch.setattr(nodes, "apply_corrections", correction)
    assert "changed" in nodes.agent_integration(state)["error"]
    correction.assert_not_called()


@pytest.mark.parametrize("field", ["distance", "poni1", "poni2", "rot1", "rot2", "rot3", "detector_config"])
def test_missing_geometry_never_inherits_pyfai_defaults(geometry, field):
    lines = [line for line in geometry.read_text().splitlines() if not line.startswith(field + ":")]
    geometry.write_text("\n".join(lines) + "\n")
    result = nodes.agent_calibration({"calibration": {"poni_path": str(geometry)}, "wavelength": 1.23})
    assert result["pipeline_status"] == "paused" and result["error"]
    assert "calibration" not in result


@pytest.mark.parametrize("replacement", ["distance: 0", "distance: -0.1", "distance: nan", "distance: inf"])
def test_distance_must_be_positive_and_finite(geometry, replacement):
    geometry.write_text(geometry.read_text().replace("distance: 0.2", replacement))
    result = nodes.agent_calibration({"calibration": {"poni_path": str(geometry)}})
    assert "distance" in result["error"].lower()
    assert result["human_pending"]
