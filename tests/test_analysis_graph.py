"""Exercise the public LangGraph entry points using one synthetic frame and its calibration."""

from unittest.mock import Mock

import fabio
import numpy as np
import pytest
from test_pipeline_e2e import create_poni_file, create_synthetic_giwaxs_image

from giwaxs_agent.workflows import graph as workflow


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic")
    image, meta = create_synthetic_giwaxs_image()
    path = str(directory / "frame.edf")
    fabio.edfimage.EdfImage(data=image.astype(np.int32)).write(path)
    poni = create_poni_file(
        str(directory / "frame.poni"),
        wavelength=meta["wavelength"],
        distance=meta["distance"],
        pixel1=meta["pixel_size"],
        pixel2=meta["pixel_size"],
    )
    return {
        "image_path": path,
        "poni_path": poni,
        "incident_angle": meta["incident_angle"],
        "wavelength": meta["wavelength"],
    }


def check_full_result(result):
    assert result["pipeline_status"] in ("completed", "paused")
    assert result["error"] is None
    assert result["detected_peaks"] and result["orientations"] and result["phases"]
    assert result["quality"]["peak_count"] == len(result["detected_peaks"])
    assert result["report"]["phases"] == result["phases"]
    assert result["report"]["orientations"] == result["orientations"]
    if result["quality"]["phase_ambiguity_flag"]:
        assert result["human_pending"] and result["pipeline_status"] == "paused"
        assert "Primary phase" not in result["report"]["summary"]


def test_batch_graphs_use_the_same_peaks_and_return_the_complete_result(frame):
    sequential = workflow.run_pipeline(**frame, use_parallel=False)
    parallel = workflow.run_pipeline(**frame, use_parallel=True)
    for result in (sequential, parallel):
        check_full_result(result)
    assert sequential["pipeline_status"] == parallel["pipeline_status"]
    assert sequential["phases"] == parallel["phases"]
    for key, field in [("detected_peaks", "q_total"), ("orientations", "hermans_factor")]:
        np.testing.assert_allclose(
            [r[field] for r in sequential[key]], [r[field] for r in parallel[key]]
        )


@pytest.mark.parametrize(
    "build",
    [
        workflow.build_giwaxs_graph,
        workflow.build_pipeline_with_parallel_fanout,
    ],
)
def test_reviews_advance_one_gate_at_a_time_and_preserve_numpy_data(frame, build):
    graph = build()
    config = {"configurable": {"thread_id": "synthetic-review"}}
    graph.invoke(
        {
            "raw_image_path": frame["image_path"],
            "calibration": {"poni_path": frame["poni_path"]},
            "incident_angle": frame["incident_angle"],
            "wavelength": frame["wavelength"],
        },
        config,
    )
    for gate in ("agent_calibration", "agent_integration", "agent_phase_identification"):
        snapshot = graph.get_state(config)
        assert gate in snapshot.next
        assert isinstance(snapshot.values["image_data"], np.ndarray)
        if gate == "agent_phase_identification":
            assert snapshot.values["detected_peaks"]
            assert not snapshot.values["orientations"]
        for decision in (False, "yes", 1):
            blocked = workflow.resume_after_human(graph, config, {"approved": decision})
            assert blocked["human_pending"] and blocked["pipeline_status"] == "paused"
            assert graph.get_state(config).next == snapshot.next
        with pytest.raises(ValueError, match="new run"):
            workflow.resume_after_human(
                graph, config, {"approved": True, "adjustments": {"change": 1}}
            )
        result = workflow.resume_after_human(graph, config, {"approved": True})
    check_full_result(result)
    assert not graph.get_state(config).next
    with pytest.raises(ValueError, match="No pending"):
        workflow.resume_after_human(graph, config, {"approved": True})


def test_lost_frame_and_missing_calibration_stop_before_integration(frame, monkeypatch):
    integrate = Mock(side_effect=AssertionError("unexpected integration"))
    monkeypatch.setattr(workflow, "agent_integration", integrate)
    missing = workflow.run_pipeline(frame["image_path"] + ".missing")
    assert missing["pipeline_status"] == "failed"
    uncalibrated = workflow.run_pipeline(frame["image_path"])
    assert uncalibrated["pipeline_status"] == "paused"
    assert uncalibrated["human_pending"] and ".poni" in uncalibrated["error"]
    assert "report" not in uncalibrated
    integrate.assert_not_called()


def test_invalid_integration_and_empty_peaks_block_both_analysis_branches(frame, monkeypatch):
    for fn in ("agent_phase_identification", "agent_orientation"):
        monkeypatch.setattr(workflow, fn, Mock(side_effect=AssertionError("unexpected analysis")))
    incomplete = {"reciprocal_map": {"intensity": np.zeros((2, 2))}, "error": None}
    monkeypatch.setattr(workflow, "agent_integration", lambda state: incomplete.copy())
    result = workflow.run_pipeline(**frame)
    assert result["pipeline_status"] == "paused" and "intensity" in result["error"]

    monkeypatch.setattr(
        workflow,
        "agent_integration",
        lambda state: {
            "reciprocal_map": {"intensity": np.ones((2, 2))},
            "integrated_1d": {"q": [1]},
        },
    )
    monkeypatch.setattr(workflow, "agent_peak_detection", lambda state: {"detected_peaks": []})
    result = workflow.run_pipeline(**frame)
    assert result["human_pending"] and "0 detected peaks" in result["error"]


def test_parallel_errors_are_preserved_and_prevent_a_report(frame, monkeypatch):
    monkeypatch.setattr(
        workflow, "agent_phase_identification", lambda state: {"error": "phase error"}
    )
    monkeypatch.setattr(workflow, "agent_orientation", lambda state: {"error": "orientation error"})
    report = Mock(side_effect=AssertionError("must not report a failed analysis"))
    monkeypatch.setattr(workflow, "agent_report", report)
    result = workflow.run_pipeline(**frame)
    assert result["pipeline_status"] == "paused" and result["human_pending"]
    assert "phase error" in result["error"] and "orientation error" in result["error"]
    report.assert_not_called()


def test_success_reaches_completed_instead_of_overwriting_with_running(frame, monkeypatch):
    monkeypatch.setattr(
        workflow, "agent_phase_identification", lambda state: {"phases": [], "human_pending": False}
    )
    monkeypatch.setattr(
        workflow,
        "agent_report",
        lambda state: {
            "report": {"summary": "synthetic"},
            "quality": {"overall_confidence": 0.95},
            "pipeline_status": "completed",
        },
    )
    result = workflow.run_pipeline(**frame, residual_2theta=0.002)
    assert result["report"]["summary"] == "synthetic"
    assert result["pipeline_status"] == "completed"


def test_unsupported_file_checkpoint_warns_without_writing_data(tmp_path):
    path = tmp_path / "test.sqlite"
    with pytest.warns(UserWarning, match="in memory"):
        workflow.build_giwaxs_graph(str(path))
    assert not path.exists()


def test_report_excludes_half_prominence_widths_from_scherrer_estimates():
    report = workflow.agent_report(
        {
            "detected_peaks": [
                {"q_total": 1.0, "confidence": 0.9, "fwhm_q": 0.02, "method": "scipy"},
                {"q_total": 1.2, "confidence": 0.9, "fwhm_q": 0.02, "method": "lmfit"},
            ],
        }
    )
    assert set(report["report"]["crystallite_sizes"]) == {"q=1.200"}


@pytest.mark.parametrize("angle", [None, False, np.nan, np.inf])
def test_missing_or_nonfinite_angle_cannot_silently_select_an_example_geometry(frame, angle):
    request = {**frame, "incident_angle": angle}
    result = workflow.run_pipeline(**request)
    assert result["pipeline_status"] == "paused" and result["human_pending"]
    assert "incident angle" in result["error"]
    assert "integrated_1d" not in result and "report" not in result


@pytest.mark.parametrize("options", [{"wavelength": 1.4}, {"residual_2theta": 0.03}])
def test_mismatched_calibration_stops_before_integration(frame, options, monkeypatch):
    integrate = Mock(side_effect=AssertionError("unexpected integration"))
    monkeypatch.setattr(workflow, "agent_integration", integrate)
    result = workflow.run_pipeline(**{**frame, **options})
    assert result["pipeline_status"] == "paused" and result["human_pending"]
    assert result["error"] and "report" not in result
    integrate.assert_not_called()


def test_web_callback_receives_the_complete_state_and_honors_pauses(frame):
    from pathlib import Path
    import runpy

    script = Path(__file__).resolve().parents[1] / "scripts" / "web_ui.py"
    callback = runpy.run_path(str(script))["analyze_giwaxs"]
    status, phases, peaks, report = callback(**frame)
    assert "初步报告" in status and "未提供校准残差" in status
    assert "参考峰覆盖率" in phases and " ()" not in phases
    assert "Å⁻¹" in peaks and "校准评分 未评估" in peaks and "综合评分 未评估" in peaks
    assert "Hermans" in report and "Scherrer" in report
    status, _, peaks, _ = callback(**frame, residual_2theta=0.004)
    assert "未提供校准残差" not in status and "校准评分 80.0%" in peaks
    status, *outputs = callback(**{**frame, "wavelength": 1.5})
    assert "波长" in status and not any(outputs)
