"""Exercise the public callback directly and the optional UI without serving files."""

from pathlib import Path
import runpy
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module")
def web():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "web_ui.py"))


def test_no_invented_geometry_or_upload_paths_in_browser_errors(web):
    analyze = web["analyze_giwaxs"]
    failed = {"pipeline_status": "paused", "error": "Detector header wavelength mismatch in upload-marker"}
    with patch.dict(analyze.__globals__, run_pipeline=lambda **_: failed):
        for args in [(None, "file", 0.12), ("image", None, 0.12), ("image", "file", None)]:
            status, *outputs = analyze(*args)
            assert "入射角" in status and not any(outputs)
        status, *outputs = analyze("image", "file", 0.12)
        assert "波长" in status and "upload-marker" not in status and not any(outputs)


def test_optional_gradio_uses_blank_inputs_and_consistent_output_order(web, monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    gr = pytest.importorskip("gradio")
    with patch.object(gr.Blocks, "launch", side_effect=AssertionError("no server in tests")):
        ui = web["build_ui"]()
    event = next(d for d in ui.config["dependencies"] if len(d["outputs"]) == 4)
    props = {c["id"]: c["props"] for c in ui.config["components"]}
    assert len(event["inputs"]) == 5
    assert all(props[c].get("value") is None for c in event["inputs"])
    assert [props[c]["label"] for c in event["outputs"]] == [
        "分析状态", "物相候选", "峰与质量指标", "分析报告",
    ]
