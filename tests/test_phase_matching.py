"""One-to-one d-spacing coverage and review decisions on synthetic patterns."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from giwaxs_agent.agents import nodes
from giwaxs_agent.tools.io_tools import match_phases_database, phase_review_required

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_image.py"
SPEC = importlib.util.spec_from_file_location("single_image", SCRIPT)
assert SPEC and SPEC.loader
single_image = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(single_image)


def database(tmp_path, patterns, **settings):
    phases = [
        {"name": name, "d_spacings": [[str(i), d, 1] for i, d in enumerate(values)]}
        for name, values in patterns
    ]
    path = tmp_path / "phases.yaml"
    path.write_text(yaml.safe_dump({"phases": phases, "matching": settings}), encoding="utf-8")
    return str(path)


def match(path, values, **kwargs):
    return match_phases_database(values, [1.0] * len(values), path, **kwargs)


@pytest.mark.parametrize("positions", [[7.51] * 3, [7.50, 7.51, 7.52]])
def test_nearby_observations_cannot_overcount_one_database_line(tmp_path, positions):
    path = database(tmp_path, [("A", [7.51, 3.2])])
    candidate, = match(path, positions)
    assert candidate["matched_count"] == 1
    assert candidate["matched_peak_indices"] == [positions.index(7.51)]
    assert candidate["matched_reference_indices"] == [0]
    assert candidate["matching_score"] == candidate["confidence"] == 0.5
    assert phase_review_required([candidate])


def test_optimal_assignment_keeps_an_exclusive_alternative(tmp_path):
    # 10.10 can use either reference. Only 10.00 can accept 9.90.
    path = database(tmp_path, [("A", [10.00, 10.25])], min_matched_peaks=2)
    candidate, = match(path, [10.10, 9.90])
    assert candidate["matched_peak_indices"] == [0, 1]
    assert candidate["matched_reference_indices"] == [1, 0]
    assert candidate["matching_score"] == 1.0
    assert candidate["mean_relative_error"] == pytest.approx((0.15 / 10.25 + 0.01) / 2)
    assert not phase_review_required([candidate])


def test_selects_lower_error_and_preserves_original_indices(tmp_path):
    path = database(tmp_path, [("A", [4.0, 2.0, 4.0])])
    candidate, = match(path, [0, np.nan, 4.05, np.inf, 2.0, 4.01, 4.01, -1])
    assert candidate["matched_peak_indices"] == [4, 5]
    assert candidate["matched_reference_indices"] == [1, 0]
    assert candidate["mean_relative_error"] == pytest.approx(0.01 / 4 / 2)
    assert candidate["matched_count"] == candidate["total_ref_peaks"] == 2
    assert phase_review_required([candidate])  # fewer than three distinct positions
    json.dumps(candidate, allow_nan=False)


def test_repeating_an_observed_position_cannot_cover_adjacent_reference_lines(tmp_path):
    path = database(tmp_path, [("A", [5.00, 5.12])])
    candidate, = match(path, [5.05, 5.05, 5.05])
    assert candidate["matched_peak_indices"] == [0]
    assert candidate["matched_reference_indices"] == [0]
    assert candidate["matched_count"] == 1


def test_competing_patterns_are_flagged_even_at_full_coverage(tmp_path):
    refs = [("C", [1.01, 2, 3]), ("B", [1, 2, 3]), ("A", [1, 2, 3])]
    for order in (refs, refs[::-1]):
        candidates = match(database(tmp_path, order), [3, 1, 2])
        assert [c["name"] for c in candidates] == ["A", "B", "C"]
        assert phase_review_required(candidates)
        assert all(c["matching_score"] == 1.0 for c in candidates)


def test_custom_tolerance_and_evidence_settings_control_review(tmp_path):
    path = database(
        tmp_path, [("A", [4, 5, 7, 9])],
        default_tolerance=0.05, ambiguous_threshold=0.7, min_matched_peaks=3,
    )
    candidates = match(path, [4.12, 5, 7])
    assert candidates[0]["matching_score"] == 0.75
    assert not phase_review_required(candidates)
    assert phase_review_required(match(path, [4.12, 5, 7], tolerance=0.02))
    for invalid in (0, -0.1, np.inf, np.nan, True):
        with pytest.raises(ValueError, match="tolerance"):
            match(path, [5], tolerance=invalid)


def test_no_hits_yields_no_leading_candidate_and_requires_review(tmp_path, monkeypatch):
    path = database(tmp_path, [("A", [4, 5, 7])])
    monkeypatch.setattr(nodes, "_DEFAULT_PHASE_DB", path)
    peaks = [{"d_spacing": 15.0, "intensity": 1.0, "confidence": 0.8}]
    result = nodes.agent_phase_identification({"detected_peaks": peaks})
    assert result["phases"] == []
    assert result["human_pending"]
    report = nodes.agent_report({"detected_peaks": peaks, **result})
    assert report["quality"]["phase_ambiguity_flag"]
    assert "No matching phase candidates" in report["report"]["summary"]
    assert match(path, []) == []


@pytest.mark.parametrize("spacing", [0, -1, np.inf, np.nan])
def test_invalid_reference_is_rejected(tmp_path, spacing):
    path = database(tmp_path, [("A", [spacing])])
    with pytest.raises(ValueError, match="Reference d-spacings"):
        match(path, [4.0])


def test_graph_and_cli_keep_peak_index_after_an_invalid_observation(tmp_path, monkeypatch):
    path = database(tmp_path, [("A", [5.0, 3.0, 2.0])])
    monkeypatch.setattr(nodes, "_DEFAULT_PHASE_DB", path)
    peaks = [{"q_total": 0, "d_spacing": 0}, {"q_total": 2 * np.pi / 5, "d_spacing": 5}]
    result = nodes.agent_phase_identification({"detected_peaks": peaks})
    candidates = single_image.match_perovskite_phase(peaks, path)
    assert result["phases"] == candidates
    assert candidates[0]["matched_peak_indices"] == [1]
    assert result["human_pending"] and phase_review_required(candidates)


def test_single_image_never_accepts_a_pattern_without_matches(tmp_path):
    path = database(tmp_path, [("A", [100, 110, 120])])
    x = np.linspace(0.5, 3, 2501)
    profile = sum(100 * np.exp(-0.5 * ((x - q) / 0.01) ** 2) for q in (0.8, 1, 1.3, 1.5, 1.8))
    rows = "\n".join(f"{q:.6f} {y:.6f}" for q, y in zip(x, profile, strict=True))
    chi = tmp_path / "pattern.chi"
    chi.write_text(f"synthetic:q scan\nq intensity\n\n{len(x)}\n{rows}\n", encoding="ascii")
    result = single_image.analyze("synthetic", str(chi), wavelength=1, chi_space="q_A",
                                  phase_db_path=path)
    assert result["n_peaks"] == 5
    assert result["primary_phase"] == "none"
    assert result["phase_candidates"] == []
    assert result["phase_ambiguous"] and result["verdict"] == "needs_review"
