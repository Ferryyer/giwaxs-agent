"""Calibrated GIWAXS analysis with batch and interactive LangGraph entry points."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from giwaxs_agent.agents.nodes import (
    agent_calibration,
    agent_ingestion,
    agent_integration,
    agent_orientation,
    agent_peak_detection,
    agent_phase_identification,
    agent_report,
    agent_supervisor,
    router_peak_quality,
)
from giwaxs_agent.state.schema import GIWAXSState

_REVIEW_GATES = ("agent_calibration", "agent_integration", "agent_phase_identification")


def _pause(reason: str) -> dict[str, Any]:
    return {"pipeline_status": "paused", "human_pending": True, "error": reason}


def _ingest(state: GIWAXSState) -> dict[str, Any]:
    result = agent_ingestion(state)
    if result.get("error"):
        result["pipeline_status"] = "failed"
    return result


def _calibrate(state: GIWAXSState) -> dict[str, Any]:
    result = agent_calibration(state)
    if result.get("error") or not result.get("calibration"):
        result.update(_pause(result.get("error") or "An experiment-matched .poni is required"))
    return result


def _integrate(state: GIWAXSState) -> dict[str, Any]:
    result = agent_integration(state)
    if result.get("error"):
        result.update(_pause(result["error"]))
        return result
    reciprocal = result.get("reciprocal_map") or {}
    intensity = np.asarray(reciprocal.get("intensity"))
    if intensity.ndim != 2 or not np.any(np.isfinite(intensity) & (intensity > 0)):
        result.update(
            _pause("No usable reciprocal-space intensity for peak or orientation analysis")
        )
    elif not result.get("integrated_1d"):
        result.update(_pause("Missing integrated profile for peak detection"))
    return result


def _detect(state: GIWAXSState) -> dict[str, Any]:
    result = agent_peak_detection(state)
    if result.get("error"):
        result.update(_pause(result["error"]))
    elif router_peak_quality(result) == "human_review":
        count = len(result.get("detected_peaks", []))
        result.update(
            _pause(f"Review {count} detected peaks before phase and orientation analysis")
        )
    return result


def _orientation(state: GIWAXSState) -> dict[str, Any]:
    # Phase identification writes 'error' in the same step on the parallel graph.
    # Preserve both failures without two writes to a single LangGraph channel.
    result = dict(agent_orientation(state))
    result["orientation_error"] = result.pop("error", None)
    return result


def _report(state: GIWAXSState) -> dict[str, Any]:
    errors = [state.get("error"), state.get("orientation_error")]
    if any(errors):
        return _pause(" / ".join(error for error in errors if error))
    return agent_report(state)


def _build_graph(*, parallel: bool, interactive: bool, checkpoint_path: str) -> CompiledStateGraph:
    if checkpoint_path != ":memory:":
        # Previous versions accepted this parameter but always used InMemorySaver.
        warnings.warn(
            "Checkpoints are in memory only. No file will be written to checkpoint_path.",
            UserWarning,
            stacklevel=3,
        )
    workflow = StateGraph(GIWAXSState)
    workflow.add_node("agent_ingestion", _ingest)
    workflow.add_node("agent_calibration", _calibrate)
    workflow.add_node("agent_integration", _integrate)
    workflow.add_node("agent_peak_detection", _detect)
    workflow.add_node("agent_phase_identification", agent_phase_identification)
    workflow.add_node("agent_orientation", _orientation)
    workflow.add_node("agent_report", _report)
    workflow.add_node("agent_supervisor", agent_supervisor)

    def proceed(node: str, targets: list[str]) -> None:
        def route(state: GIWAXSState) -> str | list[str]:
            if state.get("error") or state.get("pipeline_status") in ("failed", "paused"):
                return END
            return targets

        workflow.add_conditional_edges(node, route, [*targets, END])

    workflow.add_edge(START, "agent_ingestion")
    proceed("agent_ingestion", ["agent_calibration"])
    proceed("agent_calibration", ["agent_integration"])
    proceed("agent_integration", ["agent_peak_detection"])

    # Both analyses consume the newly detected peaks. Only the report needs both results.
    analyses = ["agent_phase_identification", "agent_orientation"]
    if parallel:
        proceed("agent_peak_detection", analyses)
        workflow.add_edge(analyses, "agent_report")
    else:
        proceed("agent_peak_detection", ["agent_phase_identification"])
        workflow.add_edge("agent_phase_identification", "agent_orientation")
        workflow.add_edge("agent_orientation", "agent_report")
    workflow.add_edge("agent_report", "agent_supervisor")
    workflow.add_edge("agent_supervisor", END)
    return workflow.compile(
        checkpointer=InMemorySaver() if interactive else None,
        interrupt_before=list(_REVIEW_GATES) if interactive else [],
    )


def build_giwaxs_graph(checkpoint_path: str = ":memory:") -> CompiledStateGraph:
    """Interactive sequential graph. Keep the graph and thread for all three reviews."""
    return _build_graph(parallel=False, interactive=True, checkpoint_path=checkpoint_path)


def build_pipeline_with_parallel_fanout(checkpoint_path: str = ":memory:") -> CompiledStateGraph:
    """Interactive graph with phase and orientation analysis in parallel after detection."""
    return _build_graph(parallel=True, interactive=True, checkpoint_path=checkpoint_path)


def run_pipeline(
    image_path: str,
    poni_path: str | None = None,
    incident_angle: float | None = None,
    wavelength: float | None = None,
    calibrant: str = "LaB6",
    checkpoint_path: str = ":memory:",
    use_parallel: bool = True,
    *,
    residual_2theta: float | None = None,
) -> dict[str, Any]:
    """Run a batch analysis and return the accumulated state, including quality pauses.

    Supply a detector frame, its matching .poni, an angle in degrees and optionally
    a wavelength in angstroms. Supply residual_2theta in degrees only if measured
    for this calibration. Missing residuals yield a provisional report for review.
    For manual stage approvals use an interactive builder.
    This entry point does not persist detector data or resume a review checkpoint.
    """
    graph = _build_graph(parallel=use_parallel, interactive=False, checkpoint_path=checkpoint_path)
    initial_state = {
        "raw_image_path": image_path,
        "incident_angle": incident_angle,
        "wavelength": wavelength,
        "calibrant": calibrant,
        "retry_count": 0,
        "error": None,
        "human_pending": False,
        "human_feedback": None,
        "pipeline_status": "running",
    }
    if poni_path:
        initial_state["calibration"] = {"poni_path": poni_path, "residual_2theta": residual_2theta}
    return graph.invoke(initial_state)


def resume_after_human(
    graph: CompiledStateGraph,
    config: dict[str, Any],
    human_decision: dict[str, Any],
) -> dict[str, Any]:
    """Advance one pending interactive gate, only on explicit approval.

    A quality pause with no scheduled nodes requires a fresh run with reviewed inputs.
    """
    snapshot = graph.get_state(config)
    if not any(name in _REVIEW_GATES for name in snapshot.next):
        raise ValueError(
            "No pending review gate on this thread. Start a new run for changed inputs."
        )
    if human_decision.get("adjustments"):
        raise ValueError("Start a new run with the reviewed inputs to apply adjustments.")
    if human_decision.get("approved") is True:
        graph.update_state(config, {"human_feedback": human_decision, "human_pending": False})
        graph.invoke(None, config)
        snapshot = graph.get_state(config)

    values = dict(snapshot.values)
    if snapshot.next:
        values.update(pipeline_status="paused", human_pending=True)
    return values
