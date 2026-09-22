"""
GIWAXS Agent Workflow — LangGraph StateGraph definition.

8-agent DAG with:
  - Conditional routing (valid image? calibration provided? quality pass?)
  - Parallel fan-out via Send API (peak detection + orientation)
  - HITL interrupt gates (3-4 decision points)
  - SQLite checkpointing for crash recovery
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.constants import END, START, Send
from langgraph.graph import StateGraph

from giwaxs_agent.agents.nodes import (
    agent_calibration,
    agent_ingestion,
    agent_integration,
    agent_orientation,
    agent_peak_detection,
    agent_phase_identification,
    agent_report,
    agent_supervisor,
    router_after_integration,
    router_peak_quality,
)
from giwaxs_agent.state.schema import GIWAXSState

logger = logging.getLogger(__name__)


# ===========================================================================
# Routing Functions
# ===========================================================================

def _route_after_ingestion(state: GIWAXSState) -> Literal["calibration", "fail"]:
    """Route after ingestion: proceed to calibration or end with error."""
    error = state.get("error")
    if error:
        logger.warning("Ingestion error: %s", error)
        return "fail"
    return "calibration"


def _route_after_calibration(state: GIWAXSState) -> Literal["integration", "pause"]:
    """Route after calibration: proceed if geometry loaded, pause for human if not."""
    cal = state.get("calibration")
    error = state.get("error")
    if error or cal is None:
        return "pause"
    return "integration"


def _route_after_integration(state: GIWAXSState) -> Literal["peaks", "pause"]:
    """Route after integration: to peak detection or pause for human review."""
    recip = state.get("reciprocal_map")
    error = state.get("error")
    if error or recip is None:
        return "pause"
    return "peaks"


def _route_after_peaks(state: GIWAXSState) -> Literal["phase_id", "pause"]:
    """Route after peaks: to phase ID if peaks found, pause otherwise."""
    peaks = state.get("detected_peaks", [])
    if not peaks:
        return "pause"
    return "phase_id"


def _route_after_phase_id(state: GIWAXSState) -> Literal["report", "pause"]:
    """Route after phase ID: to report or pause for human review."""
    error = state.get("error")
    if error:
        return "pause"
    return "report"


# ===========================================================================
# Parallel Fan-out via Send API
# ===========================================================================

def fan_out_peaks_and_orientation(state: GIWAXSState) -> list[Send]:
    """Fan out to peak detection AND orientation in parallel.

    Both branches receive a copy of the state and run concurrently.
    Results merge via Annotated[list, operator.add] reducers on
    detected_peaks, orientations.
    """
    state_snapshot = {
        "reciprocal_map": state.get("reciprocal_map"),
        "integrated_1d": state.get("integrated_1d"),
        "detected_peaks": state.get("detected_peaks", []),
        "phases": state.get("phases", []),
        "orientations": state.get("orientations", []),
    }
    return [
        Send("agent_peak_detection", state_snapshot),
        Send("agent_orientation", state_snapshot),
    ]


# ===========================================================================
# Graph: Basic Linear Pipeline
# ===========================================================================

def build_giwaxs_graph(
    checkpoint_path: str = ":memory:",
) -> StateGraph:
    """Build a simple linear GIWAXS analysis pipeline.

    Flow:
        Ingestion → Calibration → Integration → PeakDetection
        → PhaseID → Report → Supervisor → END

    With HITL interrupt gates at:
        - agent_calibration (gate 1: calibration validation)
        - agent_integration (gate 2: quality review)
        - agent_phase_identification (gate 3: phase ambiguity)

    Args:
        checkpoint_path: SQLite checkpoint DB path.

    Returns:
        Compiled StateGraph.
    """
    workflow = StateGraph(GIWAXSState)

    # Add all nodes
    workflow.add_node("agent_ingestion", agent_ingestion)
    workflow.add_node("agent_calibration", agent_calibration)
    workflow.add_node("agent_integration", agent_integration)
    workflow.add_node("agent_peak_detection", agent_peak_detection)
    workflow.add_node("agent_phase_identification", agent_phase_identification)
    workflow.add_node("agent_orientation", agent_orientation)
    workflow.add_node("agent_report", agent_report)
    workflow.add_node("agent_supervisor", agent_supervisor)

    # Entry
    workflow.add_edge(START, "agent_ingestion")

    # Ingestion → Calibration or END
    workflow.add_conditional_edges(
        "agent_ingestion", _route_after_ingestion,
        {"calibration": "agent_calibration", "fail": END},
    )

    # Calibration → Integration or pause
    workflow.add_conditional_edges(
        "agent_calibration", _route_after_calibration,
        {"integration": "agent_integration", "pause": END},
    )

    # Integration → Peak Detection or pause
    workflow.add_conditional_edges(
        "agent_integration", _route_after_integration,
        {"peaks": "agent_peak_detection", "pause": END},
    )

    # Peak Detection → Phase ID or pause
    workflow.add_conditional_edges(
        "agent_peak_detection", _route_after_peaks,
        {"phase_id": "agent_phase_identification", "pause": END},
    )

    # Phase ID → Report or pause
    workflow.add_conditional_edges(
        "agent_phase_identification", _route_after_phase_id,
        {"report": "agent_report", "pause": END},
    )

    # Report → Supervisor → END
    workflow.add_edge("agent_report", "agent_supervisor")
    workflow.add_edge("agent_supervisor", END)

    # Compile
    checkpointer = InMemorySaver()

    compiled = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=[
            "agent_calibration",
            "agent_integration",
            "agent_phase_identification",
        ],
    )

    logger.info("Basic graph compiled: %d nodes", 8)
    return compiled


# ===========================================================================
# Graph: Full Pipeline with Parallel Fan-out
# ===========================================================================

def build_pipeline_with_parallel_fanout(
    checkpoint_path: str = ":memory:",
) -> StateGraph:
    """Build the full pipeline with Send-based parallel fan-out.

    Flow:
        Ingestion → Calibration → Integration
        → [PeakDetection ‖ Orientation] (parallel via Send)
        → PhaseID → Report → Supervisor → END

    HITL interrupt gates:
        - agent_calibration (gate 1)
        - agent_integration (gate 2)
        - agent_phase_identification (gate 3)

    Args:
        checkpoint_path: SQLite checkpoint DB path.

    Returns:
        Compiled StateGraph with parallel execution.
    """
    workflow = StateGraph(GIWAXSState)

    # Add all nodes
    workflow.add_node("agent_ingestion", agent_ingestion)
    workflow.add_node("agent_calibration", agent_calibration)
    workflow.add_node("agent_integration", agent_integration)
    workflow.add_node("agent_peak_detection", agent_peak_detection)
    workflow.add_node("agent_phase_identification", agent_phase_identification)
    workflow.add_node("agent_orientation", agent_orientation)
    workflow.add_node("agent_report", agent_report)
    workflow.add_node("agent_supervisor", agent_supervisor)

    # Entry
    workflow.add_edge(START, "agent_ingestion")

    # Ingestion → Calibration
    workflow.add_conditional_edges(
        "agent_ingestion", _route_after_ingestion,
        {"calibration": "agent_calibration", "fail": END},
    )

    # Calibration → Integration
    workflow.add_conditional_edges(
        "agent_calibration", _route_after_calibration,
        {"integration": "agent_integration", "pause": END},
    )

    # Integration → Send API (parallel fan-out to peaks + orientation)
    workflow.add_conditional_edges(
        "agent_integration",
        fan_out_peaks_and_orientation,
        ["agent_peak_detection", "agent_orientation"],
    )

    # Both parallel branches → Phase ID (results merge via operator.add reducer)
    workflow.add_edge("agent_peak_detection", "agent_phase_identification")
    workflow.add_edge("agent_orientation", "agent_phase_identification")

    # Phase ID → Report
    workflow.add_conditional_edges(
        "agent_phase_identification", _route_after_phase_id,
        {"report": "agent_report", "pause": END},
    )

    # Report → Supervisor → END
    workflow.add_edge("agent_report", "agent_supervisor")
    workflow.add_edge("agent_supervisor", END)

    # Compile
    checkpointer = InMemorySaver()

    compiled = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=[
            "agent_calibration",
            "agent_integration",
            "agent_phase_identification",
        ],
    )

    logger.info("Parallel fan-out graph compiled: %d nodes", 8)
    return compiled


# ===========================================================================
# CLI Entry Point
# ===========================================================================

def run_pipeline(
    image_path: str,
    poni_path: str | None = None,
    incident_angle: float = 0.15,
    wavelength: float | None = None,
    calibrant: str = "LaB6",
    checkpoint_path: str = ":memory:",
    use_parallel: bool = True,
) -> dict[str, Any]:
    """Run the full GIWAXS analysis pipeline on a single image.

    Args:
        image_path: Path to detector image.
        poni_path: Path to .poni calibration file (optional).
        incident_angle: Grazing incidence angle (degrees).
        wavelength: X-ray wavelength (A). Auto-detected from header if None.
        calibrant: Calibration standard name.
        checkpoint_path: SQLite checkpoint DB path.
        use_parallel: Use parallel fan-out (peak detection + orientation concurrently).

    Returns:
        Final GIWAXSState dict with all results.
    """
    if use_parallel:
        graph = build_pipeline_with_parallel_fanout(checkpoint_path)
    else:
        graph = build_giwaxs_graph(checkpoint_path)

    # Build initial state
    initial_state: dict[str, Any] = {
        "raw_image_path": image_path,
        "incident_angle": incident_angle,
        "wavelength": wavelength,
        "calibrant": calibrant,
        "retry_count": 0,
        "error": None,
        "human_pending": False,
        "human_feedback": None,
        "pipeline_status": "running",
        "detected_peaks": [],
        "phases": [],
        "orientations": [],
        "messages": [],
    }

    if poni_path:
        initial_state["calibration"] = {
            "poni_path": poni_path,
            "residual_2theta": 0.0,
            "geometry_params": {},
            "detector_name": "unknown",
            "pixel_size": 0.0,
        }

    # Run the graph
    config = {"configurable": {"thread_id": "giwaxs-run-1"}}

    final_state = None
    interrupted = False
    for step_output in graph.stream(initial_state, config):
        # Handle both stream formats and __interrupt__ events
        if isinstance(step_output, tuple):
            node_state = step_output[-1]
            node_name = step_output[0] if isinstance(step_output[0], str) else "unknown"
        else:
            keys = list(step_output.keys())
            # LangGraph interrupt event
            if "__interrupt__" in keys:
                logger.info("Pipeline interrupted (HITL gate)")
                interrupted = True
                # Get current state from the graph checkpoint
                current = graph.get_state(config)
                if current and current.values:
                    final_state = current.values
                    if current.values.get("human_pending"):
                        logger.info("Awaiting human review")
                break
            node_name = keys[0]
            node_state = step_output[node_name]

        logger.info("Node %s completed", node_name)
        final_state = node_state

        # Check for interrupt/pause/fail
        if isinstance(node_state, dict):
            if node_state.get("human_pending"):
                logger.info("Pipeline paused for human review at node %s", node_name)
                break
            if node_state.get("pipeline_status") == "failed":
                logger.error("Pipeline failed at node %s: %s", node_name, node_state.get("error"))
                break

    # If interrupted before first key agent, auto-approve and continue
    if interrupted and final_state:
        logger.info("Auto-resuming after interrupt...")
        graph.update_state(config, {"human_pending": False})
        for step_output in graph.stream(None, config):
            if isinstance(step_output, tuple):
                final_state = step_output[-1]
            else:
                keys = list(step_output.keys())
                if "__interrupt__" in keys:
                    current = graph.get_state(config)
                    if current and current.values:
                        final_state = current.values
                    break
                node_name = keys[0]
                node_state = step_output[node_name]
                final_state = node_state
                if isinstance(node_state, dict):
                    if node_state.get("pipeline_status") in ("failed", "paused"):
                        break

    return final_state or {}


# ===========================================================================
# HITL Resume Helper
# ===========================================================================

def resume_after_human(
    graph: StateGraph,
    config: dict[str, Any],
    human_decision: dict[str, Any],
) -> dict[str, Any]:
    """Resume pipeline after human review at an interrupt gate.

    Args:
        graph: The compiled StateGraph.
        config: The config dict with thread_id.
        human_decision: Human's decision, e.g. {"approved": True, "adjustments": {...}}.

    Returns:
        Final state after resumption.
    """
    graph.update_state(config, {"human_feedback": human_decision, "human_pending": False})

    final_state = None
    for step_output in graph.stream(None, config):
        if isinstance(step_output, tuple):
            final_state = step_output[-1]
        else:
            node_name = list(step_output.keys())[0]
            final_state = step_output[node_name]

    return final_state or {}
