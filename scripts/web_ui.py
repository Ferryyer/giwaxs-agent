#!/usr/bin/env python3
"""
GIWAXS Multi-Agent System — Gradio Web UI

Usage:
  pip install gradio
  python3 scripts/web_ui.py
"""

import sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import gradio as gr
import numpy as np
import json

from giwaxs_agent.workflows.graph import build_giwaxs_graph
from giwaxs_agent.state.schema import GIWAXSState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START


def analyze_giwaxs(image_path, poni_path, incident_angle, wavelength, progress=gr.Progress()):
    """Run the full 8-agent pipeline and return results."""
    if image_path is None:
        return "❌ Please upload a TIFF image", "", "", ""

    # Build graph (no interrupts for auto demo)
    from langgraph.graph import StateGraph
    from giwaxs_agent.agents.nodes import (
        agent_ingestion, agent_calibration, agent_integration,
        agent_peak_detection, agent_phase_identification,
        agent_orientation, agent_report, agent_supervisor,
    )

    def _safe_dict(d):
        result = {}
        for k, v in d.items():
            if isinstance(v, (np.integer,)): result[k] = int(v)
            elif isinstance(v, (np.floating,)): result[k] = float(v)
            elif isinstance(v, np.bool_): result[k] = bool(v)
            elif isinstance(v, dict): result[k] = _safe_dict(v)
            elif isinstance(v, list):
                result[k] = [_safe_dict(i) if isinstance(i, dict) else
                             int(i) if isinstance(i, np.integer) else
                             float(i) if isinstance(i, np.floating) else i
                             for i in v]
            else: result[k] = v
        return result

    def safe_wrap(fn):
        def wrapped(state):
            r = fn(state)
            return _safe_dict(r)
        return wrapped

    workflow = StateGraph(GIWAXSState)
    for name, fn in [
        ("agent_ingestion", agent_ingestion), ("agent_calibration", agent_calibration),
        ("agent_integration", agent_integration), ("agent_peak_detection", agent_peak_detection),
        ("agent_phase_identification", agent_phase_identification), ("agent_orientation", agent_orientation),
        ("agent_report", agent_report), ("agent_supervisor", agent_supervisor),
    ]:
        workflow.add_node(name, safe_wrap(fn))

    workflow.add_edge(START, "agent_ingestion")
    workflow.add_edge("agent_ingestion", "agent_calibration")
    workflow.add_edge("agent_calibration", "agent_integration")
    workflow.add_edge("agent_integration", "agent_peak_detection")
    workflow.add_edge("agent_peak_detection", "agent_phase_identification")
    workflow.add_edge("agent_phase_identification", "agent_report")
    workflow.add_edge("agent_report", "agent_supervisor")
    workflow.add_edge("agent_supervisor", END)

    graph = workflow.compile(checkpointer=InMemorySaver())

    cal = None
    if poni_path:
        cal = {"poni_path": poni_path, "residual_2theta": 0.0,
               "geometry_params": {}, "detector_name": "user-provided", "pixel_size": 0.0}

    initial_state = {
        "raw_image_path": image_path,
        "incident_angle": float(incident_angle), "wavelength": float(wavelength),
        "calibrant": "LaB6", "retry_count": 0, "error": None,
        "human_pending": False, "pipeline_status": "running",
        "detected_peaks": [], "phases": [], "orientations": [], "messages": [],
        "calibration": cal,
    }

    progress(0.1, desc="Reading image...")
    final_state = None
    steps = [
        "agent_ingestion", "agent_calibration", "agent_integration",
        "agent_peak_detection", "agent_phase_identification",
        "agent_report", "agent_supervisor",
    ]
    step_map = {
        "agent_ingestion": 0.2, "agent_calibration": 0.3,
        "agent_integration": 0.4, "agent_peak_detection": 0.55,
        "agent_phase_identification": 0.7, "agent_report": 0.85,
        "agent_supervisor": 1.0,
    }

    try:
        config = {"configurable": {"thread_id": "web-ui-run"}}
        for step_output in graph.stream(initial_state, config):
            node_name = list(step_output.keys())[0]
            node_state = step_output[node_name]
            final_state = node_state
            pct = step_map.get(node_name, 0.5)
            progress(pct, desc=f"Running {node_name}...")

        fs = final_state or {}
        status = fs.get("pipeline_status", "unknown")
        error = fs.get("error", "")

        # Format phases
        phases_text = "**Phases identified:**\n"
        for ph in fs.get("phases", []):
            phases_text += f"- **{ph['name']}** ({ph['space_group']}) — matching score: {ph['matching_score']:.1%}\n"
        if not fs.get("phases"):
            phases_text += "- No phases identified (geometry may need calibration)\n"

        # Format peaks
        peaks_text = "**Detected peaks:**\n"
        for p in fs.get("detected_peaks", []):
            peaks_text += (f"- q={p['q_total']:.4f} Å⁻¹  "
                          f"d={p['d_spacing']:.2f} Å  "
                          f"conf={p['confidence']:.2f}  "
                          f"({p['character']}, {p['method']})\n")
        if not fs.get("detected_peaks"):
            peaks_text += "- No peaks detected\n"

        # Quality
        quality = fs.get("quality", {})
        quality_text = (
            f"**Quality metrics:**\n"
            f"- Overall confidence: {quality.get('overall_confidence', 0):.1%}\n"
            f"- Calibration quality: {quality.get('calibration_quality', 0):.1%}\n"
            f"- SNR: {quality.get('snr_estimate', 0):.1f}  |  "
            f"Phase ambiguity: {quality.get('phase_ambiguity_flag', False)}\n"
            f"- Beam damage: {quality.get('beam_damage_detected', False)}  |  "
            f"Artifacts: {quality.get('potential_artifacts', [])}"
        )

        # Report
        report = fs.get("report", {})
        report_text = f"**Report:** {report.get('summary', 'N/A')}\n\n"
        sizes = report.get("crystallite_sizes", {})
        if sizes:
            report_text += "**Crystallite sizes (Scherrer):**\n"
            for ref, nm in sizes.items():
                report_text += f"- {ref}: {nm} nm\n"

        # Status badge
        if status == "completed":
            status_text = "✅ Pipeline completed"
        elif status == "paused":
            status_text = f"⏸️ Pipeline paused (HITL gate)\n{error or 'Low quality — needs human review'}"
        elif status == "failed":
            status_text = f"❌ Pipeline failed\n{error}"
        else:
            status_text = f"🔄 {status}\n{error}"

        return status_text, phases_text, peaks_text + "\n" + quality_text, report_text

    except Exception as e:
        return f"❌ Error: {str(e)}", "", "", ""


# Build UI
with gr.Blocks(title="GIWAXS Multi-Agent Analysis System", theme=gr.themes.Soft()) as ui:
    gr.Markdown("""
    # 🔬 GIWAXS 钙钛矿多智能体分析系统

    上传 TIFF 图像 → 8-Agent LangGraph 管线自动分析 → 结构化报告

    **Tool-First 原则**: 定量计算用确定性工具 (pyFAI/scipy), 解读在对话中直接完成。
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.File(label="TIFF 图像", file_types=[".tiff", ".tif", ".edf", ".cbf"])
            poni_input = gr.File(label=".poni 校准文件 (可选)", file_types=[".poni"])
            angle = gr.Slider(0.05, 1.0, value=0.15, label="入射角 (degrees)")
            wavelength = gr.Number(value=1.24, label="X射线波长 (Å)", precision=4)
            run_btn = gr.Button("🚀 运行分析", variant="primary", size="lg")

            gr.Markdown("""
            ---
            ### 管线流程
            1. Ingestion — 读取图像
            2. Calibration — 加载几何
            3. Integration — 2D→q空间
            4. Peak Detection — 寻峰
            5. Phase ID — 相鉴定
            6. Report — 结构化输出
            """)

        with gr.Column(scale=2):
            status_output = gr.Textbox(label="管线状态", lines=2)
            phases_output = gr.Markdown(label="相鉴定")
            peaks_output = gr.Markdown(label="峰检测 & 质量")
            report_output = gr.Markdown(label="分析报告")

    run_btn.click(
        fn=analyze_giwaxs,
        inputs=[image_input, poni_input, angle, wavelength],
        outputs=[status_output, phases_output, report_output, peaks_output],
    )

if __name__ == "__main__":
    print("Starting GIWAXS Web UI at http://localhost:7860")
    ui.launch(server_name="0.0.0.0", server_port=7860, share=False)
