#!/usr/bin/env python3
"""Gradio UI for the same batch workflow as the Python API.

Install the ui extra and run python3 scripts/web_ui.py from the checkout.
"""

import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.workflows.graph import run_pipeline


def _number(value, spec):
    return format(value, spec) if value is not None and math.isfinite(value) else "未评估"


def _error_hint(error):
    # Do not echo upload paths or parser exceptions to the browser.
    reason = str(error).casefold()
    for marker, hint in (
        ("wavelength", "请核对输入波长、图像头单位和 .poni 中的波长。"),
        ("changed", "校准文件已变更，请复核后重新运行。"),
        ("residual", "请核实标样的 2θ 残差，应为 0–0.02° 的实测值。"),
        ("incident angle", "请提供本次测量的入射角（度）。"),
        ("peak", "请检查积分曲线和峰的质量。"),
        ("image", "请检查图像格式和有效像素。"),
    ):
        if marker in reason:
            return hint
    return "请核对图像和同次实验的校准文件。"


def format_result(state):
    """Return status, candidate phases, peaks and quality, then the analysis report."""
    status = state.get("pipeline_status")
    if state.get("error"):
        reason = "读取失败" if status == "failed" else "分析已暂停"
        return f"{reason}。{_error_hint(state['error'])}", "", "", ""
    if not state.get("report"):
        return "分析未生成报告，请复核输入。", "", "", ""

    quality = state["quality"]
    calibration = state["calibration"]
    review = []
    if calibration["residual_2theta"] is None:
        review.append("未提供校准残差")
    if quality["phase_ambiguity_flag"]:
        review.append("物相候选有歧义")
    if status != "completed" or state.get("human_pending") or review:
        status_text = "初步报告，需人工复核。" + "，".join(review or ["请核对质量指标"])
    else:
        status_text = "分析完成，请结合实验条件核实。"

    phases = ["### 物相候选"]
    for item in state["phases"]:
        group = f" ({item['space_group']})" if item.get("space_group") else ""
        phases.append(f"- **{item['name']}**{group} "
                      f"参考峰覆盖率 {item['matching_score']:.1%} "
                      f"({item['matched_count']}/{item['total_ref_peaks']})")
    if not state["phases"]:
        phases.append("未匹配到物相候选。")

    peaks = ["### 峰与质量指标"]
    for item in state["detected_peaks"]:
        peaks.append(f"- q={item['q_total']:.4f} Å⁻¹，d={item['d_spacing']:.2f} Å，"
                     f"峰评分 {item['confidence']:.2f} ({item['method']})")
    peaks.extend([
        "",
        f"- 波长 {state['wavelength']:.7g} Å ({calibration['wavelength_source']})",
        f"- 2θ 残差（度） {_number(calibration['residual_2theta'], '.5g')}",
        f"- 校准评分 {_number(quality['calibration_quality'], '.1%')}",
        f"- 综合评分 {_number(quality['overall_confidence'], '.1%')}",
        f"- 信噪比 {_number(quality['snr_estimate'], '.1f')}",
        "- 单帧未评估束流损伤。",
    ])
    report = state["report"]
    text = ["### 分析报告", report["summary"]]
    if state["orientations"]:
        text.extend(["", "**取向**"])
        for item in state["orientations"]:
            text.append(f"- {item['reflection']}，{item['classification']}，"
                        f"Hermans 因子 {_number(item['hermans_factor'], '.3f')}")
    if report["crystallite_sizes"]:
        text.extend(["", "**Scherrer 表观尺寸（未校正仪器展宽和应变）**"])
        for key, size in report["crystallite_sizes"].items():
            text.append(f"- {key}，{size} nm")
    return status_text, "\n".join(phases), "\n".join(peaks), "\n".join(text)


def analyze_giwaxs(image_path, poni_path, incident_angle, wavelength=None, residual_2theta=None):
    if not image_path or not poni_path or incident_angle is None:
        return "请提供图像、同次实验的 .poni 文件和入射角。", "", "", ""
    return format_result(run_pipeline(
        image_path=image_path, poni_path=poni_path, incident_angle=incident_angle,
        wavelength=wavelength, residual_2theta=residual_2theta,
    ))


def build_ui():
    import gradio as gr

    with gr.Blocks(title="GIWAXS 分析", analytics_enabled=False) as ui:
        gr.Markdown("# GIWAXS 分析\n校准文件须与当前探测器图像和实验几何匹配。"
                    "若 .poni 未记录波长，请输入本次测量的波长。没有实测残差时请留空。")
        with gr.Row():
            with gr.Column():
                image = gr.File(label="探测器图像", file_types=[".tiff", ".tif", ".edf", ".cbf"])
                poni = gr.File(label="对应的校准文件", file_types=[".poni"])
                angle = gr.Number(value=None, label="入射角（度）")
                wavelength = gr.Number(value=None, label="波长（Å）")
                residual = gr.Number(value=None, label="标样 2θ 残差（度，可选）")
                run = gr.Button("运行分析", variant="primary")
            with gr.Column():
                status = gr.Textbox(label="分析状态", lines=2, interactive=False)
                phases = gr.Markdown(label="物相候选")
                peaks = gr.Markdown(label="峰与质量指标")
                report = gr.Markdown(label="分析报告")
        run.click(fn=analyze_giwaxs, inputs=[image, poni, angle, wavelength, residual],
                  outputs=[status, phases, peaks, report])
    return ui


if __name__ == "__main__":
    build_ui().launch(share=False)
