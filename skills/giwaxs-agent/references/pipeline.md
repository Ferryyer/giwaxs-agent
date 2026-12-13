# 8-Agent 管线运行完整指南

---

## 环境检查

```bash
cd project
python3 -c "
import sys; sys.path.insert(0, 'src')
from giwaxs_agent.tools.io_tools import read_detector_image, integrate_giwaxs_2d
from giwaxs_agent.tools.chi_parser import parse_chi_file
print('Core tools: OK')
"
```

## 运行单张图像分析

```python
# 在 project/ 目录下
import sys
sys.path.insert(0, 'src')

from giwaxs_agent.workflows.graph import run_pipeline

result = run_pipeline(
    image_path="data/raw/sample.tiff",
    poni_path="data/calibration/frame.poni",  # 与本次图像对应
    incident_angle=0.15,
    wavelength=1.24,
    calibrant="LaB6",
    use_parallel=True,
)

# 结果
print(result.get("pipeline_status"))  # "completed" | "paused" | "failed"
if result.get("report"):
    print(result["report"]["summary"])
if result.get("phases"):
    for ph in result["phases"]:
        print(f"  {ph['name']}: {ph['matching_score']:.2%}")
```

示例中的数值需要换成本次测量记录。二维分析须显式传入入射角（度）。波长使用 Å，由校准文件和输入值交叉核对，文件未记录时必须提供。文件 SHA-256 只用于核对两阶段之间的内容。校准文件更换后请重新运行。

有当前标样的实测 2θ 残差时，批处理可传 `residual_2theta`（度），交互图可设置 `calibration["residual_2theta"]`。超过 0.02° 时暂停。没有记录时请省略，不要填零。此时初步报告的校准和综合评分为空，须人工复核。

## 交互审核和恢复

批处理入口 `run_pipeline` 在输入和质量检查允许时执行到报告阶段。需要每一步人工确认时，
改用交互图。每次新分析使用新的线程 ID，保留同一个图对象和配置。检查点只保存在内存中。

```python
from uuid import uuid4
from giwaxs_agent.workflows import build_pipeline_with_parallel_fanout, resume_after_human

graph = build_pipeline_with_parallel_fanout()
config = {"configurable": {"thread_id": uuid4().hex}}
result = graph.invoke({
    "raw_image_path": "data/raw/sample.tiff",
    "calibration": {"poni_path": "data/calibration/frame.poni"},
    "incident_angle": 0.15,
}, config)
snapshot = graph.get_state(config)
print(snapshot.next, snapshot.values.get("error"))
```

查看当前证据，并取得本关明确批准后才执行下面一段。每次只前进一关。

```python
result = resume_after_human(graph, config, human_decision={"approved": True})
print(result.get("pipeline_status"), graph.get_state(config).next)
```

静态审核点分别位于校准、积分、物相分析之前。拒绝或未明确批准时不会继续执行。
若 `next` 为空且状态为 `paused`，说明本轮已在质量检查处停止。核对输入和结论，修改输入后另起一轮。
传入非默认 `checkpoint_path` 会提示不支持写入文件。

## 状态 Schema 速查

### DetectedPeak
```python
{
    "q_xy": float,       # Å⁻¹
    "q_z": float,        # Å⁻¹
    "q_total": float,    # Å⁻¹ = sqrt(q_xy² + q_z²)
    "d_spacing": float,  # Å
    "intensity": float,
    "fwhm_q": float,     # Å⁻¹
    "confidence": float, # 0–1
    "character": str,    # "ring" | "arc" | "spot"
    "method": str,       # "gixi" | "scipy" | "lmfit"
}
```

### PhaseAssignment
```python
{
    "name": str,              # "MAPbI3", "alpha-FAPbI3", etc.
    "formula": str,
    "space_group": str,       # "I4/mcm", "Pm-3m"
    "lattice": {"a": ..., "b": ..., "c": ...},
    "matching_score": float,  # fraction of distinct reference positions covered
    "matched_peak_indices": list[int],       # original observed peak indices
    "matched_reference_indices": list[int],  # paired reference row indices
    "matched_count": int,
    "total_ref_peaks": int,
    "mean_relative_error": float,
    "meets_threshold": bool,  # minimum count and coverage for this candidate
    "confidence": float,      # same coverage, without probability calibration
}
```

先看 `quality.phase_ambiguity_flag` 和 `human_pending`。达到单个候选的最低匹配数及
覆盖率后，如果前两项分数差小于 0.10，仍需要复核。无有效候选时保留空列表。

### OrientationResult
```python
{
    "reflection": str,           # "q=1.000"
    "hermans_factor": float,     # -0.5 to 1.0
    "chi_profile": {"chi": [], "intensity_corrected": []},
    "pole_figure": {"chi": [], "intensity": []},
    "classification": str,       # "edge-on" | "face-on" | "random"
    "mosaic_width": float,       # degrees
    "component_fractions": {},
}
```

### QualityMetrics
```python
{
    "overall_confidence": float | None,    # heuristic, requires a measured residual
    "calibration_quality": float | None,
    "snr_estimate": float,
    "peak_count": int,
    "potential_artifacts": list[str],
    "phase_ambiguity_flag": bool,
    "beam_damage_detected": bool | None,   # unavailable for one frame
}
```

### AnalysisReport
```python
{
    "summary": str,                    # VLM-generated
    "phases": list[PhaseAssignment],
    "orientations": list[OrientationResult],
    "crystallite_sizes": dict[str, float],  # nm
    "quality": QualityMetrics,
    "figure_paths": list[str],
    "raw_json": str,
}
```

## 节点函数签名

全部遵循：`def agent_xxx(state: GIWAXSState) -> dict[str, Any]`

| 函数 | 主要设置字段 |
|------|-------------|
| `agent_ingestion` | image_data, image_header |
| `agent_calibration` | calibration (CalibrationResult), wavelength |
| `agent_integration` | reciprocal_map, integrated_1d |
| `agent_peak_detection` | detected_peaks (via add reducer) |
| `agent_orientation` | orientations (via add reducer) |
| `agent_phase_identification` | phases (via add reducer), human_pending |
| `agent_report` | report, quality, pipeline_status |
| `agent_supervisor` | pipeline_status, human_pending |

## 执行顺序

图像读取失败时结束。缺少对应校准、积分失败、没有有效二维强度或峰质量不足时，
暂停并保留已完成的中间结果。检测到峰之后才执行物相和取向分析。
并行图等待两项分析都完成再生成一次报告，串行图按物相、取向的顺序执行。
任一分支报错都会保留错误并暂停。物相歧义或质量不足时，保留初步报告供人工复核。
