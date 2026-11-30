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
    poni_path="data/calibration/beamline.poni",  # 可选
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

## HITL 恢复

管线在 interrupt 门暂停后：

```python
from giwaxs_agent.workflows.graph import (
    build_pipeline_with_parallel_fanout,
    resume_after_human,
)

graph = build_pipeline_with_parallel_fanout()
config = {"configurable": {"thread_id": "giwaxs-run-1"}}

# 人工决定后恢复
result = resume_after_human(
    graph, config,
    human_decision={"approved": True, "adjustments": {}},
)
```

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
    "matching_score": float,  # fraction of peaks matched
    "matched_peak_indices": list[int],
    "confidence": float,      # 0–1
}
```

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
    "overall_confidence": float,    # 0–1 composite
    "calibration_quality": float,
    "snr_estimate": float,
    "peak_count": int,
    "potential_artifacts": list[str],
    "phase_ambiguity_flag": bool,
    "beam_damage_detected": bool,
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
| `agent_ingestion` | image_data, image_header, wavelength |
| `agent_calibration` | calibration (CalibrationResult) |
| `agent_integration` | reciprocal_map, integrated_1d |
| `agent_peak_detection` | detected_peaks (via add reducer) |
| `agent_orientation` | orientations (via add reducer) |
| `agent_phase_identification` | phases (via add reducer), human_pending |
| `agent_report` | report, quality, pipeline_status |
| `agent_supervisor` | pipeline_status, human_pending |

## 路由函数

| 函数 | 决策 |
|------|------|
| `_route_after_ingestion` | calibration / fail |
| `_route_after_calibration` | integration / pause |
| `_route_after_integration` | peaks / pause |
| `_route_after_peaks` | phase_id / pause |
| `_route_after_phase_id` | report / pause |
| `fan_out_peaks_and_orientation` | Send → [peak_detection, orientation] |
| `router_after_integration` | parallel_fanout / human_review |
| `router_peak_quality` | phase_id / human_review |
