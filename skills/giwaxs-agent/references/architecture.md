# GIWAXS 分析工作流

`src/giwaxs_agent/workflows/graph.py` 组织图像读取、校准、积分、峰检测、
物相分析、取向分析、报告生成和质量复核。节点实现在 `src/giwaxs_agent/agents/nodes.py`。

## 计算边界

| 数据 | 计算方法 | 解释限制 |
| --- | --- | --- |
| 峰位置和峰宽 | pyFAI 积分、SciPy 检峰和 lmfit 拟合 | 精度受几何校准、采样和拟合影响 |
| 晶面间距 | d = 2π/q | q 的单位为 Å⁻¹，d 的单位为 Å |
| 取向 | 在倒易空间图上按峰位取管切割并计算 Hermans 因子 | 需要对应图像的校准和有效角度覆盖 |
| 候选物相 | 本地相数据库匹配 | 匹配得分不能单独确认物相 |
| 报告 | 汇总节点输出和质量标记 | 人工复核时保留原始证据与不确定性 |

## 取向和物相分析的依赖

```text
agent_integration → agent_peak_detection
                       ├─ agent_phase_identification ─┐
                       └─ agent_orientation ──────────┴→ agent_report → agent_supervisor
```

物相与取向分析都读取本次检测的峰。并行图在报告前等待两个分支返回，
用独立字段传递错误。串行图先运行物相分析，再运行取向分析。

## 人工复核

交互图在校准、积分、物相分析前使用 `interrupt_before`。批处理不设置这些静态断点。
两种入口均对缺少对应校准、不可用积分、峰质量不足等情况暂停。
出现物相歧义或整体置信度较低时，报告仅供复核。
详见[交互审核和恢复](pipeline.md)。

## 状态管理

```python
class GIWAXSState(TypedDict, total=False):
    # 输入
    raw_image_path: str
    image_data: Optional[ndarray]
    incident_angle: float
    wavelength: Optional[float]

    # 各阶段结果
    calibration: Optional[CalibrationResult]
    reciprocal_map: Optional[ReciprocalSpaceMap]
    integrated_1d: Optional[dict]

    # 并行列 (Annotated[list, add] 合并)
    detected_peaks: Annotated[list[DetectedPeak], operator.add]
    phases: Annotated[list[PhaseAssignment], operator.add]
    orientations: Annotated[list[OrientationResult], operator.add]

    # 最终输出
    report: Optional[AnalysisReport]
    quality: Optional[QualityMetrics]

    # 控制
    retry_count: int          # 已记录的错误次数
    error: Optional[str]      # 错误信息
    human_pending: bool       # 等待人工输入
    pipeline_status: str      # running | paused | completed | failed
```

## 技术栈

| 组件 | 用途 |
| --- | --- |
| LangGraph | 编排节点。交互图使用 InMemorySaver |
| fabio | 读取探测器图像 |
| pyFAI | 读取校准，完成一维和二维积分 |
| silx | SNIP 背景扣除 |
| SciPy 和 lmfit | 检测峰，拟合伪 Voigt 曲线 |
| Python | 3.11–3.13，NumPy ≥1.24 且 <3。Python 3.13 需要 NumPy ≥2.1 |

检查 `pipeline_status`、`error`、`human_pending` 和本轮可用的数据。修正输入后用新线程重跑。
工作流不会代为批准静态审核点，缺少校准时不会继续做二维积分。
