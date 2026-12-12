# 系统架构详细设计

> 来源：`results/08-system-architecture-design.md`、`project/CLAUDE.md`

---

## 架构模式：Supervisor-Worker 混合 3 层

```
┌─────────────────────────────────────────────────────┐
│ Layer 3: Supervisor (agent_supervisor)              │
│   路由决策 · HITL 门控 · 错误恢复 · 质量门          │
├─────────────────────────────────────────────────────┤
│ Layer 2: Workers (6 analysis agents)                │
│   Ingestion · Calibration · Integration             │
│   PeakDetection ‖ Orientation (Send 并行)           │
│   PhaseID · Report                                  │
├─────────────────────────────────────────────────────┤
│ Layer 1: Tools (deterministic, no VLM)              │
│   pyFAI · fabio · silx · scipy · lmfit · gixi      │
│   chi_parser · peak_filters · io_tools              │
└─────────────────────────────────────────────────────┘
```

## Tool-First 原则

**永远不用外部的 LLM API 做定量提取。** 工具 → 确定性结果 → Claude Code Agent 解读。

| 任务 | 方式 | 精度 |
|------|------|------|
| 峰位置 (q) | pyFAI/scipy 确定性计算 | ±0.1% |
| d-spacing | 2π/q 确定性 | ±0.1% |
| Herman 因子 | 数学计算 (管切割→极图) | 解析解 |
| 相鉴定 | 数据库匹配 | top-3 排序 |
| 报告生成 + 解读 | Claude Code Agent (读 JSON) | 自然语言 |
| 异常检测 + 追问 | Claude Code Agent (对话式) | 交互式 |

## 并行扇出 (LangGraph Send API)

```
agent_integration
       │
       ▼
  fan_out_peaks_and_orientation(state) → [
      Send("agent_peak_detection", snapshot),
      Send("agent_orientation", snapshot),
  ]
       │
       ├── agent_peak_detection ──┐
       │                          ├──▶ agent_phase_identification
       └── agent_orientation ─────┘
              (结果通过 Annotated[list, operator.add] 合并)
```

## HITL 门控设计

3 处 `interrupt_before` + Supervisor 质量检查：

```
Gate 1: agent_calibration 前
  → 无 .poni? → interrupt → 人工提供或确认自动校准

Gate 2: agent_integration 前
  → 校准残差 > 0.02°? → interrupt → 人工检查校准质量

Gate 3: agent_phase_identification 后
  → 相歧义 (Δscore<0.2)? → human_pending=True → 人工选择
```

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
    retry_count: int          # 每节点最多 3 次重试
    error: Optional[str]      # 错误信息
    human_pending: bool       # 等待人工输入
    pipeline_status: str      # running | paused | completed | failed
```

## 技术栈

| 层 | 技术 | 版本约束 |
|----|------|---------|
| 编排 | LangGraph | ≥1.0 |
| 检查点 | SQLite (开发) / PostgreSQL (生产) | — |
| 图像 IO | fabio | ≥2025.10.0 |
| 校准+积分 | pyFAI | ≥2025.1 |
| 背景扣除 | silx SNIP | ≥2.0 |
| 峰检测 (可选) | gixi Faster R-CNN | 需用目标数据集独立验证 |
| 峰检测 (回退) | scipy + lmfit pseudo-Voigt | — |
| 相鉴定 | 本地 20-相 DB + COD API 回退 | — |
| 报告生成 | Claude Code Agent (零外部 API) | 读 JSON → 自然语言 |
| VLM (微调·可选) | Qwen2.5-VL-7B LoRA | 未来阶段, 图像模式识别 |
| 合成数据 | pygidSIM + domain randomization | — |
| Python | 3.11–3.13 | NumPy ≥1.24 且 <3。Python 3.13 需要 NumPy ≥2.1 |

## 错误处理策略

```
每节点最多 3 次重试:
  retry_count < 3 → 返回 error, retry_count+1
  retry_count ≥ 3 → pipeline_status = "failed"

致命错误:
  - 图像不存在/损坏 → 直接 failed
  - 校准缺失 → paused (HITL)
  - 所有峰置信度 < 0.3 → paused (HITL)
```
