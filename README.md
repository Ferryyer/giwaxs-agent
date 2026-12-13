# GIWAXS Agent

[![skills.sh](https://skills.sh/b/Ferryyer/giwaxs-agent?style=flat-square)](https://skills.sh/Ferryyer/giwaxs-agent)

一个面向掠入射广角 X 射线散射（GIWAXS）的 Python 多智能体分析管线。项目使用 LangGraph 编排图像读取、几何校准、倒易空间积分、峰检测、取向分析、相鉴定、质量门控和结构化报告。

> **English Summary**: Deterministic Python + LangGraph multi-agent pipeline and Agent Skill for Grazing-Incidence Wide-Angle X-Ray Scattering (GIWAXS) 2D detector images (`TIFF`/`EDF`/`CBF`) and 1D `.chi` curves—covering `pyFAI` `.poni` calibration, reciprocal-space integration, `SciPy`/`lmfit` Bragg peak fitting, texture/orientation metrics, perovskite phase candidate matching, HITL quality gates, and Bayesian closed-loop parameter tuning.

这是经过脱敏的代码公开版：不包含真实实验图像、校准文件、样品名称、线站信息、训练数据、分析结果或本机路径。所有仪器几何和数据目录都必须由使用者自行提供。

## 30 秒核对曲线轴 / Check a profile in 30 seconds

在已安装的 Python 环境中运行。这个合成示例把倒序的 nm⁻¹ 坐标转换为升序 Å⁻¹，强度跟随坐标移动。无需图像、网络或 GPU。

```python
from giwaxs_agent.tools.chi_parser import chi_profile

curve = {"two_theta": [15, 10, 5], "intensity": [20, 90, 10]}
_, q, counts = chi_profile(curve, "q_nm")
print(q.tolist(), counts.tolist())
```

```text
[0.5, 1.0, 1.5] [10.0, 90.0, 20.0]
```

The example uses synthetic counts. The historical `two_theta` field holds raw coordinates. Declare their units explicitly. Use the [installation guide](#安装) or download the [release files](https://github.com/Ferryyer/giwaxs-agent/releases/latest) and verify `SHA256SUMS`. The wheel provides the API and phase data. The source archive also includes the scripts, tests, configuration examples and Agent Skill.

## 安装 Agent Skill（Claude Code / Codex / Cursor / Antigravity）

```sh
npx skills add Ferryyer/giwaxs-agent
```

## 核心能力

- 8 节点 LangGraph 分析工作流；
- pyFAI、fabio、silx、SciPy 和 lmfit 驱动的确定性分析；
- 峰检测后并行计算候选物相和取向，两项结果都到齐后生成报告；
- `.chi` 文件的 2θ、q(Å⁻¹) 和 Q(nm⁻¹) 解析；
- 本地钙钛矿相数据库匹配；
- 三规则峰过滤与人工审核门；
- 合成数据生成、闭环学习和参数调优工具；
- 可选 VLM 报告解读；没有 API 凭据时使用规则报告。

> 本项目是研究工具，不替代仪器校准、晶体学精修或专家判断。相鉴定、晶粒尺寸和取向结论必须结合标准样、实验元数据与独立方法验证。

## 管线

```text
Ingestion → Calibration → Integration → Peak Detection
                                         ├─ Phase ID ─────┐
                                         └─ Orientation ──┴→ Report → Supervisor
```

校准缺失、积分失败、峰质量不足或相鉴定歧义时，工作流会暂停或标记人工复核，而不是静默猜测。

## 安装

需要 Python 3.11–3.13。使用 Python 3.13 时，核心依赖要求 NumPy 2.1 或更新的 2.x 版本。
可选组件有各自的依赖限制。

The core pipeline supports Python 3.11–3.13. On Python 3.13, use NumPy 2.1 or newer in the 2.x series.

```sh
git clone https://github.com/Ferryyer/giwaxs-agent.git
cd giwaxs-agent
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
```

可选组件：

```sh
# Excel 校准表转换
python3 -m pip install -e '.[excel]'

# VLM 报告接口
python3 -m pip install -e '.[vlm]'

# Gradio 页面
python3 -m pip install -e '.[ui]'
```

### 检查峰拟合 / Check peak fits

```sh
python -m pytest -q tests/test_peak_profiles.py
```

测试使用已知中心和半高宽的合成峰，不需要实验文件。单峰拟合返回 `success`。
拟合成功时 `area` 是拟合曲线在选定窗口内对 q 的积分，`intensity` 保留检测到的峰高。
拟合失败时面积和拟合宽度为 `None`，峰检测节点保留 SciPy 的半突出度宽度并标明 `method="scipy"`。
半突出度宽度和拟合半高宽口径不同，分析前请核对来源。

Earlier builds could silently report zero width and a peak height as the area when
`numpy.trapz` was unavailable. Refit affected profiles before comparing widths or areas.
Check `success` on `fit_peak_profile` and `method` on detected peaks. A SciPy fallback
uses width at half prominence. A successful lmfit result reports fitted FWHM.

## 准备自己的数据

公开仓库不提供实验数据和 `.poni` 文件。建议在本地建立以下目录；这些路径已被 `.gitignore` 排除：

```text
data/
  raw/          TIFF、EDF、CBF 等探测器文件
  calibration/  用户自己的 .poni 文件
  processed/    标注和训练导出
  outputs/      分析结果
```

从仪器或线站记录中确认波长、像素尺寸、样品—探测器距离、光束中心、探测器旋转、入射角，以及 `.chi` 横轴是 2θ、q(Å⁻¹) 还是 Q(nm⁻¹)。不要把其他实验的校准参数当作默认值；2D 取向分析必须使用与当前测量匹配的几何校准。

## 单张图像分析

```sh
python3 scripts/analyze_image.py data/raw/sample.tiff \
  --poni data/calibration/sample.poni \
  --wavelength 1.0
```

如果有已积分的 `.chi` 文件：

```sh
python3 scripts/analyze_image.py data/raw/sample.tiff \
  --chi data/raw/sample.chi \
  --chi-space 2theta \
  --wavelength 1.0
```

使用 `--chi` 时请明确传入 `--chi-space 2theta`、`--chi-space q_nm` 或 `--chi-space q_A`。
Q(nm⁻¹) 转换为 q(Å⁻¹) 时除以 10。文件缺失时脚本会停止。直接积分探测器图时，脚本核对
`--wavelength` 与校准文件中的波长，后者缺失时使用本次提供的波长，不写回校准文件。

**单图结果复核。** 先前的直接积分路径会填入固定宽度 0.02 Å⁻¹，得到约 28.3 nm 的尺寸。
旧版曲线路径也曾把半突出度宽度当作拟合半高宽。请用对应校准或注明横轴的原始曲线重新拟合。

`--json` 返回的每个峰都保留检测宽度 `width_half_prominence_q`。单图脚本在 q 空间拟合
伪 Voigt 峰和局部线性背景。拟合失败或峰宽未能分辨时，`fwhm_q` 和 `size_nm` 为 `null`，
`fit_status` 说明原因。仅用可用的拟合半高宽估算尺寸，沿用 K=0.9。
半高宽小于 0.005 Å⁻¹ 或估算值超出 2–500 nm 时不报告尺寸。
仪器和应变展宽未校正，尺寸只供初步核对。

The single-image CLI needs explicit axis units for a `.chi` profile. Refit previous size
estimates, especially the repeated 28.3 nm value from a fixed detector width. For raw
profiles, `fit_peak_profile(..., fit_background=True)` fits a local linear background
alongside the peak and excludes that background from the integrated area. Inspect
`method`, `fit_status` and `fwhm_q` in each JSON row. The Scherrer estimates use
K=0.9 without instrument or strain corrections. A missing estimate stays null.

Python API：

```python
from giwaxs_agent.workflows.graph import run_pipeline

result = run_pipeline(
    image_path="data/raw/sample.tiff",
    poni_path="data/calibration/sample.poni",
    incident_angle=0.15,
    wavelength=1.0,
)
print(result["pipeline_status"], result.get("error"))
if result.get("report"):
    print(result["report"]["summary"])
```

`run_pipeline` 返回本次运行累积的状态。`completed` 表示计算流程结束，`paused` 表示需要复核，
`failed` 表示输入读取失败。缺少与图像匹配的校准时，流程在积分前停止。物相候选存在歧义时
可能已有初步报告，须核对 `human_pending` 和 `quality`。`use_parallel=False` 可串行执行同一组分析。

The batch API returns the accumulated state, including any provisional report.
Check the status and review flags before interpreting candidate phases. For manual approval
before calibration, integration and phase analysis, use the
[interactive graph](skills/giwaxs-agent/references/pipeline.md).
Its checkpoints live in memory for the lifetime of the graph. The legacy
`checkpoint_path` argument does not save files.

### 几何输入和未评估项 / Calibration evidence

**升级已有代码。** 二维分析现在需要显式传入本次测量的 `incident_angle`（度）。旧入口在未传入时曾使用 0.15°。旧图工作流还会覆盖与校准文件冲突的波长，把没有测量记录的校准残差计为零。若曾依赖上述行为，请核对图像、角度、波长和标样记录，用匹配的校准重新积分。旧报告中的 100% 校准评分不能单独证明几何正确。

- 几何文件须提供有限的距离、PONI 坐标和三个旋转角。距离和探测器两轴的像素尺寸须为正。校准阶段和积分阶段会比对 `.poni` 文件的 SHA-256。摘要只标识文件内容，不能证明实验配对或外部依赖未变化。
- 波长按 Å 输入。校准文件记录的米值按 10¹⁰ 换算。若两者都提供，按相对容差 10⁻⁵ 交叉核对。文件不含波长时，仅将给定值应用到内存中的积分器。图像头只参与核对。未注明单位的数值按本项目的 Å 约定核对，显式单位可用 Å、A、angstrom、nm 或 m。无法解释或不一致时请核对原始元数据。
- 批处理参数 `residual_2theta` 只接受与当前校准匹配的实测 2θ 残差（度）。不清楚时请省略。负值、非有限值或超过项目门限 0.02° 的值会在积分前暂停。残差未知时，已成功计算的结果可作为初步报告查看，`calibration_quality` 和 `overall_confidence` 均为 `None`。这两个分数是启发式指标。单帧的 `beam_damage_detected` 也为 `None`，不能据此排除束流损伤。

Pass the measured incidence angle in degrees for 2D work. Check the detector geometry, pixel sizes and wavelength before reusing old results. The previous graph could use a default angle, replace a supplied wavelength or award a perfect calibration score without a measured residual. A missing `residual_2theta` now leaves both scores unavailable and the provisional report pending review. Do not enter zero as a placeholder. File identity cannot establish whether the calibration belongs to this experiment.

安装 `.[ui]` 后运行 `python3 scripts/web_ui.py`。页面使用同一批处理入口，几何输入初始留空。界面按状态、物相候选、峰与质量指标、分析报告分别展示。The optional Gradio UI uses the same workflow, leaves measurement fields blank and uses Gradio's default local binding with sharing disabled.

### 物相候选与参考峰覆盖率 / Phase candidates

`matching_score` 表示匹配到的不同参考峰位数除以该候选的不同参考峰位总数。每个候选单独比较，
观测峰和参考峰一对一配对。程序先最大化容差内的配对数，再最小化总相对误差。默认相对
d 间距误差须小于 2%，强度不参与打分。完全相同的 d 值只取首个索引。没有匹配的候选不列出。

例如，参考表有两个不同的峰位，三个观测峰都只靠近其中一个，覆盖率就是 1/2。
旧版可能在这种情况下显示 150%。如使用过旧版分数或索引，请用原始峰表重新匹配。

For each candidate, `matched_peak_indices` and `matched_reference_indices` pair the original
observations with reference rows. The phase `confidence` field mirrors reference coverage.
This fraction is a screening metric. It cannot establish the probability or identity of a phase.
With the bundled settings, fewer than three matches, coverage below 80%, a gap below 0.10
between the top two scores, or no matches requires review. The graph and single-image CLI
use the same rule. Verify the reference table for the material under study.

### 二维坐标与单位 / Reciprocal-space coordinates

传给 `integrate_giwaxs_2d` 的入射角用度。返回的 `q_ip`、`q_oop` 与一维 q 均用 Å⁻¹，
强度数组的行对应面外坐标，列对应面内坐标。校准结果的 `wavelength` 用 Å，
`pixel_size` 用毫米。底层 pyFAI 对象仍保留原有 SI 单位。

The 2D integration helper takes the incident angle in degrees. Both axes are in Å⁻¹.
Index intensity as `intensity[oop_index, ip_index]`. A request for 121 in-plane bins
and 83 out-of-plane bins returns an array of shape `(83, 121)`.

**旧结果复核 / Earlier results**　旧版可能使用 pyFAI 默认分箱和单位，并转置二维强度。
请使用原始图像及对应校准重新计算二维图和依赖它的取向结果。
Reprocess earlier 2D maps and derived orientation results with the original matched
calibration. Rescaling the axes alone cannot correct an angle or axis-order error.

## 校准文件

`configs/calibration.example.yaml` 只描述字段格式，不包含任何真实仪器参数。已有 Fit2D 风格 Excel 记录时，可转换为 `.poni`：

```sh
python3 scripts/build_poni_from_excel.py calibration.xlsx \
  --output-dir data/calibration
```

### Fit2D 表格与导出 / Spreadsheet calibration

工作表按 A–I 固定位置读取。可省略表头，或使用下面这行字段名。只有 A 列有文字的行按分组标题处理。数据行九个字段必须填全，数值列使用实际数值，不读公式缓存。尾部的备注列不能补上中间的空格。

```text
sample  pixel_x_um  pixel_y_um  distance_mm  wavelength_A  center_x  center_y  tilt_rot_deg  tilt_angle_deg
```

| 列 | 含义 / Meaning |
| --- | --- |
| A | 用于文件名的本地标识。Local name, unique after filename cleanup. |
| B–C | X、Y 像素尺寸（µm），均大于零。X is the fast axis, Y the slow axis. |
| D–E | 沿直射束的样品到探测器距离（mm）和波长（Å）。Both must be positive. |
| F–G | 束心 X、Y（像素）。Zero is a valid coordinate. |
| H–I | 依次为倾斜平面方位角、探测器倾角（度）。Use explicit zeros for a known untilted detector. |

核对图像方向与导出坐标约定。脚本使用 pyFAI 的 Fit2D 转换，未自动翻转图像。运行前检查标样来源、表格单位、输出目录和文件名。可用 `--sheet NAME` 选择工作表。已存在的文件、链接或同名目标会在批量写入前报错。单个文件写入后重新加载核对，使用同一文件系统的硬链接创建最终文件。若中途发生 I/O 错误，请保留已生成的文件，检查后换新目录重试。

The converter calls pyFAI's `setFit2D`, including the tilt-dependent distance and beam-centre offsets. Verify the image orientation used for your calibration, particularly for formats that Fit2D may flip. The writer checks each temporary file by reloading it before creating the destination. It requires hard-link support. The batch is not a single transaction. The exported calibration still needs validation against the matching standard.

**旧结果复核 / Earlier results.** 旧版可能交换像素轴、将零束心换成示例值、因缺测而错列或向同一文件追加多段校准。请保留旧文件，用原始标样记录重新转换至新目录，再核对环位和方向。Recheck earlier spreadsheet-generated calibrations before interpreting q values, sizes or orientation. Re-export from the original measurement record into a new directory.

### 候选几何 / Candidate geometry

用同次测量的探测器图像和已核实的径向 `.chi` 曲线检查候选几何。下面的文件名和数值仅作格式示例，请换成实际记录。第一条命令只打印候选，第二条将已知方形像素尺寸固定为 172 µm，并保存一份带诊断标记的新文件。

```sh
python3 scripts/estimate_geometry.py sample.tiff sample.chi --chi-space 2theta --wavelength 1.0
python3 scripts/estimate_geometry.py sample.tiff sample.chi --chi-space 2theta --wavelength 1.0 \
  --pixel-size-um 172 --output data/calibration/candidate.poni
```

`--chi-space` 必填。指定 `2theta`（度）、`q_A`（Å⁻¹）或 `q_nm`（nm⁻¹）。`--wavelength` 按 Å 输入。四行文件头的第四行须给出实际点数。横轴可递增或递减，坐标与强度必须成对且有限。两个曲线各自至少三个采样点落在交集内，且强度有可分辨的变化，才计算相关系数。

The grid checks trial square pixels, detector distances, PONI positions and small rotations. Each score uses 500 interpolated samples on the displayed radial q overlap. The overlap can differ across candidates. Pixel pitch and distance can yield the same ratio, so the top correlation cannot establish a unique geometry. The optional `--output` writes a new diagnostic candidate. Verify the standard, dimensions, units and orientation before using any geometry for analysis.

## 闭环学习

先在 `configs/loop_v2.yaml` 中填写数据根目录、每组数据的子目录和 `space_type`。2θ 曲线须填写 `beamline.wavelength_angstrom`，不要启用波长猜测。不同波长应分别配置。假设图像文件名为 `frame.01.edf`，相应的 `.chi` 文件名为 `frame.01.edf.chi`。开启 `--independent` 时，还需要在该组的 `poni_subdir` 中放置已核实的 `frame.01.edf.poni`，不能将搜索候选直接当成实测校准。

```sh
python3 scripts/loop_v2.py --config configs/loop_v2.yaml --dry-run --independent
python3 scripts/loop_v2.py --config configs/loop_v2.yaml --round 1 -n 10 --independent
```

The dry run counts matching paths without checking their contents. The default `same_profile` mode compares peak settings on the same curve. With `--independent`, `detector_vs_reference` compares radial detector integration to a separate reference. Record the experiment provenance and keep held-out data separate. Neither comparison establishes phase identity or generalization.

无匹配峰时位置分为零，位置误差留空。查看每轮 JSON 的 `n_scored`、`n_errors` 和 `n_with_matches`。不完整的轮次保留逐项诊断、返回非零状态，不计入调参或收敛记录。请使用新的输出目录，以免覆盖先前轮次文件。

**旧结果复核 / Recheck older comparisons.** 旧版可能从假定峰位覆盖给定波长，矩形图的 X/Y 轴可能被互换，强度缺失时相关系数也可能虚高。请用原始有序数据、实测波长和对应标样重新核对。Recompute old diagnostic scores from the original measurements if their axes, wavelength or calibration were inferred. Previously the independent path could reuse a guessed geometry or compare an in-plane projection to radial q.

参数调优使用相互独立的训练集与验证集：

```sh
python3 scripts/bayesian_tune.py \
  --train-dir /path/to/train/chi \
  --val-dir /path/to/validation/chi \
  --train-space 2theta \
  --val-space q_nm \
  --train-wavelength 1.0
```

真实数据、调优结果和状态文件都不会进入 Git 历史。

## 测试

端到端测试会临时生成合成 Debye–Scherrer 环和 `.poni` 文件，不需要真实实验数据：

```sh
pytest -q
```

## Skill

`skills/giwaxs-agent/` 包含遵循 [Agent Skills](https://agentskills.io) 规范的可复用分析 Skill（可通过 `npx skills add Ferryyer/giwaxs-agent` 一键安装）。它要求使用者提供数据与校准，并把定量计算交给确定性工具；详细模式按需读取 `references/`。

## 隐私边界

公开仓库明确不包含真实样品名、文件前缀、实验批次、线站/学校/实验室标识、原始数据、校准文件、训练集、调参结果、分析报告、API 密钥或本机绝对路径。

## 许可证

本项目采用 [PolyForm Noncommercial License 1.0.0](LICENSE)，允许非商业用途使用、修改和分发；商业授权需另行取得许可。
