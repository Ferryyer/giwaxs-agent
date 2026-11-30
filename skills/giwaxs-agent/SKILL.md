---
name: giwaxs-agent
description: >-
  Analyze grazing-incidence wide-angle X-ray scattering (GIWAXS) 2D detector images and 1D .chi curves with deterministic pyFAI/SciPy/lmfit tools and an 8-node LangGraph multi-agent workflow (calibration check, reciprocal-space integration, Bragg peak fitting, orientation/texture metrics, perovskite phase matching, HITL quality gates, and Bayesian loop learning).
  Use when the user wants to process GIWAXS TIFF/EDF/CBF/.chi data, convert Fit2D calibration to .poni, identify perovskite crystal phases, quantify orientation, or tune GIWAXS pipelines.
  触发词：GIWAXS 掠入射广角 X 射线散射分析、钙钛矿相鉴定、倒易空间积分、pyFAI 校准转换、晶体取向度计算。
  Do NOT infer quantitative peaks from visual inspection alone or use without experiment-matched calibration.
compatibility: Requires Python 3.11-3.13 and scientific stack (pyFAI, fabio, silx, scipy, lmfit, langgraph)
---

# GIWAXS Agent

Use the repository's deterministic analysis tools for quantitative work, then interpret their structured outputs. Never infer peak positions, phase scores, orientation factors, or calibration values from visual inspection alone.

## Required inputs

Before running analysis, establish:

- detector image path and format;
- user-provided `.poni` calibration, or an integrated `.chi` curve for 1D-only analysis;
- X-ray wavelength and incident angle;
- `.chi` coordinate type: `2theta`, `q_A`, or `q_nm`;
- material family or candidate phases, if known.

Do not substitute parameters from another experiment. If 2D geometry is missing, pause and request calibration rather than fabricating beam center, distance, pixel size, or rotations.

## Choose a workflow

### Single image or curve

Read [references/pipeline.md](references/pipeline.md). Prefer:

```sh
python3 scripts/analyze_image.py IMAGE \
  --poni CALIBRATION.poni \
  --wavelength WAVELENGTH_ANGSTROM
```

For `.chi`-based 1D analysis, also pass `--chi` and the explicit `--chi-space`. Q in nm⁻¹ converts to q in Å⁻¹ by dividing by 10.

### Full multi-agent pipeline

Read [references/architecture.md](references/architecture.md) and [references/pipeline.md](references/pipeline.md). Use `run_pipeline` when calibrated 2D integration, peak detection, orientation, phase identification, and quality reporting are all required.

Honor HITL pauses for:

- missing or rejected calibration;
- failed integration;
- too few reliable peaks;
- ambiguous phase assignments.

### Loop learning or parameter tuning

Read [references/loop-learning.md](references/loop-learning.md). Require independent training and validation datasets. Keep raw data, annotations, tuning artifacts, and reports outside version control.

### Phase review

Read [references/perovskite-phases.md](references/perovskite-phases.md), then inspect the repository's `configs/perovskite_phases.yaml`. Treat the database as candidate generation, not definitive refinement. Report close alternatives and unmatched peaks.

### Tool API details

Read [references/tools.md](references/tools.md) only when implementing or debugging calls to `giwaxs_agent.tools`.

## Analysis invariants

- Quantitative extraction must come from pyFAI, SciPy, lmfit, or equivalent deterministic tools.
- A `.chi` file can support peak and phase analysis without validating 2D detector geometry.
- Orientation analysis requires a valid 2D reciprocal-space map and therefore experiment-matched calibration.
- Report wavelength, coordinate units, calibration source, thresholds, and uncertainty alongside results.
- Do not label an automated phase match as confirmed when the leading candidates are close.
- A PbI2-like peak alone is not enough to prove beam damage; compare against time series, controls, and perovskite peak evolution.
- Scherrer sizes are approximate and require instrumental broadening considerations.
- Do not upload experimental data or call external VLM/API services unless the user explicitly requests that action.

## Reporting

Return a compact, evidence-backed report containing:

1. inputs and calibration provenance;
2. detected peaks with q, d, intensity, FWHM, and confidence;
3. ranked phase candidates and ambiguity notes;
4. orientation metrics only when calibrated 2D data supports them;
5. quality flags, unmatched features, and likely artifacts;
6. limitations and the next useful validation step.

Separate measured values from interpretation. If the pipeline pauses or fails, report the missing evidence and the minimum user action needed to continue.

