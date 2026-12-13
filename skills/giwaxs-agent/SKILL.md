---
name: giwaxs-agent
description: >-
  Analyze grazing-incidence wide-angle X-ray scattering (GIWAXS) .tif/.tiff/.edf/.cbf detector frames with .poni pyFAI calibration, or integrated .chi 1D curves, using deterministic pyFAI/SciPy/lmfit tools and an 8-node LangGraph multi-agent workflow (qxy-qz reciprocal-space maps, Bragg peak fitting, Hermans orientation factor, perovskite PbI2/alpha/delta phase matching, HITL quality gates, Bayesian loop learning).
  Use when the user wants to process GIWAXS data, convert Fit2D calibration to .poni, identify perovskite crystal phases, quantify orientation, or tune GIWAXS pipelines; also use mid-run when calibration or integration fails or peaks/phase assignments need human-in-the-loop review.
  触发词：GIWAXS 掠入射广角 X 射线散射分析、钙钛矿衍射相鉴定、倒易空间积分、pyFAI 校准转换、晶体取向度计算。
  Do NOT use for standard powder XRD without grazing-incidence/pyFAI semantics, VLM visual guessing of peak positions, or analysis without experiment-matched calibration or the curve inputs required for that mode.
compatibility: Requires Python 3.11-3.13 and scientific stack (pyFAI, fabio, silx, scipy, lmfit, langgraph)
---

# GIWAXS Agent

Use the repository's deterministic analysis tools for quantitative work, then interpret their structured outputs. Never infer peak positions, phase scores, orientation factors, or calibration values from visual inspection alone.

## Workflow & Reference Routing

**Anti-eager-read rule.** Determine the task mode first and read only the single matching reference; never preload all 5 reference files at startup. Read the listed pair only when a route explicitly requires two files. If the task changes mid-run, follow the newly applicable route.

| Active workflow | Reference and action |
| --- | --- |
| Single image or `.chi` curve | Read [pipeline.md](references/pipeline.md) and use the single-sample command below. |
| Full multi-agent pipeline | Read [architecture.md](references/architecture.md) and [pipeline.md](references/pipeline.md). Use `run_pipeline` for calibrated 2D integration, peak detection, orientation, phase identification, and quality reporting. When interactive approval is needed, use the graph with its checkpoints and handle pauses through the table below. |
| Loop learning or Bayesian parameter tuning | Read [loop-learning.md](references/loop-learning.md). Require independent training and validation datasets. Keep raw data, annotations, tuning artifacts, and reports outside version control. |
| Perovskite phase ambiguity review | Use [perovskite-phases.md](references/perovskite-phases.md) and [configs/perovskite_phases.yaml](../../configs/perovskite_phases.yaml) for candidate generation. Report close alternatives and unmatched peaks. A definitive assignment requires independent evidence. |
| Python API or custom node debugging | Read [tools.md](references/tools.md) when implementing or debugging calls to `giwaxs_agent.tools` or a custom node. |

## Required inputs

Before running analysis, establish:

- detector image path and format for detector-frame analysis;
- user-provided `.poni` calibration, or an integrated `.chi` curve for 1D-only analysis;
- X-ray wavelength and incident angle;
- `.chi` coordinate type: `2theta`, `q_A`, or `q_nm`;
- material family or candidate phases, if known.

Do not substitute parameters from another experiment. If 2D geometry is missing, pause and request calibration rather than fabricating beam center, distance, pixel size, or rotations.

## Single image or curve

For a calibrated detector image, run from the repository root.

```sh
python3 scripts/analyze_image.py IMAGE \
  --poni CALIBRATION.poni \
  --wavelength WAVELENGTH_ANGSTROM
```

For `.chi`-based 1D analysis, pass an existing curve with `--chi` and give its explicit `--chi-space`. The CLI requires a positional image argument for the sample label even when it reads only the curve. Q in nm⁻¹ converts to q in Å⁻¹ by dividing by 10.

## Mid-Run HITL & Pause Dispatch

Apply these review gates whenever the evidence triggers them, including when a runner returns a result without a pending interrupt.

| Pause trigger | Next action | User prompt |
| --- | --- | --- |
| Missing or rejected `.poni` calibration | Stop detector integration. Report the missing file or the reason for rejection. Validate an experiment-matched replacement before retrying calibration. A supplied `.chi` supports a separately requested 1D analysis. | “Can you provide the `.poni` for this detector setup and confirm the wavelength and incident angle?” |
| Failed integration or unusable reciprocal-space map | Hold downstream peak and orientation analysis based on that map. Report the integration error or quality flag and check frame readability, calibration, and mask compatibility before rerunning integration. | “Can you confirm the detector frame, matching calibration, and detector mask, or provide corrected inputs?” |
| Too few reliable peaks | Hold phase conclusions. Report the reliable peak count, confidence, and thresholds. Rerun peak detection after reviewing the signal and agreeing on any threshold adjustment or receiving better data. | “Can you share a higher-signal frame or curve, or confirm which peak-detection settings to review?” |
| Close or ambiguous phase candidates, or a `PbI2` beam-damage flag | Follow the phase review route. Report candidate scores and matched and unmatched peaks. Check the exposure series, controls, and whether perovskite peaks weaken as the `PbI2` feature grows. Keep the assignment or damage assessment provisional until supported. | “Can you provide the sample composition and conditions, plus any exposure series or controls that would help distinguish the candidates or check for beam damage?” |

Supply the measured incidence angle in degrees for 2D integration. A wavelength supplied in Å must agree with the matching `.poni`. Provide `residual_2theta` only from the same calibration record. If absent, keep the scores unavailable and the report provisional. A single frame cannot establish the absence of beam damage.

The batch API `run_pipeline` applies quality checks and returns the full state. A paused report remains provisional. For manual stage approval, use `build_giwaxs_graph` or `build_pipeline_with_parallel_fanout` with a fresh thread ID. Keep the graph in memory. Inspect `graph.get_state(config).next` before each decision. Call `resume_after_human` only after explicit approval of that stage. If no next node is scheduled or inputs have changed, start a new run with the reviewed inputs.

## Analysis invariants

- Quantitative extraction must come from pyFAI, SciPy, lmfit, or equivalent deterministic tools.
- A `.chi` file can support peak and phase analysis without validating 2D detector geometry.
- Orientation analysis requires a valid 2D reciprocal-space map and therefore experiment-matched calibration.
- Report wavelength, coordinate units, calibration source, thresholds, and uncertainty alongside results.
- Do not label an automated phase match as confirmed when the leading candidates are close.
- A PbI2-like peak alone is not enough to prove beam damage; compare against time series, controls, and perovskite peak evolution.
- Scherrer sizes are approximate. Check instrument and strain broadening separately. In single-image JSON, retain the fitted width only when `fit_status` is `ok`. Leave unavailable sizes null. Never substitute `width_half_prominence_q` or a fixed width. Refit older CLI estimates from the original profile and geometry.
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

