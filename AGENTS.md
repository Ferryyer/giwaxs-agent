# AGENTS.md

## Overview

`giwaxs-agent` is a sanitized Python 3.11–3.13 multi-agent analysis pipeline (LangGraph + pyFAI + fabio + silx + SciPy + lmfit) and Agent Skill (`skills/giwaxs-agent/SKILL.md`) for Grazing-Incidence Wide-Angle X-Ray Scattering (GIWAXS) 2D images and 1D `.chi` profiles.

## Commands

- **Install dev environment**: `python3 -m pip install -e '.[dev]'`
- **Run synthetic test suite**: `pytest -q`
- **Analyze single image**: `python3 scripts/analyze_image.py <IMAGE> --poni <CALIB.poni> --wavelength <ANGSTROM>`
- **Convert Fit2D Excel to `.poni`**: `python3 scripts/build_poni_from_excel.py <calibration.xlsx> --output-dir data/calibration`
- **Validate Agent Skill**: `npx skills add . --list`

## Architecture

- `src/giwaxs_agent/` — 8-node LangGraph workflow (`Ingestion → Calibration → Integration → [Peak Detection || Orientation] → Phase ID → Report → Supervisor`), deterministic scattering tools, state schema, and perovskite phase database
- `scripts/` — CLI entry points for single-image analysis, geometry estimation, closed-loop learning (`loop_v2.py`), and Bayesian tuning (`bayesian_tune.py`)
- `skills/giwaxs-agent/` — Portable Agent Skill (`SKILL.md` + `references/`)

## Hard Invariants (Never Violate)

- **Deterministic quantitative work**: Never estimate peak `q`/`d`, FWHM, orientation factors, or phase scores visually with an LLM/VLM; always run the deterministic pyFAI/SciPy/lmfit tools.
- **Calibration provenance**: Never invent or reuse `.poni` geometry from another experiment; require experiment-matched calibration for 2D integration and orientation metrics.
- **Data hygiene**: Never commit raw experimental detector images, `.poni` files, sample IDs, beamline identifiers, tuning artifacts, API keys, or machine-specific paths.
