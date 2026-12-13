# Loop learning and parameter tuning

Use loop learning to compare pipeline peaks with user-provided integrated curves, classify results for review, and tune thresholds without mixing evaluation data into training.

## Data requirements

Configure `configs/loop_v2.yaml` with paths relative to a user-controlled data root. Each dataset needs:

- a unique name;
- TIFF directory;
- the paired `.chi` directory (append `.chi` to the full image filename),
- a `poni_subdir` of verified matching calibrations for `--independent` (append `.poni` to each full image filename),
- material label or `unknown`;
- coordinate type: `2theta`, `q_A`, or `q_nm`.

Use physically or temporally independent datasets for training and validation. Do not tune and report performance on the same frames. Keep a third held-out dataset when final performance claims matter.

Set `beamline.wavelength_angstrom` from the experiment for 2θ profiles. Check
`--dry-run --independent` for missing filenames. The count alone cannot confirm
the geometry. Compare full radial q profiles using the corresponding image's
calibration. The default same-curve check only compares peak settings. Keep
diagnostic geometry candidates separate from measured calibrations.

Read each round's `comparison_mode`, `n_scored`, `n_errors` and `n_with_matches`.
Missing matches receive zero position score and null position errors. Incomplete
rounds retain per-sample diagnostics and stop before updating convergence history.

## Scoring

The v2 loop compares detected peaks with peaks extracted from `.chi` curves:

```text
Composite = 0.30 × Precision + 0.30 × Recall
          + 0.20 × PositionScore + 0.20 × Coverage

PositionScore = 1 - min(mean |Δq|, 0.05) / 0.05
```

Default peak matching tolerance is 0.03 Å⁻¹. Treat these values as starting points, not universal instrument constants.

Suggested review classes:

| Composite | Decision | Action |
|---:|---|---|
| ≥ 0.80 | auto-accept candidate | retain with provenance |
| 0.50–0.80 | flagged | inspect calibration, missed peaks, and artifacts |
| < 0.50 | reject | diagnose coordinate or model mismatch |

## Tuning

The tuner explores peak prominence, minimum SNR, peak-shape window, asymmetry, and Bragg tolerance. Optimize on training data while selecting parameters against an independent validation split.

```sh
python3 scripts/bayesian_tune.py \
  --train-dir /path/to/train/chi \
  --val-dir /path/to/validation/chi \
  --train-space 2theta \
  --val-space q_nm \
  --n-trials 50
```

Penalize large train/validation gaps. Do not publish tuned values without the split definition, sample counts, coordinate units, and uncertainty.

## Loop commands

```sh
python3 scripts/loop_v2.py --config configs/loop_v2.yaml --dry-run
python3 scripts/loop_v2.py --config configs/loop_v2.yaml --round 1 -n 10
python3 scripts/loop_v2.py --config configs/loop_v2.yaml --full --max-rounds 5
```

Stop when the acceptance rate stabilizes across consecutive rounds and manual review no longer reveals systematic calibration or phase errors. A stable score does not prove scientific validity.

## Human review

Review flagged records for:

- coordinate-unit mistakes;
- calibration drift;
- background or substrate peaks;
- low signal-to-noise ratio;
- closely competing phases;
- systematic q offsets;
- beamstop and missing-wedge artifacts.

Persist the reviewer, decision, reason, and source file hash when building reusable training data.

