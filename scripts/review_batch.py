#!/usr/bin/env python3
"""Batch review: present summary of each sample type for human decisions."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).parent.parent
ANNOTATED = PROJECT / "data" / "processed" / "annotated_dataset.json"


def summarize_for_review(data: dict):
    """Group patterns by sample and present summary for batch decisions."""
    records = data.get("records", [])

    # Group by sample
    samples = {}
    for r in records:
        s = r["sample"]
        if s not in samples:
            samples[s] = []
        samples[s].append(r)

    decisions = {}

    for sample_name, recs in samples.items():
        print(f"\n{'='*70}")
        print(f"SAMPLE: {sample_name}")
        print(f"  Patterns: {len(recs)}")
        print(f"{'='*70}")

        # Aggregate peak positions
        all_peaks = []
        for r in recs:
            for p in r.get("peaks", []):
                if p.get("confidence", 0) > 0.3:
                    all_peaks.append(p["q"])

        # Find most common q-positions (clustered)
        from collections import Counter
        q_bins = Counter()
        for q in all_peaks:
            # Bin to 0.02 resolution
            bin_key = round(q / 0.02) * 0.02
            q_bins[round(bin_key, 2)] += 1

        print(f"\n  Consistent peaks (across all angles):")
        for q_bin, count in q_bins.most_common(10):
            if count >= 3:
                # Compute average q for peaks in this bin
                bin_peaks = [q for q in all_peaks if abs(q - q_bin) < 0.02]
                avg_q = np.mean(bin_peaks)
                d = 2 * np.pi / avg_q if avg_q > 0 else 0
                print(f"    q={avg_q:.3f} Å⁻¹  d={d:.2f} Å  ({count} of {len(recs)*5:.0f} detections)")

        # Phase distribution
        phases = Counter(r["top_phase"] for r in recs)
        print(f"\n  Phase distribution (auto-detected):")
        for ph, count in phases.most_common():
            print(f"    {ph}: {count}/{len(recs)} patterns")

        # Phase assessment details
        assessments = [r.get("phase_assessment", {}) for r in recs]
        reasons = Counter(a.get("reason", "") for a in assessments)
        print(f"\n  Phase assessment issues:")
        for reason, count in reasons.most_common():
            print(f"    {reason}: {count} patterns")

        # Quality
        quality = [r.get("quality", {}) for r in recs]
        avg_peaks = np.mean([q.get("n_peaks", 0) for q in quality])
        avg_conf = np.mean([q.get("avg_peak_confidence", 0) for q in quality])
        print(f"\n  Quality: avg {avg_peaks:.1f} peaks, avg confidence {avg_conf:.2f}")

        # Best pattern (most peaks, highest confidence)
        best = max(recs, key=lambda r: (
            r.get("quality", {}).get("n_high_quality_peaks", 0),
            r.get("quality", {}).get("avg_peak_confidence", 0)
        ))
        print(f"\n  Best pattern (angle={best['angle_idx']}):")
        print(f"    {best['n_peaks']} peaks:")
        for p in best.get("peaks", []):
            d = 2 * np.pi / p["q"] if p["q"] > 0 else 0
            print(f"      q={p['q']:.4f} Å⁻¹  d={d:.2f} Å  "
                  f"I={p['intensity']:.0f}  conf={p['confidence']:.3f}")
        print(f"    Phase candidates:")
        for ph in best.get("all_phases", [])[:5]:
            print(f"      {ph['name']:30s} score={ph['score']:.0%}")

        # Decision
        print(f"\n  ── DECISION for {sample_name} ──")
        print("  Assign a phase only when the candidate peaks and experiment metadata support it.")
        print(f"  Phase options:")

        # Get unique phase candidates across all patterns
        all_candidates = set()
        for r in recs:
            for ph in r.get("all_phases", []):
                all_candidates.add(ph["name"])
        for i, ph in enumerate(sorted(all_candidates)):
            print(f"    [{i+1}] {ph}")

        print(f"  Enter correct phase (number or name, 'skip' to defer):")
        decision = input(f"  > ").strip()

        if decision.lower() == "skip":
            decisions[sample_name] = {"action": "skip"}
        elif decision.isdigit():
            idx = int(decision) - 1
            candidates = sorted(all_candidates)
            if 0 <= idx < len(candidates):
                decisions[sample_name] = {"action": "assign", "phase": candidates[idx]}
        else:
            decisions[sample_name] = {"action": "assign", "phase": decision}

        print(f"  → {sample_name}: {decisions[sample_name]}")

    return decisions


def apply_decisions(data: dict, decisions: dict):
    """Apply batch decisions to all records."""
    records = data.get("records", [])
    applied = 0

    for r in records:
        sample = r["sample"]
        if sample in decisions:
            d = decisions[sample]
            if d["action"] == "assign":
                r["top_phase"] = d["phase"]
                r["annotation_status"] = "human_corrected"
                r["human_decision"] = f"phase_assigned: {d['phase']}"
                # Update phase_assessment
                r["phase_assessment"]["top_phase"] = d["phase"]
                r["phase_assessment"]["needs_human"] = False
                r["phase_assessment"]["reason"] = f"Human assigned: {d['phase']}"
                applied += 1
            elif d["action"] == "skip":
                r["human_decision"] = "skipped"

    # Update statistics
    data["annotations"]["statistics"]["human_corrected"] = applied
    data["annotations"]["statistics"]["auto_accepted"] = applied

    return data


def main():
    with open(ANNOTATED) as f:
        data = json.load(f)

    print("GIWAXS ANNOTATION — BATCH REVIEW")
    print("Review one sample type at a time.")
    print()

    decisions = summarize_for_review(data)

    print(f"\n{'='*70}")
    print("Applying decisions...")
    data = apply_decisions(data, decisions)

    with open(ANNOTATED, "w") as f:
        json.dump(data, f, indent=2, default=str)

    print(f"  Saved: {ANNOTATED}")
    print(f"\n  Summary:")
    for sample, d in decisions.items():
        print(f"    {sample}: {d}")

    # Re-run exports
    from annotate import export_gixi_format, export_vlm_format
    export_gixi_format(data, PROJECT / "data" / "processed" / "gixi_training.json")
    export_vlm_format(data, PROJECT / "data" / "processed" / "vlm_fewshot.json")


if __name__ == "__main__":
    main()
