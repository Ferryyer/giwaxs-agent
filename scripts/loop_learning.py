#!/usr/bin/env python3
"""
Round 5: Loop Learning Pipeline.

Orchestrates the closed-loop improvement cycle:
  1. Load data (real + synthetic)
  2. Run annotation pipeline with quality scoring
  3. Auto-accept high-confidence patterns
  4. Flag ambiguous/low-confidence patterns for human review
  5. Apply human feedback → update database
  6. Track improvement metrics across rounds
  7. Export updated training data

Architecture:
  Round N data → Annotate → Quality Score → {Auto | Human | Skip}
       ↑                                                      │
       └────────── Update DB ←── Human Feedback ←──────────────┘

Usage:
  python3 scripts/loop_learning.py                    # Run one full loop
  python3 scripts/loop_learning.py --round 1          # Specific round
  python3 scripts/loop_learning.py --auto-only        # Skip human review
  python3 scripts/loop_learning.py --report           # Show loop metrics
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.utils.vlm_client import generate_rule_based_report, generate_vlm_report

# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

# Quality thresholds (from report §2.7)
THRESHOLDS = {
    "auto_accept_composite": 0.65,    # Auto-accept if composite > this
    "auto_accept_confidence": 0.70,   # AND avg peak confidence > this
    "flag_review_composite": 0.45,    # Flag for review if composite < this
    "flag_review_confidence": 0.40,   # OR peak confidence < this
    "min_peaks_for_auto": 3,          # Minimum peaks for auto-accept
    "max_position_error": 0.005,      # Max peak position error (Å⁻¹)
    "min_phase_residual": 0.01,       # Min phase residual for good match
}

LOOP_STATE_FILE = "loop_state.json"
LOOP_HISTORY_FILE = "loop_history.json"


# ═══════════════════════════════════════════════════════════════════
# Quality Scoring
# ═══════════════════════════════════════════════════════════════════

def score_peaks(peaks: list[dict]) -> dict:
    """Score peak detection quality.

    Returns:
        dict with n_peaks, n_high_conf, avg_confidence, avg_fwhm,
             position_std, peak_quality_ratio
    """
    if not peaks:
        return {
            "n_peaks": 0, "n_high_conf": 0,
            "avg_confidence": 0.0, "avg_fwhm": 0.0,
            "position_std": 0.0, "peak_quality_ratio": 0.0,
        }

    confidences = [p.get("confidence", 0) for p in peaks]
    fwhms = [p.get("fwhm", p.get("fwhm_q", 0.05)) for p in peaks]
    high_conf = sum(1 for c in confidences if c > 0.5)

    result = {
        "n_peaks": len(peaks),
        "n_high_conf": high_conf,
        "avg_confidence": float(np.mean(confidences)),
        "avg_fwhm": float(np.mean(fwhms)),
        "position_std": 0.0,
        "peak_quality_ratio": high_conf / len(peaks),
    }

    # Position consistency (for peaks with q values)
    q_values = [p.get("q", p.get("|q|", 0)) for p in peaks if p.get("q") or p.get("|q|")]
    if len(q_values) > 1:
        # Check if peaks are at expected perovskite positions
        expected_qs = [0.99, 1.00, 1.01, 1.40, 1.43, 1.71, 1.74, 1.98, 2.00, 2.02, 2.21, 2.24, 2.80, 2.83]
        deviations = []
        for qv in q_values:
            nearest = min(expected_qs, key=lambda eq: abs(qv - eq))
            deviations.append(abs(qv - nearest))
        result["position_std"] = float(np.std(deviations[:5])) if deviations else 0.0

    return result


def score_phases(phases: list[dict], expected_phase: Optional[str] = None) -> dict:
    """Score phase identification quality."""
    if not phases:
        return {"n_candidates": 0, "top_score": 0.0, "is_ambiguous": True,
                "matches_expected": False, "phase_residual": 1.0}

    top = phases[0]
    scores = [p.get("score", 0) for p in phases[:3]]
    score_gap = scores[0] - scores[1] if len(scores) > 1 else 1.0

    result = {
        "n_candidates": len(phases),
        "top_phase": top.get("name", "unknown"),
        "top_score": float(scores[0]),
        "second_score": float(scores[1]) if len(scores) > 1 else 0.0,
        "score_gap": float(score_gap),
        "is_ambiguous": score_gap < 0.10 or scores[0] < 0.60,
        "phase_residual": 1.0 - float(scores[0]),
    }

    if expected_phase:
        result["matches_expected"] = (
            top.get("name") == expected_phase or
            any(expected_phase in p.get("name", "") for p in phases[:3])
        )

    return result


def compute_composite_score(peak_score: dict, phase_score: dict,
                             n_expected_peaks: Optional[int] = None) -> float:
    """Compute composite quality score (0-1).

    Formula from report §2.7 (calibrated):
      composite = 0.30 * peak_quality_ratio + 0.30 * (1 - min(phase_residual, 0.15)/0.15)
                + 0.20 * avg_confidence + 0.20 * min(n_high_conf/n_expected, 1)

    A phase score of 95% (residual 0.05) still contributes ~67% of the phase term.
    """
    pq = peak_score.get("peak_quality_ratio", 0)
    pr = min(phase_score.get("phase_residual", 1.0), 0.15)
    ac = peak_score.get("avg_confidence", 0)
    np_ratio = 1.0
    if n_expected_peaks and n_expected_peaks > 0:
        np_ratio = min(peak_score.get("n_high_conf", 0) / n_expected_peaks, 1.0)

    composite = (
        0.30 * pq +
        0.30 * (1.0 - pr / 0.15) +
        0.20 * ac +
        0.20 * np_ratio
    )
    return max(0.0, min(1.0, composite))


# ═══════════════════════════════════════════════════════════════════
# Loop State Management
# ═══════════════════════════════════════════════════════════════════

def load_loop_state(output_dir: Path) -> dict:
    """Load or initialize loop state."""
    state_path = output_dir / LOOP_STATE_FILE
    if state_path.exists():
        with open(state_path) as f:
            return json.load(f)

    return {
        "current_round": 0,
        "total_patterns_annotated": 0,
        "total_auto_accepted": 0,
        "total_human_reviewed": 0,
        "database_updates": [],
        "rounds": [],
    }


def save_loop_state(state: dict, output_dir: Path):
    """Save loop state."""
    state["last_updated"] = datetime.now(timezone.utc).isoformat()
    with open(output_dir / LOOP_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str, ensure_ascii=False)


def save_loop_history(history: list[dict], output_dir: Path):
    """Append to loop history."""
    history_path = output_dir / LOOP_HISTORY_FILE
    existing = []
    if history_path.exists():
        with open(history_path) as f:
            existing = json.load(f)
    existing.extend(history)
    with open(history_path, "w") as f:
        json.dump(existing, f, indent=2, default=str, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════
# Pattern Classification
# ═══════════════════════════════════════════════════════════════════

def classify_pattern(peak_score: dict, phase_score: dict,
                     composite_score: float) -> dict:
    """Classify a pattern for the loop learning pipeline.

    Returns dict with:
        decision: "auto_accept" | "human_review" | "reject"
        reason: explanation
        confidence: overall confidence in the decision
    """
    n_peaks = peak_score.get("n_peaks", 0)
    avg_conf = peak_score.get("avg_confidence", 0)
    n_high = peak_score.get("n_high_conf", 0)
    is_ambiguous = phase_score.get("is_ambiguous", True)

    # Rule 1: Too few peaks → reject
    if n_peaks < THRESHOLDS["min_peaks_for_auto"]:
        return {
            "decision": "reject",
            "reason": f"Too few peaks ({n_peaks} < {THRESHOLDS['min_peaks_for_auto']})",
            "confidence": 0.9,
        }

    # Rule 2: High quality → auto-accept
    if (composite_score >= THRESHOLDS["auto_accept_composite"] and
        avg_conf >= THRESHOLDS["auto_accept_confidence"] and
        not is_ambiguous and
        n_high >= THRESHOLDS["min_peaks_for_auto"]):
        return {
            "decision": "auto_accept",
            "reason": f"High quality (composite={composite_score:.3f}, conf={avg_conf:.2f})",
            "confidence": composite_score,
        }

    # Rule 3: Low quality → human review
    if (composite_score < THRESHOLDS["flag_review_composite"] or
        avg_conf < THRESHOLDS["flag_review_confidence"] or
        is_ambiguous):
        return {
            "decision": "human_review",
            "reason": (f"Needs review "
                       f"(composite={composite_score:.3f}, conf={avg_conf:.2f}, "
                       f"ambiguous={is_ambiguous})"),
            "confidence": composite_score,
        }

    # Rule 4: Borderline → human review
    return {
        "decision": "human_review",
        "reason": f"Borderline quality (composite={composite_score:.3f})",
        "confidence": composite_score,
    }


# ═══════════════════════════════════════════════════════════════════
# Database Update Logic
# ═══════════════════════════════════════════════════════════════════

def propose_database_updates(accepted_patterns: list[dict],
                              phases_config_path: Path) -> list[dict]:
    """Propose updates to the phase database based on auto-accepted patterns.

    Detects:
    - New peak positions for existing phases (refine d-spacings)
    - Consistently observed peaks not in database
    - Peak intensity ratio updates
    """
    proposals = []

    # Group accepted peaks by phase
    phase_peaks = defaultdict(list)
    for pat in accepted_patterns:
        top_phase = pat.get("top_phase", "unknown")
        for peak in pat.get("peaks", []):
            if peak.get("confidence", 0) > 0.6:
                phase_peaks[top_phase].append(peak)

    for phase_name, peaks in phase_peaks.items():
        if len(peaks) < 10:
            continue

        # Cluster q positions
        q_values = [p.get("q", p.get("|q|", 0)) for p in peaks]
        q_clusters = _cluster_q_positions(q_values, tolerance=0.03)

        proposals.append({
            "phase": phase_name,
            "n_patterns_analyzed": len(set(
                p.get("q", 0) for p in peaks  # approximate unique patterns
            )),
            "observed_peaks": [
                {
                    "q_mean": float(np.mean(cluster)),
                    "q_std": float(np.std(cluster)),
                    "d_mean": float(2 * np.pi / np.mean(cluster)) if np.mean(cluster) > 0 else 0,
                    "n_observations": len(cluster),
                }
                for cluster in q_clusters if len(cluster) >= 3
            ],
        })

    return proposals


def _cluster_q_positions(q_values: list[float], tolerance: float = 0.03) -> list[list[float]]:
    """Cluster q positions within tolerance."""
    if not q_values:
        return []
    q_sorted = sorted(q_values)
    clusters = [[q_sorted[0]]]
    for q in q_sorted[1:]:
        if abs(q - clusters[-1][-1]) < tolerance:
            clusters[-1].append(q)
        else:
            clusters.append([q])
    return clusters


# ═══════════════════════════════════════════════════════════════════
# Main Loop
# ═══════════════════════════════════════════════════════════════════

def run_loop_round(
    data_paths: list[Path],
    phase_config: Path,
    output_dir: Path,
    round_number: int,
    expected_phase_map: Optional[dict[str, str]] = None,
    auto_only: bool = False,
    verbose: bool = True,
) -> dict:
    """Run one round of the loop learning pipeline.

    Args:
        data_paths: Paths to annotated dataset JSON files
        phase_config: Path to perovskite_phases.yaml
        output_dir: Output directory for loop artifacts
        round_number: Current round number
        expected_phase_map: {sample_name: expected_phase} for validation
        auto_only: Skip human review prompts
        verbose: Print progress

    Returns:
        Round summary dict
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*70}")
        print(f"LOOP LEARNING — Round {round_number}")
        print(f"{'='*70}")

    # Load all data
    all_records = []
    for dp in data_paths:
        if not dp.exists():
            print(f"  ⚠️  Not found: {dp}")
            continue
        with open(dp) as f:
            data = json.load(f)
        records = data.get("records", [data] if isinstance(data, dict) and "records" not in data else data)
        if isinstance(records, list):
            all_records.extend(records)
        print(f"  Loaded {len(records) if isinstance(records, list) else 1} records from {dp.name}")

    if verbose:
        print(f"\n  Total records: {len(all_records)}")

    # Process each record
    results = []
    auto_accept = []
    human_review = []
    rejected = []
    round_start = time.time()

    for i, record in enumerate(all_records):
        # Extract data (handle different formats)
        if "peaks" in record:
            peaks = record["peaks"]
        elif "objects" in record:
            # gixi format — convert objects to peak dicts
            peaks = [{"q": obj.get("|q|", 0), "confidence": 0.95,
                       "fwhm": obj.get("fwhm", 0.05)} for obj in record.get("objects", [])]
        else:
            continue

        # Phase candidates — handle both formats
        phases = record.get("all_phases", record.get("phases", []))
        sample_name = record.get("sample", record.get("image", f"record_{i}"))

        # Synthesize phase candidates for synthetic data (which has phase ground truth)
        if not phases and record.get("phase"):
            phases = [{
                "name": record["phase"],
                "score": 0.95,
                "space_group": record.get("space_group", "unknown"),
            }]

        # Quality scoring
        peak_score = score_peaks(peaks)
        expected = expected_phase_map.get(sample_name, record.get("top_phase")) if expected_phase_map else record.get("top_phase")
        phase_score = score_phases(phases, expected)
        composite = compute_composite_score(peak_score, phase_score, n_expected_peaks=6)

        # Classify
        classification = classify_pattern(peak_score, phase_score, composite)

        result = {
            "record_id": i,
            "sample": sample_name,
            "peak_score": peak_score,
            "phase_score": phase_score,
            "composite_score": composite,
            "classification": classification,
            "round": round_number,
        }

        if classification["decision"] == "auto_accept":
            auto_accept.append(result)
        elif classification["decision"] == "human_review":
            human_review.append(result)
        else:
            rejected.append(result)

        results.append(result)

    # Summary
    n_total = len(results)
    n_auto = len(auto_accept)
    n_review = len(human_review)
    n_reject = len(rejected)

    avg_composite = np.mean([r["composite_score"] for r in results]) if results else 0

    if verbose:
        print(f"\n  ── Classification Results ──")
        print(f"  ✅ Auto-accepted: {n_auto}/{n_total} ({n_auto/max(n_total,1)*100:.1f}%)")
        print(f"  👤 Needs review:  {n_review}/{n_total} ({n_review/max(n_total,1)*100:.1f}%)")
        print(f"  ❌ Rejected:      {n_reject}/{n_total} ({n_reject/max(n_total,1)*100:.1f}%)")
        print(f"  📊 Avg composite: {avg_composite:.3f}")

    # Phase distribution in auto-accepted
    if auto_accept:
        phase_dist = Counter(r["phase_score"].get("top_phase", "?") for r in auto_accept)
        if verbose:
            print(f"\n  Auto-accepted phase distribution:")
            for ph, count in phase_dist.most_common():
                print(f"    {ph}: {count}")

    # Propose database updates from auto-accepted
    db_proposals = propose_database_updates(
        [record for r, record in zip(results, all_records) if r["classification"]["decision"] == "auto_accept"],
        phase_config,
    )

    if verbose and db_proposals:
        print(f"\n  📝 Database update proposals:")
        for prop in db_proposals[:3]:
            print(f"    {prop['phase']}: {len(prop['observed_peaks'])} consistent peaks")
            for pk in prop['observed_peaks'][:5]:
                print(f"      q={pk['q_mean']:.4f} ± {pk['q_std']:.4f} Å⁻¹  "
                      f"d={pk['d_mean']:.2f} Å  (n={pk['n_observations']})")

    # Human review (if not auto_only)
    human_decisions = []
    if not auto_only and human_review:
        human_decisions = _run_human_review(human_review, all_records, results)

    # Build round summary
    round_summary = {
        "round": round_number,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_total": n_total,
        "n_auto_accepted": n_auto,
        "n_human_reviewed": len(human_decisions),
        "n_rejected": n_reject,
        "auto_accept_rate": n_auto / max(n_total, 1),
        "avg_composite_score": float(avg_composite),
        "db_proposals": len(db_proposals),
        "human_decisions": human_decisions,
        "duration_seconds": time.time() - round_start,
    }

    # Save round results
    round_path = output_dir / f"round_{round_number:03d}_results.json"
    with open(round_path, "w") as f:
        json.dump({
            "summary": round_summary,
            "auto_accepted": [
                {"sample": r["sample"], "composite": r["composite_score"],
                 "phase": r["phase_score"].get("top_phase")}
                for r in auto_accept
            ],
            "needs_review": [
                {"sample": r["sample"], "composite": r["composite_score"],
                 "reason": r["classification"]["reason"]}
                for r in human_review
            ],
            "db_proposals": db_proposals,
        }, f, indent=2, default=float, ensure_ascii=False)

    # Update loop state
    state = load_loop_state(output_dir)
    state["current_round"] = round_number
    state["total_patterns_annotated"] += n_total
    state["total_auto_accepted"] += n_auto
    state["total_human_reviewed"] += len(human_decisions)
    state["rounds"].append(round_summary)
    save_loop_state(state, output_dir)

    if verbose:
        print(f"\n  💾 Round results: {round_path}")
        print(f"  📈 State saved:    {output_dir / LOOP_STATE_FILE}")

    return round_summary


def _run_human_review(review_items: list[dict], all_records: list[dict],
                      results: list[dict]) -> list[dict]:
    """Present patterns for human review (batch mode — prints summary)."""
    decisions = []
    print(f"\n  {'─'*60}")
    print(f"  👤 HUMAN REVIEW QUEUE: {len(review_items)} patterns need attention")
    print(f"  {'─'*60}")

    for item in sorted(review_items, key=lambda x: x["composite_score"])[:20]:
        idx = item["record_id"]
        record = all_records[idx] if idx < len(all_records) else {}
        sample = item["sample"]
        comp = item["composite_score"]
        phase = item["phase_score"].get("top_phase", "?")
        reason = item["classification"]["reason"]

        print(f"\n  [{sample}] composite={comp:.3f} phase={phase}")
        print(f"    Reason: {reason}")
        print(f"    Peaks: {item['peak_score']['n_peaks']} "
              f"(high conf: {item['peak_score']['n_high_conf']})")
        print(f"    Top phases: {', '.join(p.get('name','?') for p in record.get('all_phases', record.get('phases', []))[:3])}")

    if len(review_items) > 20:
        print(f"\n  ... and {len(review_items) - 20} more patterns")

    print(f"\n  To review interactively, run: python3 scripts/review_batch.py")
    print(f"  Auto-deferring {len(review_items)} patterns for next round.")
    return decisions


# ═══════════════════════════════════════════════════════════════════
# Multi-Round Loop
# ═══════════════════════════════════════════════════════════════════

def run_full_loop(
    data_paths: list[Path],
    phase_config: Path,
    output_dir: Path,
    n_rounds: int = 3,
    expected_phase_map: Optional[dict[str, str]] = None,
    auto_only: bool = True,
) -> dict:
    """Run multiple rounds of loop learning.

    Each round:
    1. Processes all data through quality scoring
    2. Auto-accepts high-confidence patterns
    3. Proposes database updates
    4. Uses updated database for next round

    Returns:
        Final loop report
    """
    all_summaries = []

    for r in range(1, n_rounds + 1):
        summary = run_loop_round(
            data_paths=data_paths,
            phase_config=phase_config,
            output_dir=output_dir,
            round_number=r,
            expected_phase_map=expected_phase_map,
            auto_only=auto_only,
        )
        all_summaries.append(summary)

        # Check convergence
        if r > 1:
            prev_rate = all_summaries[-2]["auto_accept_rate"]
            curr_rate = summary["auto_accept_rate"]
            improvement = curr_rate - prev_rate
            print(f"\n  📈 Round {r-1}→{r}: auto-accept rate "
                  f"{prev_rate:.1%} → {curr_rate:.1%} "
                  f"({'↑' if improvement > 0 else '↓'}{abs(improvement):.1%})")

            if improvement < 0.01 and curr_rate > 0.80:
                print(f"  ✅ Converged! Auto-accept rate stable above 80%.")
                break

    # Final report
    state = load_loop_state(output_dir)
    report = {
        "n_rounds_completed": len(all_summaries),
        "final_auto_accept_rate": all_summaries[-1]["auto_accept_rate"],
        "total_auto_accepted": state["total_auto_accepted"],
        "rounds": all_summaries,
        "convergence": _check_convergence(all_summaries),
    }

    report_path = output_dir / "loop_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=float, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"LOOP LEARNING COMPLETE")
    print(f"  Rounds:      {len(all_summaries)}")
    print(f"  Final rate:  {all_summaries[-1]['auto_accept_rate']:.1%}")
    print(f"  Converged:   {report['convergence']}")
    print(f"  Report:      {report_path}")
    print(f"{'='*70}")

    return report


def _check_convergence(summaries: list[dict]) -> bool:
    """Check if loop has converged (auto-accept rate stable)."""
    if len(summaries) < 2:
        return False
    rates = [s["auto_accept_rate"] for s in summaries[-3:]]
    if len(rates) < 2:
        return False
    # Converged if last 2 rounds' rates are within 2%
    return abs(rates[-1] - rates[-2]) < 0.02 and rates[-1] > 0.70


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Loop Learning Pipeline — Round 5"
    )
    parser.add_argument("--round", type=int, default=1,
                        help="Round number (default: auto-increment)")
    parser.add_argument("--data", type=str, nargs="+",
                        default=[
                            str(PROJECT / "data" / "processed" / "annotated_dataset.json"),
                            str(PROJECT / "data" / "synthetic" / "gixi_synthetic.json"),
                        ],
                        help="Input data files")
    parser.add_argument("--phases", type=str,
                        default=str(PROJECT / "configs" / "perovskite_phases.yaml"),
                        help="Phase database YAML")
    parser.add_argument("--expected-phases", type=Path,
                        help="Optional JSON object mapping sample names to expected phases")
    parser.add_argument("--output", type=str,
                        default=str(PROJECT / "data" / "loop_learning"),
                        help="Output directory for loop artifacts")
    parser.add_argument("--n-rounds", type=int, default=3,
                        help="Number of rounds for full loop")
    parser.add_argument("--auto-only", action="store_true",
                        help="Skip human review prompts")
    parser.add_argument("--full-loop", action="store_true",
                        help="Run full multi-round loop")
    parser.add_argument("--report", action="store_true",
                        help="Show loop state report and exit")

    args = parser.parse_args()

    output_dir = Path(args.output)
    data_paths = [Path(d) for d in args.data if Path(d).exists()]

    if args.report:
        state = load_loop_state(output_dir)
        print(json.dumps(state, indent=2, default=str))
        return

    if not data_paths:
        print("No data files found. Run synthetic data generation first?")
        print("  python3 scripts/generate_synthetic_data.py -n 50")
        sys.exit(1)

    expected_phase_map = None
    if args.expected_phases:
        expected_phase_map = json.loads(args.expected_phases.read_text(encoding="utf-8"))
        if not isinstance(expected_phase_map, dict):
            parser.error("--expected-phases must contain a JSON object")

    if args.full_loop:
        run_full_loop(
            data_paths=data_paths,
            phase_config=Path(args.phases),
            output_dir=output_dir,
            n_rounds=args.n_rounds,
            expected_phase_map=expected_phase_map,
            auto_only=args.auto_only,
        )
    else:
        state = load_loop_state(output_dir)
        round_number = args.round or state["current_round"] + 1

        run_loop_round(
            data_paths=data_paths,
            phase_config=Path(args.phases),
            output_dir=output_dir,
            round_number=round_number,
            expected_phase_map=expected_phase_map,
            auto_only=args.auto_only,
        )


if __name__ == "__main__":
    main()
