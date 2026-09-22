"""
Physics-Constrained Peak Filters — Three-Rule Voting.

Rule A: SNR check — peak must exceed noise floor
Rule B: Shape factor — left-rise/right-fall topology
Rule C: Bragg consistency — must match known (hkl) from phase database

A peak is accepted only if ≥2 of 3 rules vote YES.
Ref: Multi-Rule Adaptive Threshold Screening (Complex & Intelligent Systems, 2024)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import yaml


# ═══════════════════════════════════════════════════════════════════
# Rule A: SNR Check
# ═══════════════════════════════════════════════════════════════════

def vote_snr(peak_intensity: float, noise_std: float,
             min_snr: float = 2.0) -> tuple[bool, float]:
    """Rule A: Is the peak above noise floor?

    Returns (vote, confidence) where confidence = min(snr/10, 1.0).
    """
    snr = peak_intensity / max(noise_std, 1e-10)
    confidence = min(snr / 10.0, 1.0)
    return snr >= min_snr, confidence


# ═══════════════════════════════════════════════════════════════════
# Rule B: Peak Shape Factor (Left-Rise / Right-Fall)
# ═══════════════════════════════════════════════════════════════════

def vote_shape(q: np.ndarray, intensity: np.ndarray,
               peak_idx: int, window: int = 5,
               min_asymmetry: float = 0.1) -> tuple[bool, float]:
    """Rule B: Does the candidate have peak-like topology?

    Checks that intensity increases to the left of the peak and decreases
    to the right — the defining feature of a Bragg peak vs. a noise spike.

    shape_factor = mean(slope_left) - mean(slope_right)
    > 0: peak-like (left rising, right falling)
    ≈ 0: flat noise
    < 0: valley (dip)

    Returns (vote, shape_factor_normalized).
    """
    n = len(intensity)
    left_start = max(0, peak_idx - window)
    right_end = min(n, peak_idx + window + 1)

    if peak_idx - left_start < 2 or right_end - peak_idx < 2:
        return False, 0.0  # Too close to edge

    # Left side: should rise toward peak
    left_x = q[left_start:peak_idx + 1]
    left_y = intensity[left_start:peak_idx + 1]
    if len(left_y) >= 2:
        left_slope = (left_y[-1] - left_y[0]) / max(len(left_y) - 1, 1)
    else:
        left_slope = 0.0

    # Right side: should fall away from peak
    right_x = q[peak_idx:right_end]
    right_y = intensity[peak_idx:right_end]
    if len(right_y) >= 2:
        right_slope = (right_y[-1] - right_y[0]) / max(len(right_y) - 1, 1)
    else:
        right_slope = 0.0

    # Shape factor: positive = peak-like
    shape_factor = left_slope - right_slope  # left rising, right falling → positive

    # Normalize by peak intensity
    peak_val = intensity[peak_idx]
    if peak_val > 0:
        shape_factor_norm = shape_factor / peak_val
    else:
        shape_factor_norm = 0.0

    is_peak_like = shape_factor_norm > min_asymmetry
    return is_peak_like, float(shape_factor_norm)


# ═══════════════════════════════════════════════════════════════════
# Rule C: Bragg Consistency (Physics Constraint)
# ═══════════════════════════════════════════════════════════════════

class BraggFilter:
    """Filter peaks against known perovskite reflection database.

    Loads perovskite_phases.yaml and builds a lookup of allowed q-positions.
    A peak is Bragg-consistent if its q matches a known (hkl) within tolerance.
    """

    def __init__(self, phases_yaml: Optional[str | Path] = None,
                 tolerance_q: float = 0.03):
        if phases_yaml is None:
            phases_yaml = Path(__file__).resolve().parent.parent / "data" / "perovskite_phases.yaml"

        self.tolerance_q = tolerance_q
        self.reflections: list[dict] = []  # [{phase, hkl, q, d, intensity}]
        self._q_array: np.ndarray = np.array([])
        self._phase_ratios: dict[str, np.ndarray] = {}  # phase_name → q/q0 ratios
        self._load_phases(phases_yaml)

    def _load_phases(self, path: str | Path):
        """Load allowed reflections from phase database."""
        with open(path) as f:
            config = yaml.safe_load(f)

        phases = config.get("phases", [])
        for phase in phases:
            phase_name = phase.get("name", "unknown")
            formula = phase.get("formula", "")
            space_group = phase.get("space_group", "")

            # Load from q_values (preferred) or d_spacings
            q_entries = phase.get("q_values", [])
            if q_entries:
                for entry in q_entries:
                    if len(entry) >= 2:
                        hkl, q_val = entry[0], entry[1]
                        self.reflections.append({
                            "phase": phase_name,
                            "formula": formula,
                            "space_group": space_group,
                            "hkl": str(hkl),
                            "q": float(q_val),
                            "d": 2 * np.pi / float(q_val) if float(q_val) > 0 else 0,
                            "intensity": float(entry[2]) if len(entry) >= 3 else 1.0,
                        })

            # Also from d_spacings
            d_entries = phase.get("d_spacings", [])
            if d_entries and not q_entries:  # Only if no q_values
                for entry in d_entries:
                    if len(entry) >= 2:
                        hkl, d_val = entry[0], entry[1]
                        q_val = 2 * np.pi / float(d_val) if float(d_val) > 0 else 0
                        self.reflections.append({
                            "phase": phase_name,
                            "formula": formula,
                            "space_group": space_group,
                            "hkl": str(hkl),
                            "q": float(q_val),
                            "d": float(d_val),
                            "intensity": float(entry[2]) if len(entry) >= 3 else 1.0,
                        })

        # Sort by q for fast lookup
        self.reflections.sort(key=lambda r: r["q"])
        self._q_array = np.array([r["q"] for r in self.reflections])

        # Pre-compute q-ratios for each phase (wavelength-independent matching)
        phase_qs: dict[str, list[float]] = {}
        for ref in self.reflections:
            phase_qs.setdefault(ref["phase"], []).append(ref["q"])
        for phase_name, qs in phase_qs.items():
            qs_sorted = np.sort(qs)
            if len(qs_sorted) >= 2 and qs_sorted[0] > 0:
                self._phase_ratios[phase_name] = qs_sorted / qs_sorted[0]

    def vote_ratio(self, detected_qs: list[float], ratio_tolerance: float = 0.05
                    ) -> tuple[bool, float, Optional[dict]]:
        """Wavelength-independent Bragg check using q-ratios.

        Compares detected peak spacing ratios q_i/q_0 against known
        phase ratio patterns. This works even when the absolute wavelength
        calibration is off, because ratios cancel out λ.

        Returns (vote, confidence, best_match_dict).
        """
        if len(detected_qs) < 2 or not self._phase_ratios:
            return False, 0.0, None

        qs = np.sort(detected_qs)
        if qs[0] <= 0:
            return False, 0.0, None
        observed_ratios = qs / qs[0]

        best_phase = None
        best_score = 0.0

        for phase_name, ref_ratios in self._phase_ratios.items():
            # Score: how many observed ratios match reference ratios?
            matches = 0
            for obs_r in observed_ratios:
                closest_idx = np.argmin(np.abs(ref_ratios - obs_r))
                if abs(ref_ratios[closest_idx] - obs_r) < ratio_tolerance:
                    matches += 1

            score = matches / len(ref_ratios)
            if score > best_score:
                best_score = score
                best_phase = phase_name

        if best_phase and best_score > 0.3:  # At least 30% of peaks match
            return True, float(best_score), {
                "phase": best_phase,
                "method": "ratio",
                "ratio_score": float(best_score),
            }

        return False, 0.0, None

    def vote(self, q_peak: float, tolerance: Optional[float] = None) -> tuple[bool, float, Optional[dict]]:
        """Rule C: Does the peak match a known Bragg reflection?

        Args:
            q_peak: detected peak position in Å⁻¹
            tolerance: override tolerance_q

        Returns:
            (vote, confidence, matched_reflection_or_None)
        """
        tol = tolerance if tolerance is not None else self.tolerance_q

        if len(self._q_array) == 0:
            return False, 0.0, None

        # Find closest match
        idx = np.argmin(np.abs(self._q_array - q_peak))
        delta_q = abs(self._q_array[idx] - q_peak)

        if delta_q < tol:
            ref = self.reflections[idx]
            # Confidence: closer match → higher confidence
            confidence = max(0.0, 1.0 - delta_q / tol)
            return True, float(confidence), ref
        else:
            return False, 0.0, None


# ═══════════════════════════════════════════════════════════════════
# Three-Rule Voting Engine
# ═══════════════════════════════════════════════════════════════════

def three_rule_vote(
    peaks: list[dict],
    q: np.ndarray,
    intensity: np.ndarray,
    noise_std: float,
    bragg_filter: BraggFilter,
    min_snr: float = 2.0,
    shape_window: int = 5,
    shape_min_asymmetry: float = 0.05,
    bragg_tolerance: float = 0.03,
    ratio_tolerance: float = 0.05,
) -> list[dict]:
    """Apply three-rule voting to filter peaks.

    Each rule votes YES/NO. Peak accepted only if ≥2 rules vote YES.

    Rule C uses TWO strategies:
      C1: Absolute q-matching (per-peak, needs correct λ)
      C2: Ratio matching (batch, wavelength-independent)
    A peak gets Rule C credit if EITHER C1 or C2 passes.

    Args:
        peaks: list of detected peaks (from detect_peaks_1d)
        q: q-vector (Å⁻¹)
        intensity: intensity array
        noise_std: noise standard deviation
        bragg_filter: BraggFilter instance
        min_snr: SNR threshold for Rule A
        shape_window: window size for Rule B
        shape_min_asymmetry: min asymmetry for Rule B
        bragg_tolerance: q tolerance for Rule C1 (absolute)
        ratio_tolerance: ratio tolerance for Rule C2 (wavelength-independent)

    Returns:
        peaks with added fields: vote_a, vote_b, vote_c, votes_passed,
        bragg_match, filtered (True if accepted)
    """
    # Batch ratio check (C2): run once for all peaks
    all_qs = [p.get("q_total", p.get("q", 0)) for p in peaks]
    ratio_ok, ratio_conf, ratio_match = bragg_filter.vote_ratio(all_qs, ratio_tolerance)

    filtered = []

    for peak in peaks:
        q_val = peak.get("q_total", peak.get("q", 0))
        I_val = peak.get("intensity", 0)

        # Find peak index in q array
        peak_idx = np.argmin(np.abs(q - q_val))

        # Rule A: SNR
        vote_a, conf_a = vote_snr(I_val, noise_std, min_snr)

        # Rule B: Shape
        vote_b, conf_b = vote_shape(q, intensity, peak_idx,
                                     window=shape_window,
                                     min_asymmetry=shape_min_asymmetry)

        # Rule C: Bragg consistency — C1 (absolute) OR C2 (ratio)
        vote_c1, conf_c1, bragg_match_c1 = bragg_filter.vote(q_val, bragg_tolerance)
        vote_c = vote_c1 or ratio_ok
        conf_c = max(conf_c1, ratio_conf) if vote_c else 0.0

        # Build bragg match info, preferring absolute match
        bragg_match = bragg_match_c1
        if bragg_match is None and ratio_ok and ratio_match:
            bragg_match = ratio_match

        votes = sum([vote_a, vote_b, vote_c])
        accepted = votes >= 2

        peak_out = dict(peak)
        peak_out["vote_a"] = bool(vote_a)
        peak_out["vote_b"] = bool(vote_b)
        peak_out["vote_c"] = bool(vote_c)
        peak_out["vote_c1_abs"] = bool(vote_c1)
        peak_out["vote_c2_ratio"] = bool(ratio_ok)
        peak_out["votes_passed"] = votes
        peak_out["voting_confidence"] = (conf_a + conf_b + conf_c) / 3.0
        peak_out["filtered"] = accepted
        if bragg_match:
            peak_out["bragg_match"] = {
                "phase": bragg_match.get("phase", "unknown"),
                "method": bragg_match.get("method", "absolute"),
                "q_expected": bragg_match.get("q", 0) if "q" in bragg_match else 0,
                "delta_q": abs(q_val - bragg_match.get("q", q_val)) if "q" in bragg_match else 0,
            }

        filtered.append(peak_out)

    return filtered


def voting_summary(filtered_peaks: list[dict]) -> dict:
    """Summarize voting results."""
    n_total = len(filtered_peaks)
    n_accepted = sum(1 for p in filtered_peaks if p["filtered"])
    n_rule_a = sum(1 for p in filtered_peaks if p["vote_a"])
    n_rule_b = sum(1 for p in filtered_peaks if p["vote_b"])
    n_rule_c = sum(1 for p in filtered_peaks if p["vote_c"])
    n_bragg_matched = sum(1 for p in filtered_peaks if p.get("bragg_match"))

    return {
        "n_total": n_total,
        "n_accepted": n_accepted,
        "acceptance_rate": n_accepted / max(n_total, 1),
        "rule_a_passes": n_rule_a,
        "rule_b_passes": n_rule_b,
        "rule_c_passes": n_rule_c,
        "bragg_matched": n_bragg_matched,
        "vote_distribution": _vote_distribution(filtered_peaks),
    }


def _vote_distribution(peaks: list[dict]) -> dict[str, int]:
    """Count how many peaks got 0, 1, 2, or 3 votes."""
    counts = {"0_votes": 0, "1_vote": 0, "2_votes": 0, "3_votes": 0}
    for p in peaks:
        v = p.get("votes_passed", 0)
        if v == 0:
            counts["0_votes"] += 1
        elif v == 1:
            counts["1_vote"] += 1
        elif v == 2:
            counts["2_votes"] += 1
        elif v >= 3:
            counts["3_votes"] += 1
    return counts
