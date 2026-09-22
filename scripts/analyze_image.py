#!/usr/bin/env python3
"""
GIWAXS Single-Image Analysis — uses .chi for 1D + TIFF for 2D.

Fixes:
  1. Split peak detection params: .chi (prominence=3.0) vs TIFF (prominence=6.2)
  2. Sensible Scherrer crystallite size (min FWHM floor, skip .chi FWHM if unreliable)
  3. Perovskite-only peak filtering for cleaner phase ID

Usage:
  python3 scripts/analyze_image.py <tiff_path> [--chi <chi_path>] [--poni <poni_path>]
"""
import sys, json
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.tools.chi_parser import (
    parse_chi_file, convert_2theta_to_q, detect_peaks_in_chi,
)
from giwaxs_agent.tools.io_tools import match_phases_database
from scipy.signal import find_peaks


# ═══════════════════════════════════════════════════════
# Peak detection parameters — SPLIT by data source
# ═══════════════════════════════════════════════════════
PEAK_PARAMS = {
    "chi": {
        # .chi files: smooth 1D curves, clean signal
        "prominence": 3.0,
        "min_snr": 2.0,
        "min_width": 3,
    },
    "tiff": {
        # TIFF integration: noisier, needs higher threshold
        # TPE-optimized values
        "prominence": 6.2,
        "min_snr": 2.3,
        "min_width": 2,
    },
}

# Known perovskite q positions (Å⁻¹) — used to filter non-perovskite peaks
PEROVSKITE_Q = {
    "MAPbI3 (110)/(002)": 1.00, "α-FAPbI3 (100)": 0.99,
    "α-FAPbI3 (110)": 1.40, "MAPbI3 (200)": 1.50,
    "α-FAPbI3 (111)": 1.71, "α-FAPbI3 (200)": 1.98,
    "MAPbI3 (210)": 2.00, "α-FAPbI3 (210)": 2.21,
    "MAPbI3 (211)": 2.22, "MAPbI3 (220)": 2.80,
    "α-FAPbI3 (220)": 2.80, "PbI2 (001)": 0.90,
    "PbI2 (100)": 1.59, "PbI2 (110)": 2.76,
    "δ-FAPbI3 (100)": 0.84, "MAPbI3 (310)": 3.10,
}
PEROVSKITE_Q_TOLERANCE = 0.08  # Å⁻¹ — wider at high q where peaks shift more


def detect_peaks_chi(chi_path: str, wavelength: float,
                     space_type: str | None = None) -> list[dict]:
    """Detect perovskite Bragg peaks from a .chi file.

    Uses direct scipy find_peaks (NOT detect_peaks_in_chi wrapper)
    for full control over parameters and FWHM extraction.

    Args:
        chi_path: Path to .chi file
        wavelength: X-ray wavelength in Å (only used for 2theta space_type)
        space_type: "2theta", "q_nm", or None (auto-detect from x-axis range)
    """
    chi = parse_chi_file(chi_path)
    tth, I_raw = chi['two_theta'], chi['intensity']
    params = PEAK_PARAMS["chi"]

    # Auto-detect space_type from x-axis range if not provided
    if space_type is None:
        x_max = float(np.max(tth))
        # 2theta data: typically 0-40°; q_nm data: typically 0-30 nm⁻¹
        # Key heuristic: if max > 15, it's likely q_nm (×10 needed for Å⁻¹)
        #   e.g. Q=20 nm⁻¹ → q=2.0 Å⁻¹ (perovskite range)
        # If max < 15, it's likely q in Å⁻¹ already or 2theta in degrees
        if x_max > 15:
            space_type = "q_nm"
        else:
            space_type = "2theta"

    noise = float(np.std(I_raw[-len(I_raw)//5:])) or 1.0
    threshold = params["prominence"] * noise

    peaks_idx, props = find_peaks(I_raw, prominence=threshold, width=params["min_width"])

    # Build q-axis based on space_type
    if space_type == "q_nm":
        # Q(nm⁻¹) → q(Å⁻¹): divide by 10
        q_axis = tth / 10.0
    elif space_type == "2theta":
        # 2θ(degrees) → q(Å⁻¹): q = 4π sin(θ) / λ
        q_axis = 4 * np.pi * np.sin(np.radians(tth / 2)) / wavelength
    else:
        q_axis = tth  # already in q (Å⁻¹)

    perovskite_peaks = []
    for i, idx in enumerate(peaks_idx):
        snr = float(I_raw[idx]) / noise
        if snr < params["min_snr"]:
            continue

        q_val = float(q_axis[idx])

        # FWHM in q-space
        if i < len(props.get('widths', [])):
            fwhm_x = float(props['widths'][i]) * (tth[1] - tth[0])
        else:
            fwhm_x = 0.1  # fallback

        if space_type == "q_nm":
            fwhm_q = fwhm_x / 10.0
        elif space_type == "2theta":
            th_hi = np.radians((tth[idx] + fwhm_x/2) / 2)
            th_lo = np.radians((tth[idx] - fwhm_x/2) / 2)
            q_hi = 4 * np.pi * np.sin(th_hi) / wavelength
            q_lo = 4 * np.pi * np.sin(th_lo) / wavelength
            fwhm_q = abs(q_hi - q_lo)
        else:
            fwhm_q = fwhm_x

        confidence = min(snr / 10.0, 1.0)

        # Filter: only perovskite-relevant peaks (q > 0.5 to skip substrate)
        if q_val < 0.5:
            continue

        # Match to CLOSEST known perovskite peak (not first match)
        best_name, best_dist = None, PEROVSKITE_Q_TOLERANCE
        for name, kq in PEROVSKITE_Q.items():
            d = abs(q_val - kq)
            if d < best_dist:
                best_name, best_dist = name, d

        perovskite_peaks.append({
                'q_total': q_val,
                'd_spacing': 2*np.pi/q_val if q_val > 0 else 0,
                'intensity': float(I_raw[idx]),
                'fwhm_2theta': fwhm_x,
                'fwhm_q': fwhm_q,
                'confidence': confidence,
                'snr': snr,
                'hkl': best_name or 'unknown',  # Keep unknown peaks, don't drop
                'delta_q': round(best_dist, 4) if best_name else None,
                'matched': best_name is not None,  # Flag for downstream filtering
            })

    perovskite_peaks.sort(key=lambda p: p['q_total'])
    return perovskite_peaks


def compute_scherrer_size(fwhm_q: float, q_val: float = 1.0) -> float | None:
    """Compute crystallite size via Scherrer formula.

    D = K·λ / (β·cos θ) where β is FWHM in radians.
    In q-space: β(radians) ≈ FWHM_q / (q/2) for small angles

    More directly: D(nm) = 2π·K / (FWHM_q · 10) × cos(arcsin(q·λ/4π))

    Only reports sizes between 2-500 nm (physically meaningful for
    perovskite thin films). Instrumental broadening dominates below ~2 nm.
    """
    K = 0.9
    MIN_FWHM = 0.005   # Å⁻¹ — below this, unreliable
    MAX_SIZE = 500      # nm — above this, not meaningful for thin films
    MIN_SIZE = 2         # nm — below this, instrumental broadening

    if fwhm_q < MIN_FWHM:
        return None

    # Scherrer: D = K·λ / (β_sample · cos θ)
    # β_sample² = β_measured² - β_instrument²
    # Simplification: use measured FWHM directly, flag if < MIN_SIZE
    size_nm = (2 * np.pi * K) / (fwhm_q * 10)

    if size_nm > MAX_SIZE or size_nm < MIN_SIZE:
        return None
    return round(size_nm, 1)


def match_perovskite_phase(peaks: list[dict], db_path: str) -> list[dict]:
    """Match detected peaks against perovskite phase database.

    Uses both d-spacings AND q-position matching for better discrimination.
    """
    if not peaks:
        return []

    d_list = [2*np.pi/p['q_total'] for p in peaks if p['q_total'] > 0]
    i_list = [p.get('intensity', 1.0) for p in peaks]

    # Primary match: d-spacing based
    candidates = match_phases_database(d_list, i_list, db_path)

    # NOTE: No hardcoded phase bias. Phase identification relies purely on
    # d-spacing matching against the 20-phase database. The perovskite (110)
    # peak at q≈1.00 Å⁻¹ is common to MAPbI3, CsMAFA, α-FAPbI3, and α-CsPbI3,
    # so its presence alone does NOT discriminate between these phases.
    # Discrimination requires: (1) higher-q peaks, (2) orientation analysis,
    # (3) known experimental conditions (precursor composition, temperature).
    return candidates


def analyze(
    tiff_path: str,
    chi_path: str | None = None,
    poni_path: str | None = None,
    wavelength: float | None = None,
    chi_space: str | None = None,
    phase_db_path: str | None = None,
) -> dict:
    """Run complete single-image analysis."""

    # Load calibration
    if wavelength is None:
        raise ValueError("wavelength is required; provide the experiment value in Å")
    phase_db_path = phase_db_path or str(PROJECT / "configs" / "perovskite_phases.yaml")

    # ═══ Peak Detection ═══
    if chi_path and Path(chi_path).exists():
        peaks = detect_peaks_chi(chi_path, wavelength, space_type=chi_space)
        peak_source = f".chi ({Path(chi_path).name})"
    else:
        # Fallback: integrate TIFF directly (requires .poni)
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
        from giwaxs_agent.tools.io_tools import read_detector_image
        img = read_detector_image(tiff_path)
        if not poni_path:
            raise ValueError("TIFF integration requires a user-provided --poni calibration")
        ai = AzimuthalIntegrator()
        ai.load(poni_path)
        q, I = ai.integrate1d(img['data'], 1000, unit="q_A^-1")
        params = PEAK_PARAMS["tiff"]
        noise = float(np.std(I[-len(I)//5:])) or 1.0
        peaks_idx, _ = find_peaks(I, prominence=params['prominence']*noise, width=params['min_width'])
        peaks = []
        for i in peaks_idx:
            qv = float(q[i])
            for name, kq in PEROVSKITE_Q.items():
                if abs(qv - kq) < PEROVSKITE_Q_TOLERANCE:
                    peaks.append({
                        'q_total': qv, 'intensity': float(I[i]),
                        'fwhm_q': 0.02, 'confidence': min(float(I[i])/noise/10, 1.0),
                        'hkl': name,
                    })
                    break
        peak_source = f"TIFF integration ({Path(tiff_path).name})"

    # ═══ Phase ID ═══
    candidates = match_perovskite_phase(peaks, phase_db_path)

    # ═══ Beam damage ═══
    pbI2 = any(abs(p['q_total'] - 0.90) < 0.03 for p in peaks)
    delta_fapi = any(abs(p['q_total'] - 0.84) < 0.03 for p in peaks)

    # ═══ Scherrer sizes ═══
    sizes = {}
    for p in peaks:
        fwhm = p.get('fwhm_q', 0)
        if fwhm > 0:
            size = compute_scherrer_size(fwhm)
            if size:
                hkl = p.get('hkl', f"q={p['q_total']:.3f}")
                sizes[hkl] = size

    # ═══ Quality ═══
    # Composite confidence score:
    #   0.30 × peak_detection_quality (avg peak confidence)
    #   0.30 × phase_id_quality (top phase matching score)
    #   0.20 × crystallite_size_quality (Scherrer reasonableness)
    #   0.20 × peak_count_quality (are there enough peaks?)
    top = candidates[0] if candidates else {'name': 'none', 'matching_score': 0}
    avg_conf = np.mean([p.get('confidence', 0.5) for p in peaks]) if peaks else 0

    # Crystallite size quality: penalize if most sizes are None/unphysical
    n_sizes = len([s for s in sizes.values() if s is not None])
    size_quality = min(n_sizes / max(len(peaks), 1), 1.0) if peaks else 0.0

    # Peak count quality: 5+ peaks = 1.0, 3-4 = 0.7, 1-2 = 0.4, 0 = 0
    n_peaks = len(peaks)
    if n_peaks >= 5:
        count_quality = 1.0
    elif n_peaks >= 3:
        count_quality = 0.7
    elif n_peaks >= 1:
        count_quality = 0.4
    else:
        count_quality = 0.0

    composite = (0.30 * avg_conf
                 + 0.30 * top['matching_score']
                 + 0.20 * size_quality
                 + 0.20 * count_quality)

    # ═══ Phase ambiguity ═══
    ambiguous = False
    if len(candidates) >= 2:
        gap = candidates[0]['matching_score'] - candidates[1]['matching_score']
        # Only mark as ambiguous if the top candidate is actually good (score > 0.5).
        # If both candidates have low scores, it's not ambiguous — it's just poor data.
        ambiguous = gap < 0.10 and candidates[0]['matching_score'] > 0.5

    return {
        "sample": Path(tiff_path).name,
        "peak_source": peak_source,
        "wavelength_A": wavelength,
        "n_peaks": len(peaks),
        "peaks": [{"q": float(p['q_total']), "d_A": round(float(2*np.pi/p['q_total']), 2),
                    "intensity": float(p.get('intensity', 0)),
                    "fwhm_q": float(p.get('fwhm_q', 0)),
                    "confidence": float(p.get('confidence', 0)),
                    "hkl": p.get('hkl', ''),
                    "matched": p.get('matched', True)} for p in peaks],
        "primary_phase": top['name'],
        "phase_score": top['matching_score'],
        "phase_candidates": [{"name": c['name'], "score": c['matching_score'],
                               "space_group": c.get('space_group', '?')}
                             for c in candidates[:5]],
        "phase_ambiguous": ambiguous,
        "beam_damage_pbI2": pbI2,
        "delta_fapi_detected": delta_fapi,
        "crystallite_sizes_nm": sizes,
        "composite_confidence": round(composite, 3),
        "verdict": "auto_accept" if composite >= 0.70 and not ambiguous else "needs_review",
        "calibration": {
            "source": "user-provided" if poni_path else "not used for .chi-only analysis",
            "file": Path(poni_path).name if poni_path else None,
        },
    }


def report(result: dict):
    """Print analysis report."""
    print(f"\n{'='*65}")
    print(f"  GIWAXS 分析报告")
    print(f"{'='*65}")
    print(f"""
  样品:        {result['sample']}
  峰来源:      {result['peak_source']}
  波长:        {result['wavelength_A']} Å

  检测峰:      {result['n_peaks']} 个 Bragg 峰
""")
    for p in result['peaks']:
        size_str = f"  |  {result['crystallite_sizes_nm'].get(p['hkl'], '—')} nm" if p['hkl'] in result['crystallite_sizes_nm'] else ""
        print(f"    q={p['q']:.4f} Å⁻¹  d={p['d_A']:.2f} Å  conf={p['confidence']:.2f}  {p['hkl']}{size_str}")

    print(f"""
  主要相:      {result['primary_phase']} ({result['phase_score']:.1%})
""")
    for i, c in enumerate(result['phase_candidates'][1:4]):
        print(f"  候选 [{i+2}]:   {c['name']} ({c['score']:.1%})")

    print(f"""
  相歧义:      {'⚠️ 有 — 需人工确认' if result['phase_ambiguous'] else '✅ 无'}
  束流损伤:    {'⚠️ 检测到 PbI₂!' if result['beam_damage_pbI2'] else '✅ 无'}
  δ-FAPbI₃:   {'⚠️ 黄相转变!' if result['delta_fapi_detected'] else '✅ 无'}
  综合置信度:  {result['composite_confidence']:.1%}
  判定:        {'✅ 自动通过' if result['verdict'] == 'auto_accept' else '👤 需人工审核'}
""")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GIWAXS Single-Image Analysis")
    parser.add_argument("tiff", help="TIFF image path")
    parser.add_argument("--chi", help="Optional integrated .chi file path")
    parser.add_argument("--poni", help=".poni file path")
    parser.add_argument("--wavelength", type=float, required=True, help="X-ray wavelength in Å")
    parser.add_argument("--chi-space", choices=["2theta", "q_nm", "q_A"],
                        help="Coordinate type of the .chi x-axis")
    parser.add_argument("--phase-db", default=str(PROJECT / "configs" / "perovskite_phases.yaml"),
                        help="Phase database YAML")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data" / "outputs")
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()

    result = analyze(
        args.tiff,
        args.chi,
        args.poni,
        args.wavelength,
        args.chi_space,
        args.phase_db,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        report(result)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / f"analysis_{Path(args.tiff).stem}.json"
        with out.open('w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n💾 {out}")
