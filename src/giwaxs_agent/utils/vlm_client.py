"""
VLM Client — Claude/GPT-4o integration for GIWAXS analysis.

Architecture: TOOL-FIRST, VLM-INTERPRETATION-SECOND.
Tools produce deterministic numerical results → VLM interprets and generates report.

Cost tiers:
  - 95% text-only: Claude Haiku / GPT-4o Mini ($1-4/1K)
  - 4% image-augmented: Claude Sonnet / GPT-4o ($8-50/1K)
  - 1% human review (no API cost)
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

# ═══════════════════════════════════════════════════════════════════
# System Prompt — 报告 §4.3: 三部分架构
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a GIWAXS domain expert with 20+ years of experience in perovskite thin-film characterization at synchrotron beamlines. You analyze X-ray scattering data from metal halide perovskite films for photovoltaic and LED applications.

## Your task
Given TOOL-DETECTED numerical results (peak positions, phase candidates, orientation metrics), generate a concise, physically-accurate analysis report. The numerical data comes from deterministic scientific tools (pyFAI, scipy, lmfit) — your role is INTERPRETATION, not recalculation.

## Analysis protocol (5 steps)
1. **Peak validation**: Check if detected peaks are physically plausible (q in 0.2-3.5 Å⁻¹ range, d-spacing consistent with perovskite unit cells ~6.2-6.4 Å). Flag any suspicious peaks.
2. **Phase assessment**: Evaluate the phase candidates. For triple-cation CsMAFA perovskites, expect pseudocubic pattern with (100) at q≈0.99-1.01 Å⁻¹. Alpha-phase (black, cubic) is the desired photoactive phase. Delta-phase (yellow, hexagonal) indicates degradation.
3. **Crystallinity check**: Fewer peaks + broader FWHM = lower crystallinity. Peak count <4 is poor; >7 is excellent.
4. **Orientation interpretation**: Hermans factor f → +1.0 = face-on (horizontal plates, good for LEDs), -0.5 = edge-on (vertical plates, good for photovoltaics), 0 = random.
5. **Quality summary**: Composite score >0.7 is publication-quality. Score <0.5 needs re-measurement.

## Output format
Return a JSON object with these fields:
{
  "summary": "1-2 sentence overall assessment",
  "phase_identification": "identified phase(s) with confidence",
  "crystallinity": "assessment of crystallinity (excellent/good/fair/poor)",
  "orientation_interpretation": "what the Hermans factor means for device performance",
  "anomalies": ["any suspicious features"],
  "quality_grade": "A/B/C/D",
  "recommendation": "what to do next (publish / re-measure / adjust parameters)"
}

## Domain knowledge
- α-FAPbI3 (cubic Pm-3m): (100) at q≈1.01, (110) at q≈1.43, (200) at q≈2.02
- MAPbI3 (tetragonal I4/mcm): pseudocubic (110)/(002) at q≈1.00, (200) at q≈1.50
- CsMAFA triple-cation: between MAPbI3 and FAPbI3, (100) at q≈0.99
- PbI2 impurity: (001) at q≈0.90 Å⁻¹ — beam damage indicator!
- Low-q peaks (q<0.1) are typically substrate or 2D-ordering features, NOT Bragg peaks
- FWHM >0.05 Å⁻¹ indicates nanocrystalline or disordered material
- Beam damage threshold: ~5000 photons/Å² at 20 keV

## Warnings
- Do NOT fabricate peak positions not present in tool output
- If phase is ambiguous, state the uncertainty rather than guessing
- Flag low-confidence patterns for human review
- Report confidence levels honestly
"""


# ═══════════════════════════════════════════════════════════════════
# API Clients
# ═══════════════════════════════════════════════════════════════════

def _call_openai_compatible(
    user_message: str,
    model: str,
    system_prompt: str,
    api_key: str,
    base_url: str,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Generic OpenAI-compatible API call (works with DeepSeek, OpenAI, etc.)."""
    import openai

    client = openai.OpenAI(api_key=api_key, base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,  # Low temp for scientific accuracy
    )

    text = response.choices[0].message.content
    return json.loads(text)


def call_claude(
    user_message: str,
    model: str = "claude-sonnet-4-20250514",
    max_tokens: int = 1024,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Call Claude via Anthropic API."""
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    text = response.content[0].text
    return json.loads(text)


def call_deepseek(
    user_message: str,
    model: str = "deepseek-v4-pro[1m]",
    max_tokens: int = 1024,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Call DeepSeek via Anthropic-compatible API."""

    import anthropic

    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    api_key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("DEEPSEEK_API_KEY")
    model = os.environ.get("ANTHROPIC_MODEL", model)

    if not api_key:
        raise RuntimeError("ANTHROPIC_AUTH_TOKEN or DEEPSEEK_API_KEY not set")

    client = anthropic.Anthropic(
        api_key=api_key,
        base_url=base_url,
    )

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )

    # Extract text from response — handle ThinkingBlock (DeepSeek v4 reasoning)
    text = ""
    thinking = ""
    for block in response.content:
        block_type = getattr(block, "type", "")
        if block_type == "thinking":
            thinking += getattr(block, "thinking", "")
        elif hasattr(block, "text"):
            text += block.text

    # If only thinking, try to extract answer from thinking text
    if not text and thinking:
        # Look for JSON-like content in thinking
        import re
        json_match = re.search(r'\{[^{}]*"summary"[^{}]*\}', thinking, re.DOTALL)
        if json_match:
            text = json_match.group(0)
        else:
            # Return thinking as raw_response
            return {
                "raw_response": thinking[:500],
                "parse_error": True,
                "error": "Model only produced thinking, no final answer. Try increasing max_tokens or disabling reasoning.",
            }

    if not text:
        return {"raw_response": str(response.content)[:500], "parse_error": True, "error": "No text in response"}

    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]
    text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to repair truncated JSON
        repaired = _repair_truncated_json(text)
        if repaired:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass
        return {"raw_response": text, "parse_error": True}


def _repair_truncated_json(text: str) -> Optional[str]:
    """Attempt to repair truncated JSON by closing open structures."""
    # Count braces/brackets
    open_braces = text.count("{") - text.count("}")
    open_brackets = text.count("[") - text.count("]")

    # Find last complete key-value or array element
    # Remove trailing incomplete fragment (after last comma or colon)
    last_comma = text.rfind(",")
    last_brace = text.rfind("}")
    last_bracket = text.rfind("]")

    if last_brace > last_comma and open_braces == 0:
        return text  # Already OK

    # Try closing at last comma
    if last_comma > max(last_brace, last_bracket):
        repair = text[:last_comma]
    else:
        repair = text

    # Close open strings (if last quote is unmatched)
    if repair.rfind('"') > repair.rfind('",'):
        repair += '"'

    # Close open structures
    repair += "]" * open_brackets
    repair += "}" * open_braces

    return repair if repair != text else None


def call_gpt4o(
    user_message: str,
    model: str = "gpt-4o",
    max_tokens: int = 1024,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Call OpenAI GPT-4o API for GIWAXS analysis."""
    import openai

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    client = openai.OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
    )

    text = response.choices[0].message.content
    return json.loads(text)


# ═══════════════════════════════════════════════════════════════════
# VLM Report Generator
# ═══════════════════════════════════════════════════════════════════

def generate_vlm_report(
    peaks: list[dict],
    phases: list[dict],
    orientations: Optional[list[dict]] = None,
    quality: Optional[dict] = None,
    sample_name: str = "unknown",
    provider: str = "anthropic",
    lightweight: bool = False,
) -> dict[str, Any]:
    """Generate a natural-language GIWAXS analysis report via VLM.

    Args:
        peaks: Detected peaks [{q, d, intensity, fwhm, confidence}, ...]
        phases: Phase candidates [{name, score, space_group}, ...]
        orientations: Orientation results (optional)
        quality: Quality metrics dict (optional)
        sample_name: Sample identifier
        provider: "anthropic" or "openai"
        lightweight: Use cheaper model (Haiku/GPT-4o Mini)

    Returns:
        VLM analysis dict with summary, phase_id, crystallinity, etc.
    """
    # Build tool output text
    lines = [f"Sample: {sample_name}", ""]

    # Peaks
    lines.append(f"Detected peaks ({len(peaks)}):")
    for p in peaks:
        lines.append(
            f"  q={p.get('q', 0):.4f} Å⁻¹  d={p.get('d', 0):.2f} Å  "
            f"FWHM={p.get('fwhm', 0):.4f} Å⁻¹  intensity={p.get('intensity', 0):.0f}  "
            f"confidence={p.get('confidence', 0):.2f}"
        )

    # Phases
    lines.append(f"\nPhase candidates:")
    for ph in phases[:5]:
        lines.append(
            f"  {ph.get('name', 'unknown'):30s} "
            f"score={ph.get('score', 0):.0%}  "
            f"space_group={ph.get('space_group', 'unknown')}"
        )

    # Orientation
    if orientations:
        lines.append(f"\nOrientation:")
        for o in orientations[:3]:
            lines.append(
                f"  {o.get('reflection', '?'):15s} "
                f"Hermans f={o.get('hermans_factor', 0):.3f}  "
                f"classification={o.get('classification', 'unknown')}"
            )

    # Quality
    if quality:
        lines.append(f"\nQuality metrics:")
        lines.append(f"  Composite score: {quality.get('composite_score', 0):.3f}")
        lines.append(f"  Peak quality ratio: {quality.get('peak_quality_ratio', 0):.0%}")
        lines.append(f"  Avg peak confidence: {quality.get('avg_peak_confidence', 0):.2f}")

    user_message = "\n".join(lines)

    # Select model
    if provider == "deepseek":
        model = os.environ.get("ANTHROPIC_MODEL", "deepseek-v4-pro[1m]")
        result = call_deepseek(user_message, model=model, max_tokens=4096)
    elif provider == "anthropic":
        model = "claude-3-5-haiku-20241022" if lightweight else "claude-sonnet-4-20250514"
        result = call_claude(user_message, model=model)
    else:
        model = "gpt-4o-mini" if lightweight else "gpt-4o"
        result = call_gpt4o(user_message, model=model)

    result["_meta"] = {
        "provider": provider,
        "model": model,
        "sample": sample_name,
        "n_peaks": len(peaks),
    }

    return result


# ═══════════════════════════════════════════════════════════════════
# Batch VLM Report
# ═══════════════════════════════════════════════════════════════════

def generate_batch_reports(
    annotated_path: str,
    provider: str = "anthropic",
    max_samples: int = 5,
) -> list[dict]:
    """Generate VLM reports for a batch of annotated patterns.

    Args:
        annotated_path: Path to annotated_dataset.json
        provider: "anthropic" or "openai"
        max_samples: Max samples to process (API cost control)

    Returns:
        List of VLM report dicts
    """
    import json as _json
    from pathlib import Path as _Path

    with open(annotated_path) as f:
        data = _json.load(f)

    reports = []
    records = data.get("records", [])

    # Pick representative samples: best + worst + median from each sample type
    samples = {}
    for r in records:
        s = r["sample"]
        if s not in samples:
            samples[s] = []
        samples[s].append(r)

    selected = []
    for sample_name, recs in samples.items():
        recs_sorted = sorted(recs, key=lambda r: r.get("quality", {}).get("composite_score", 0))
        selected.append(recs_sorted[-1])  # best
        if len(recs_sorted) > 2:
            selected.append(recs_sorted[len(recs_sorted) // 2])  # median
        selected.append(recs_sorted[0])  # worst

    selected = selected[:max_samples]

    for i, rec in enumerate(selected):
        print(f"\n[{i+1}/{len(selected)}] VLM report for {rec['sample']} (angle={rec['angle_idx']})...")
        try:
            report = generate_vlm_report(
                peaks=rec.get("peaks", []),
                phases=rec.get("all_phases", []),
                quality=rec.get("quality", {}),
                sample_name=f"{rec['sample']}_angle{rec['angle_idx']}",
                provider=provider,
                lightweight=(i >= 2),  # first 2 use Sonnet, rest Haiku
            )
            report["_record"] = {
                "sample": rec["sample"],
                "angle_idx": rec["angle_idx"],
                "top_phase": rec.get("top_phase"),
            }
            reports.append(report)
            print(f"  → {report.get('phase_identification', report.get('summary', 'N/A'))[:100]}")
        except Exception as e:
            print(f"  ❌ Failed: {e}")

    return reports


# ═══════════════════════════════════════════════════════════════════
# Lightweight: Local Rule-Based Report (no API call)
# ═══════════════════════════════════════════════════════════════════

def generate_rule_based_report(
    peaks: list[dict],
    phases: list[dict],
    quality: Optional[dict] = None,
    sample_name: str = "unknown",
) -> dict[str, Any]:
    """Generate a report using heuristic rules (no API cost).

    Used as fallback when VLM API is unavailable, or for batch pre-filtering.
    """
    n_peaks = len(peaks)
    high_conf_peaks = [p for p in peaks if p.get("confidence", 0) > 0.5]

    # Crystallinity
    if n_peaks >= 7:
        crystallinity = "excellent"
    elif n_peaks >= 5:
        crystallinity = "good"
    elif n_peaks >= 3:
        crystallinity = "fair"
    else:
        crystallinity = "poor"

    # Phase
    if phases:
        top = phases[0]
        phase_id = f"{top.get('name', 'unknown')} (score={top.get('score', 0):.0%})"
    else:
        phase_id = "no match — possible non-perovskite or amorphous"

    # Quality grade
    composite = quality.get("composite_score", 0) if quality else 0
    if composite >= 0.8:
        grade = "A — publication quality"
    elif composite >= 0.6:
        grade = "B — acceptable with minor caveats"
    elif composite >= 0.4:
        grade = "C — needs human review"
    else:
        grade = "D — re-measurement recommended"

    # Anomalies
    anomalies = []
    avg_fwhm = (
        sum(p.get("fwhm", 0) for p in peaks) / n_peaks if n_peaks else 0
    )
    if avg_fwhm > 0.05:
        anomalies.append(f"Broad peaks (avg FWHM={avg_fwhm:.3f} Å⁻¹) — possible nanocrystalline material")
    if n_peaks < 3:
        anomalies.append("Too few peaks — insufficient for reliable phase ID")
    if composite < 0.5:
        anomalies.append("Low composite quality score — re-measurement recommended")

    # Recommendation
    if grade.startswith("A"):
        recommendation = "Ready for publication. Include in manuscript."
    elif grade.startswith("B"):
        recommendation = "Acceptable. Review peak assignments before publishing."
    elif grade.startswith("C"):
        recommendation = "Human review required. Verify phase assignment manually."
    else:
        recommendation = "Re-measure with longer exposure or check for beam damage."

    # Orientation interpretation
    orientation_note = ""
    if quality and quality.get("n_high_quality_peaks", 0) > 0:
        # Check if orientation data is available
        pass

    summary = (
        f"{sample_name}: {phase_id.split('(')[0].strip()}. "
        f"Crystallinity: {crystallinity} ({n_peaks} peaks, {len(high_conf_peaks)} high-confidence). "
        f"Grade: {grade[0]}."
    )

    return {
        "summary": summary,
        "phase_identification": phase_id,
        "crystallinity": crystallinity,
        "orientation_interpretation": orientation_note or "N/A — requires 2D analysis",
        "anomalies": anomalies,
        "quality_grade": grade[0],
        "recommendation": recommendation,
        "_meta": {
            "provider": "rule_based",
            "model": "heuristics",
            "sample": sample_name,
        },
    }
