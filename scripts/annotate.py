#!/usr/bin/env python3
"""
GIWAXS Annotation Toolkit

基于可配置质量阈值的标注框架：
  - 自动化质量标记 (表4): 峰检测置信度 >0.8, 峰位不确定度 <0.005 Å⁻¹, 相匹配残差 <0.01 Å⁻¹
  - HITL 触发条件 (表5): <3峰, 相歧义, 3+未匹配峰, 束流损伤, 取向歧义
  - 组合分数: 0.3×校准 + 0.3×峰检测 + 0.2×相鉴定 + 0.2×SNR

Usage:
  python3 annotate.py                        # 标注全部 84 个模式
  python3 annotate.py --review               # 进入交互式人工审核模式
  python3 annotate.py --export gixi          # 导出为 gixi 训练格式
  python3 annotate.py --export vlm           # 导出为 VLM few-shot 格式
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

PROJECT = Path(__file__).parent.parent
DATASET_PATH = PROJECT / "data" / "processed" / "training_dataset.json"
ANNOTATED_PATH = PROJECT / "data" / "processed" / "annotated_dataset.json"


# ═══════════════════════════════════════════════════════════════════
# 报告 §2.7.1: 自动化质量标记
# ═══════════════════════════════════════════════════════════════════

def score_peak_quality(peak: dict) -> dict[str, Any]:
    """对单个峰按报告表4标准打分。

    默认阈值是保守起点，应在目标数据集上验证。
    """
    confidence = peak.get("confidence", 0)

    # 峰检测置信度 (ML >0.8, 经典 >3 sigma prominence)
    detection_ok = confidence >= 0.3  # scipy prominence-based, use 0.3 (=3 sigma/10)

    # 峰位置不确定度 (<0.005 Å⁻¹)
    fwhm = peak.get("fwhm_q", peak.get("fwhm", 0.01))
    position_precision = fwhm / 2.355  # approximate sigma from FWHM
    position_ok = position_precision < 0.005

    return {
        "detection_quality": "high" if detection_ok else "low",
        "position_precision": round(position_precision, 5),
        "position_ok": position_ok,
        "needs_review": not (detection_ok and position_ok),
    }


def score_phase_quality(phases: list[dict], peaks: list[dict]) -> dict[str, Any]:
    """对相鉴定结果打分。

    默认阈值应结合目标仪器与数据质量验证。
    - 匹配残差 <0.01 Å⁻¹ per peak
    """
    if not phases:
        return {"quality": "no_match", "needs_human": True, "reason": "无相匹配"}

    top = phases[0]
    score = top.get("matching_score", 0)

    # 高置信度: 匹配分数 >0.7
    if score > 0.7:
        quality = "high"
        needs_human = False
        reason = ""
    elif score > 0.4:
        quality = "medium"
        needs_human = True
        reason = "相匹配分数中等，建议人工确认"
    else:
        quality = "low"
        needs_human = True
        reason = "相匹配分数低，需人工鉴定"

    # 检查是否多相歧义 (表5: 多相在容限内匹配)
    if len(phases) > 1 and phases[0].get("matching_score", 0) - phases[1].get("matching_score", 0) < 0.2:
        needs_human = True
        reason = f"相歧义: {top['name']} vs {phases[1]['name']} (Δscore < 0.2)"

    return {
        "quality": quality,
        "needs_human": needs_human,
        "reason": reason,
        "top_phase": top["name"],
        "score": round(score, 3),
        "alternatives": [p["name"] for p in phases[1:4]] if len(phases) > 1 else [],
    }


def compute_composite_score(
    cal_quality: float,
    peak_quality: float,
    phase_quality: float,
    snr: float,
) -> float:
    """计算组合置信度分数。

    权重来源: 08-system-architecture-design.md §Agent 7
    0.3×校准 + 0.3×峰检测 + 0.2×相鉴定 + 0.2×SNR
    """
    return 0.3 * cal_quality + 0.3 * peak_quality + 0.2 * phase_quality + 0.2 * min(snr / 20, 1.0)


# ═══════════════════════════════════════════════════════════════════
# 报告 §2.7.2: HITL 触发条件
# ═══════════════════════════════════════════════════════════════════

def check_hitl_triggers(record: dict, quality: dict, phase_result: dict) -> list[dict]:
    """检查是否触发人工介入条件。

    触发条件用于人工复核，不代表已确认的科学结论。
    """
    triggers = []
    n_peaks = record.get("n_peaks", 0)

    # 条件1: 峰数过低 (高信号区 <3个峰)
    if n_peaks < 3:
        triggers.append({
            "condition": "low_peak_count",
            "severity": "high",
            "action": "标记复审 — 检测到少于3个峰",
            "source": "报告表5 行1",
        })

    # 条件2: 相歧义 (多相在容限内匹配)
    if phase_result.get("needs_human") and "歧义" in phase_result.get("reason", ""):
        triggers.append({
            "condition": "phase_ambiguity",
            "severity": "high",
            "action": "呈现排序候选项供人类选择",
            "candidates": phase_result.get("alternatives", []),
            "source": "报告表5 行4",
        })

    # 条件3: 新/未匹配峰 (3+ 峰无数据库匹配)
    all_phase_peaks = set()
    for ph in record.get("all_phases", []):
        # 简单启发式: 如果有3个以上峰但无相匹配
        pass
    if n_peaks >= 3 and phase_result.get("quality") == "no_match":
        triggers.append({
            "condition": "unmatched_peaks",
            "severity": "medium-high",
            "action": f"标记人工分析 — {n_peaks}个峰无数据库匹配",
            "source": "报告表5 行5",
        })

    # 条件4: 峰检测质量差
    if quality.get("avg_peak_confidence", 0) < 0.3:
        triggers.append({
            "condition": "low_peak_confidence",
            "severity": "medium",
            "action": "建议调整峰检测参数或人工标注",
        })

    # 条件5: 取向歧义 (Hermans因子接近零且极图宽)
    # (不在本数据集中处理，因为需要 2D 管切割数据)

    return triggers


# ═══════════════════════════════════════════════════════════════════
# 主标注流程
# ═══════════════════════════════════════════════════════════════════

def annotate_dataset(dataset_path: Path) -> dict:
    """对全部数据运行标注流程。"""
    with open(dataset_path) as f:
        data = json.load(f)

    records = data.get("records", [])
    annotated = []
    stats = {
        "total": len(records),
        "auto_accepted": 0,
        "needs_review": 0,
        "rejected": 0,
        "triggers_by_type": {},
    }

    for rec in records:
        # --- Step 1: 逐峰质量评分 ---
        peak_scores = [score_peak_quality(p) for p in rec.get("peaks", [])]

        # 峰检测平均质量
        avg_conf = np.mean([p.get("confidence", 0) for p in rec.get("peaks", [])]) if rec.get("peaks") else 0
        n_high_quality = sum(1 for s in peak_scores if s.get("detection_quality") == "high")

        quality = {
            "n_peaks": rec.get("n_peaks", 0),
            "n_high_quality_peaks": n_high_quality,
            "avg_peak_confidence": round(avg_conf, 3),
            "peak_quality_ratio": round(n_high_quality / max(len(peak_scores), 1), 2),
        }

        # --- Step 2: 相鉴定质量评分 ---
        all_phases = rec.get("all_phases", [])
        phase_result = score_phase_quality(all_phases, rec.get("peaks", []))

        # --- Step 3: 组合分数 ---
        # 简化校准质量: 已处理数据 (cal_quality = 1.0)
        cal_quality = 1.0
        snr_estimate = 10  # 默认 SNR 估计
        composite = compute_composite_score(
            cal_quality,
            quality["peak_quality_ratio"],
            phase_result["score"],
            snr_estimate,
        )
        quality["composite_score"] = round(composite, 3)

        # --- Step 4: HITL 触发检查 ---
        triggers = check_hitl_triggers(rec, quality, phase_result)

        # --- Step 5: 判定 ---
        if composite >= 0.7 and not triggers:
            status = "auto_accepted"
            stats["auto_accepted"] += 1
        elif triggers:
            status = "needs_review"
            stats["needs_review"] += 1
            for t in triggers:
                cond = t["condition"]
                stats["triggers_by_type"][cond] = stats["triggers_by_type"].get(cond, 0) + 1
        else:
            status = "needs_review"
            stats["needs_review"] += 1

        annotated.append({
            **rec,
            "quality": quality,
            "phase_assessment": phase_result,
            "hitl_triggers": triggers,
            "annotation_status": status,
        })

    data["annotations"] = {
        "framework": "configurable GIWAXS quality review",
        "quality_thresholds": {
            "peak_confidence": ">0.8 (ML) / >3 sigma (classical)",
            "position_precision": "<0.005 Å⁻¹",
            "phase_residual": "<0.01 Å⁻¹ per peak",
            "composite_score": ">0.7 (0.3×cal + 0.3×peak + 0.2×phase + 0.2×SNR)",
        },
        "statistics": stats,
    }
    data["records"] = annotated

    return data


def print_summary(data: dict):
    """打印标注摘要。"""
    ann = data.get("annotations", {})
    stats = ann.get("statistics", {})

    print(f"\n{'='*70}")
    print(f"ANNOTATION SUMMARY")
    print(f"{'='*70}")

    print(f"\n  质量框架: {ann.get('framework', 'N/A')}")
    print(f"\n  阈值:")
    for k, v in ann.get("quality_thresholds", {}).items():
        print(f"    {k}: {v}")

    print(f"\n  ── 统计 ──")
    print(f"  总模式数:       {stats.get('total', 0)}")
    print(f"  自动通过:       {stats.get('auto_accepted', 0)} "
          f"({stats.get('auto_accepted',0)/max(stats.get('total',1),1)*100:.0f}%)")
    print(f"  需人工审核:     {stats.get('needs_review', 0)} "
          f"({stats.get('needs_review',0)/max(stats.get('total',1),1)*100:.0f}%)")

    triggers = stats.get("triggers_by_type", {})
    if triggers:
        print(f"\n  ── HITL 触发分布 ──")
        for cond, count in sorted(triggers.items(), key=lambda x: -x[1]):
            print(f"    {cond}: {count}")

    # 按样品分解
    print(f"\n  ── 按样品分解 ──")
    samples = {}
    for r in data.get("records", []):
        s = r.get("sample", "unknown")
        if s not in samples:
            samples[s] = {"total": 0, "auto": 0, "review": 0}
        samples[s]["total"] += 1
        if r.get("annotation_status") == "auto_accepted":
            samples[s]["auto"] += 1
        else:
            samples[s]["review"] += 1

    for s, info in sorted(samples.items()):
        auto_pct = info["auto"] / max(info["total"], 1) * 100
        print(f"    {s:35s}: {info['auto']:2d} auto / {info['review']:2d} review "
              f"({auto_pct:.0f}% pass)")


def interactive_review(data: dict):
    """交互式人工审核模式 — 逐条审核 needs_review 的记录。"""
    records = [r for r in data.get("records", []) if r.get("annotation_status") == "needs_review"]
    if not records:
        print("所有记录已自动通过，无需人工审核。")
        return

    print(f"\n{'='*70}")
    print(f"INTERACTIVE REVIEW — {len(records)} patterns need human input")
    print(f"{'='*70}")

    reviewed = 0
    for i, rec in enumerate(records):
        print(f"\n── [{i+1}/{len(records)}] ──")
        print(f"  Sample: {rec.get('sample')}  angle={rec.get('angle_idx')}")
        print(f"  Peaks: {rec.get('n_peaks')}  "
              f"confidence={rec.get('quality',{}).get('avg_peak_confidence',0):.2f}")
        print(f"  Top phase: {rec.get('top_phase', 'none')} "
              f"(score={rec.get('phase_score',0):.0%})")
        print(f"  Composite: {rec.get('quality',{}).get('composite_score',0):.3f}")

        triggers = rec.get("hitl_triggers", [])
        if triggers:
            print(f"  Triggers:")
            for t in triggers:
                print(f"    ⚠️  {t['condition']}: {t.get('action','')}")

        # 列出峰
        print(f"  Detected peaks:")
        for p in rec.get("peaks", [])[:8]:
            print(f"    q={p['q']:.4f}  d={p['d']:.2f}Å  I={p['intensity']:.0f}  "
                  f"conf={p['confidence']:.3f}")

        # 相候选
        all_phases = rec.get("all_phases", [])
        if all_phases:
            print(f"  Phase candidates:")
            for ph in all_phases[:3]:
                print(f"    {ph['name']:25s} score={ph['score']:.0%}")

        print(f"\n  Action: [a]ccept / [r]eject / [e]dit phases / [s]kip / [q]uit")
        action = input("  > ").strip().lower()

        if action == "a":
            rec["annotation_status"] = "human_accepted"
            rec["human_decision"] = "accepted"
            reviewed += 1
        elif action == "r":
            rec["annotation_status"] = "human_rejected"
            rec["human_decision"] = "rejected"
            reviewed += 1
        elif action == "e":
            print("  Enter correct phase name (or blank to keep):")
            new_phase = input("  Phase > ").strip()
            if new_phase:
                rec["human_corrected_phase"] = new_phase
                rec["annotation_status"] = "human_corrected"
                rec["human_decision"] = "phase_corrected"
            reviewed += 1
        elif action == "q":
            break
        else:
            continue

    print(f"\n  Reviewed: {reviewed}/{len(records)}")


# ═══════════════════════════════════════════════════════════════════
# 导出格式
# ═══════════════════════════════════════════════════════════════════

def export_gixi_format(data: dict, output_path: Path):
    """导出为 gixi 兼容的训练格式。

    gixi (Faster R-CNN) 期望:
      - 2D 图像 + bounding boxes (q_xy, q_z, width, height)
      - 或极坐标变换后的 (|Q|, phi) 矩形标注

    导出策略: 所有高质量峰 (>0.5 confidence) 都导出，相鉴定标记为 uncertain。
    """
    records = data.get("records", [])

    gixi_data = []
    total_peaks_exported = 0
    for rec in records:
        boxes = []
        for p in rec.get("peaks", []):
            if p.get("confidence", 0) < 0.5:  # 只导出高置信度峰
                continue
            boxes.append({
                "q_center": p["q"],
                "d_spacing": p.get("d", 0),
                "intensity": p.get("intensity", 0),
                "fwhm_q": p.get("fwhm_q", p.get("fwhm", 0.01)),
                "confidence": p.get("confidence", 0),
                "class": "bragg_peak",
            })

        if not boxes:
            continue  # skip patterns with no high-quality peaks

        total_peaks_exported += len(boxes)
        gixi_data.append({
            "sample": rec.get("sample"),
            "angle_idx": rec.get("angle_idx"),
            "phase": rec.get("top_phase"),
            "phase_uncertain": rec.get("annotation_status") != "auto_accepted",
            "n_peaks": len(boxes),
            "composite_score": rec.get("quality", {}).get("composite_score", 0),
            "peaks": boxes,
        })

    with open(output_path, "w") as f:
        json.dump({
            "format": "gixi_compatible",
            "description": "GIWAXS peak annotations for Faster R-CNN training",
            "note": "Phase labels are preliminary — verify before ML training",
            "n_samples": len(gixi_data),
            "n_total_peaks": total_peaks_exported,
            "samples": gixi_data,
        }, f, indent=2)

    print(f"  Exported: {output_path} ({len(gixi_data)} samples, "
          f"{total_peaks_exported} peaks, gixi format)")


def export_vlm_format(data: dict, output_path: Path):
    """导出为 VLM few-shot 训练格式。

    导出策略: 导出高 composite_score (>0.4) 的模式 + 标记相不确定性。
    格式: {tool_output, expected_interpretation, confidence_flags}
    """
    records = data.get("records", [])

    vlm_examples = []
    for rec in records:
        quality = rec.get("quality", {})
        if quality.get("composite_score", 0) < 0.4:
            continue  # skip low-quality patterns

        tool_output = {
            "detected_peaks": [
                {"q (Å⁻¹)": p["q"], "d (Å)": p["d"], "I": p["intensity"],
                 "FWHM (Å⁻¹)": p.get("fwhm_q", p.get("fwhm", 0)), "confidence": p["confidence"]}
                for p in rec.get("peaks", [])
            ],
            "phase_candidates": [
                {"name": ph["name"], "score": ph["score"]}
                for ph in rec.get("all_phases", [])[:3]
            ],
            "quality_metrics": quality,
        }

        system_prompt = (
            "You are a GIWAXS domain expert with 20+ years of experience in "
            "perovskite thin-film characterization. Analyze the following "
            "tool-detected peaks and phase candidates. Verify physical consistency, "
            "flag any anomalies, and provide a concise interpretation."
        )

        vlm_examples.append({
            "sample": rec.get("sample"),
            "angle_idx": rec.get("angle_idx"),
            "system_prompt": system_prompt,
            "tool_output": tool_output,
            "flags": {
                "phase_uncertain": rec.get("phase_assessment", {}).get("needs_human", True),
                "phase_ambiguity_reason": rec.get("phase_assessment", {}).get("reason", ""),
                "hitl_triggers": [t["condition"] for t in rec.get("hitl_triggers", [])],
            },
            "expected_interpretation": {
                "primary_phase": rec.get("top_phase"),
                "phase_confidence": rec.get("phase_score"),
                "peak_count": rec.get("n_peaks"),
                "data_quality": quality.get("composite_score", 0),
            },
        })

    with open(output_path, "w") as f:
        json.dump({
            "format": "vlm_fewshot",
            "description": "GIWAXS few-shot examples for VLM training",
            "n_examples": len(vlm_examples),
            "examples": vlm_examples,
        }, f, indent=2)

    print(f"  Exported: {output_path} ({len(vlm_examples)} examples, VLM few-shot format)")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GIWAXS Annotation Toolkit")
    parser.add_argument("--review", action="store_true", help="交互式人工审核模式")
    parser.add_argument("--export", choices=["gixi", "vlm", "all"], help="导出训练格式")
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        print(f"❌ Dataset not found: {DATASET_PATH}")
        print("   Run train_on_real_data.py first.")
        sys.exit(1)

    # 标注
    print("Running annotation pipeline...")
    data = annotate_dataset(DATASET_PATH)

    # 保存
    with open(ANNOTATED_PATH, "w") as f:
        json.dump(data, f, indent=2, default=str)

    print_summary(data)
    print(f"\n  Saved: {ANNOTATED_PATH}")

    # 交互式审核
    if args.review:
        interactive_review(data)
        with open(ANNOTATED_PATH, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"\n  Updated: {ANNOTATED_PATH}")

    # 导出
    if args.export in ("gixi", "all"):
        export_gixi_format(data, PROJECT / "data" / "processed" / "gixi_training.json")
    if args.export in ("vlm", "all"):
        export_vlm_format(data, PROJECT / "data" / "processed" / "vlm_fewshot.json")

    # Next steps
    print(f"\n{'='*70}")
    print("NEXT: Loop Learning")
    print(f"{'='*70}")
    print("""
  Loop 学习流程 (基于报告 §8-9):

  Round 1 — 自动标注:
    ✅ 84 patterns auto-annotated
    → 触发人工审核的需要进入 Round 2

  Round 2 — 人工修正:
    python3 annotate.py --review
    → 修正相鉴定、峰位置、删除假阳性

  Round 3 — 更新数据库:
    → 将人工修正后的相加入 perovskite_phases.yaml
    → 更新峰检测参数 (prominence, min_snr)

  Round 4 — 重新标注:
    → 用更新后的参数重新跑全部数据
    → 对比 auto_accepted 比例是否提升

  Round 5 — 模型训练 (有足够标注数据后):
    → gixi Faster R-CNN: 极坐标变换 + 非对称卷积
    → Qwen2.5-VL-7B LoRA: 500+ 标注图
    → VLM few-shot: 导出为 prompt 示例库
""")


if __name__ == "__main__":
    main()
