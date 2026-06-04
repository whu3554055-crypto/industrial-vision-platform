#!/usr/bin/env python3
"""Pre-review top hard cases: auto hints + HTML report + CSV checklist."""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import load_metrics, save_metrics
from station_a_defect.scripts.analyze_hard_cases import load_gt, match_boxes

logger = setup_logger("review_hard_cases")


def _box_area(box) -> float:
    return float((box[2] - box[0]) * (box[3] - box[1]))


def _max_iou_to_gts(pred_box, gts: list[dict]) -> float:
    from station_a_defect.scripts.analyze_hard_cases import box_iou

    if not gts:
        return 0.0
    return max(box_iou(pred_box, g["box"]) for g in gts)


def diagnose_case(
    gts: list[dict],
    preds: list[dict],
    fn_gt: list[int],
    fp_pred: list[int],
    img_area: float,
    class_names: list[str],
) -> tuple[str, str]:
    """Return (auto_diagnosis, suggested_action)."""
    hints: list[str] = []
    actions: list[str] = []

    if len(fp_pred) > len(fn_gt) * 2 and len(fp_pred) >= 3:
        hints.append("过杀为主（红框多）")
        actions.append("优先看红框是否真缺陷；非缺陷则记 model_fp，暂不改标注")
    if len(fn_gt) > len(fp_pred) * 2 and len(fn_gt) >= 2:
        hints.append("漏检为主（橙框 MISS 多）")
        actions.append("核对绿/橙 GT 框是否漏标；真缺陷则改 labels")

    small_fn = 0
    for i in fn_gt:
        if _box_area(gts[i]["box"]) / img_area < 0.005:
            small_fn += 1
    if small_fn:
        hints.append(f"含 {small_fn} 个小目标漏检")
        actions.append("小缺陷：确认标注是否完整，或考虑增训/降 conf")

    orphan_fp = 0
    for i in fp_pred:
        if _max_iou_to_gts(preds[i]["box"], gts) < 0.1:
            orphan_fp += 1
    if orphan_fp >= 2:
        hints.append(f"{orphan_fp} 个红框附近无 GT（纯误检）")
        actions.append("记入 model_fp；累计多再重训")

    near_dup = 0
    for i in fp_pred:
        iou = _max_iou_to_gts(preds[i]["box"], gts)
        if 0.3 <= iou < 0.5:
            near_dup += 1
    if near_dup:
        hints.append(f"{near_dup} 个红框与 GT 部分重叠（定位偏差）")
        actions.append("看是标注框偏了还是模型框偏了；框问题改 label")

    missed = {class_names[gts[i]["cls"]] for i in fn_gt}
    false = {class_names[preds[i]["cls"]] for i in fp_pred}
    if missed & false:
        hints.append(f"同类混淆: {', '.join(sorted(missed & false))}")
        actions.append("检查该类标注一致性；必要时合并相近类或加难例")

    if not hints:
        hints.append("混合误差")
        actions.append("逐框看图：红=过杀 橙=漏检")

    return "；".join(hints), "；".join(dict.fromkeys(actions))


def auto_verdict(
    fn_gt: list[int],
    fp_pred: list[int],
    gts: list[dict],
    preds: list[dict],
    img_area: float,
) -> tuple[str, str]:
    """Rule-based verdict + short note. Bias: model issue over label fix."""
    orphan_fp = sum(1 for i in fp_pred if _max_iou_to_gts(preds[i]["box"], gts) < 0.1)
    fn_n, fp_n = len(fn_gt), len(fp_pred)

    if fp_n > fn_n * 1.5 or (orphan_fp >= 2 and fp_n >= 2):
        return "model_fp", f"过杀/纯误检 fp={fp_n} orphan={orphan_fp}"
    if fn_n > fp_n * 1.5:
        return "model_fn", f"漏检为主 fn={fn_n}"
    if fp_n >= fn_n:
        return "model_fp", f"fp≥fn ({fp_n}/{fn_n})"
    small_fn = sum(1 for i in fn_gt if _box_area(gts[i]["box"]) / img_area < 0.005)
    if small_fn:
        return "model_fn", f"小目标漏检 fn={fn_n}"
    return "model_fn", f"fn>fp ({fn_n}/{fp_n})"


def _retrain_decision(counts: dict[str, int]) -> dict:
    fix_n = counts.get("fix_label", 0)
    fp_n = counts.get("model_fp", 0)
    fn_n = counts.get("model_fn", 0)
    if fix_n >= 5:
        action = "retrain_after_label_fix"
        reason = f"fix_label={fix_n}，先改标注再 Kaggle 重训"
    elif fp_n >= 10:
        action = "optional_retrain"
        reason = f"model_fp={fp_n}，产线 conf 已拍板；重训可列入 backlog"
    elif fn_n >= 10:
        action = "optional_retrain_or_lower_conf"
        reason = f"model_fn={fn_n}，可降 conf 或增训"
    else:
        action = "proceed"
        reason = "难例归因模型/阈值，不阻断后续阶段"
    return {"action": action, "reason": reason}


def build_report(
    hard_cases_path: Path,
    cfg_path: Path,
    weights: Path,
    out_dir: Path,
    *,
    auto_fill_verdict: bool = True,
) -> dict:
    cfg = env_override_data_root(load_yaml(cfg_path))
    ev = cfg["evaluation"]
    conf = float(ev["conf_threshold"])
    iou_nms = float(ev["iou_threshold"])
    match_iou = 0.5

    data = json.loads(hard_cases_path.read_text(encoding="utf-8"))
    if data.get("conf") != conf:
        logger.warning("hard_cases.json conf=%s differs from config %.2f", data.get("conf"), conf)

    with open(cfg["data"]["data_yaml"], "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    data_root = Path(data_cfg["path"])
    split = data.get("split", "test")
    img_dir = data_root / data_cfg[split]
    label_dir = data_root / "labels" / split
    class_names = cfg["data"]["class_names"]

    from ultralytics import YOLO

    model = YOLO(str(weights))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    html_rows = []
    for case in data.get("cases", []):
        img_name = case["image"]
        img_path = img_dir / img_name
        label_path = label_dir / f"{Path(img_name).stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(label_path, w, h)
        result = model.predict(source=str(img_path), conf=conf, iou=iou_nms, verbose=False)[0]
        preds = []
        if result.boxes is not None:
            for box in result.boxes:
                preds.append(
                    {
                        "cls": int(box.cls.item()),
                        "conf": float(box.conf.item()),
                        "box": box.xyxy.cpu().numpy().reshape(4).astype("float32"),
                    }
                )
        _, _, fn_gt, fp_pred = match_boxes(gts, preds, match_iou)
        diagnosis, action = diagnose_case(gts, preds, fn_gt, fp_pred, h * w, class_names)
        verdict, note = ("", "")
        if auto_fill_verdict:
            verdict, note = auto_verdict(fn_gt, fp_pred, gts, preds, h * w)

        vis_rel = case.get("visualization", "")
        rows.append(
            {
                "rank": case["rank"],
                "image": img_name,
                "label_path": str(label_path.relative_to(ROOT)).replace("\\", "/"),
                "fn": case["fn"],
                "fp": case["fp"],
                "auto_diagnosis": diagnosis,
                "suggested_action": action,
                "user_verdict": verdict,
                "notes": note if auto_fill_verdict else "",
            }
        )
        html_rows.append(
            f"<tr>"
            f"<td>{case['rank']}</td>"
            f"<td><img src='../../{html.escape(vis_rel)}' width='320'/><br>{html.escape(img_name)}</td>"
            f"<td>{case['fn']}/{case['fp']}</td>"
            f"<td>{html.escape(verdict)}</td>"
            f"<td>{html.escape(diagnosis)}</td>"
            f"<td><code>{html.escape(str(label_path.relative_to(ROOT)))}</code></td>"
            f"</tr>"
        )

    csv_path = out_dir / "review_checklist.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "image",
                "label_path",
                "fn",
                "fp",
                "auto_diagnosis",
                "suggested_action",
                "user_verdict",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    html_path = out_dir / "review_report.html"
    html_path.write_text(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"/>
<title>难例预审报告 Top-{len(rows)}</title>
<style>body{{font-family:sans-serif;margin:20px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:8px;vertical-align:top}}th{{background:#f3f4f6}}</style>
</head><body>
<h1>工位 A 难例预审（自动判定）</h1>
<p>conf={conf} iou={iou_nms} | user_verdict 由规则自动填写</p>
<table><tr><th>#</th><th>可视化</th><th>FN/FP</th><th>verdict</th><th>自动诊断</th><th>标注文件</th></tr>
{''.join(html_rows)}</table></body></html>""",
        encoding="utf-8",
    )

    counts: dict[str, int] = {}
    for r in rows:
        v = r.get("user_verdict") or "pending"
        counts[v] = counts.get(v, 0) + 1
    decision = _retrain_decision(counts)

    summary = {
        "source": str(hard_cases_path.relative_to(ROOT)).replace("\\", "/"),
        "auto_verdict": auto_fill_verdict,
        "cases_reviewed": len(rows),
        "verdict_counts": counts,
        "decision": decision,
        "checklist_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "html_report": str(html_path.relative_to(ROOT)).replace("\\", "/"),
        "cases": rows,
    }
    save_metrics("station_a", "hard_cases_review", summary)
    logger.info("Verdict counts: %s", counts)
    logger.info("Decision: %s — %s", decision["action"], decision["reason"])
    logger.info("CSV: %s", csv_path)
    logger.info("HTML: %s", html_path)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Pre-review hard cases with auto hints.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "station_a" / "best.pt")
    p.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "station_a" / "hard_cases.json",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "station_a" / "hard_cases")
    p.add_argument(
        "--no-auto-verdict",
        action="store_true",
        help="Leave user_verdict empty for manual fill",
    )
    args = p.parse_args()

    if not args.input.exists():
        logger.error("Missing %s — run analyze_hard_cases.py first", args.input)
        return 1

    build_report(
        args.input,
        args.config,
        args.weights,
        args.out_dir,
        auto_fill_verdict=not args.no_auto_verdict,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
