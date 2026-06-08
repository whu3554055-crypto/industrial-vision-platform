#!/usr/bin/env python3
"""训练 PatchCore ROI 异常检测器（V2-Lite L2.1）。

干什么：
  用 data/processed/ad/ok_bank 正常补丁建 PatchCore memory bank（anomalib，无反向传播）；
  导出 checkpoints/station_a/patchcore/model.pt，并在 pseudo_defect 上验收误报率。

通俗类比：
  ok_bank 是「合格表面图鉴」——PatchCore 记住这些纹理；
  之后 YOLO 框裁出的 ROI 若不像图鉴里的正常，就判异常（真缺陷倾向）。

大概逻辑：
  1. Folder datamodule：normal=ok_bank，abnormal=pseudo_defect（仅评估）
  2. Engine.fit PatchCore（wide_resnet50_2，128×128 对齐 ok_bank 补丁）
  3. export TORCH → checkpoints/station_a/patchcore/model.pt
  4. ivp.cave.ad_roi 标定 ok 分位 + pseudo 误报率 → ad_train_metrics.json

产出：checkpoints/station_a/patchcore/model.pt、results/station_a/ad_train_metrics.json
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.ad_backbone import ensure_backbone_ready, load_patchcore_backbone_weights
from ivp.cave.ad_roi import AdCalibration, PatchCoreRoiScorer, parse_ad_cfg, score_folder
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics
from ivp.paths import checkpoints_dir, ensure_dir

logger = setup_logger("train_ad")


def _require_anomalib():
    try:
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore

        return Folder, Engine, Patchcore
    except ImportError as exc:
        logger.error("anomalib not installed — pip install anomalib")
        raise SystemExit(1) from exc


def _count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len(list(folder.glob("*.jpg"))) + len(list(folder.glob("*.png")))


def _latest_ckpt(search_root: Path) -> Path | None:
    ckpts = sorted(search_root.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return ckpts[0] if ckpts else None


def _percentiles(values: list[float], ps: tuple[int, ...] = (50, 90, 95, 99)) -> dict[str, float]:
    if not values:
        return {f"ok_p{p}": 0.0 for p in ps}
    arr = np.asarray(values, dtype=np.float64)
    return {f"ok_p{p}": round(float(np.percentile(arr, p)), 6) for p in ps}


def _calibrate_threshold(
    ok_raw: list[float],
    pseudo_raw: list[float],
    *,
    max_ok_exceed: float,
    max_pseudo_fp: float,
) -> dict[str, Any]:
    """在 ok 分位数上搜阈值：ok 超标率≤max_ok_exceed 且 pseudo 误报≤max_pseudo_fp。"""
    if not ok_raw:
        return {
            "method": "grid_percentile",
            "percentile": 95,
            "raw_threshold": 1.0,
            "ok_exceed_rate": 0.0,
            "pseudo_false_positive_rate": 1.0,
            "feasible": False,
        }

    feasible: dict[str, Any] | None = None
    for p in range(50, 100):
        th = float(np.percentile(ok_raw, p))
        ok_exc = sum(1 for s in ok_raw if s > th) / len(ok_raw)
        pf = sum(1 for s in pseudo_raw if s > th) / len(pseudo_raw) if pseudo_raw else 0.0
        if ok_exc <= max_ok_exceed and pf <= max_pseudo_fp:
            feasible = {
                "method": "grid_percentile",
                "percentile": p,
                "raw_threshold": round(th, 6),
                "ok_exceed_rate": round(ok_exc, 4),
                "pseudo_false_positive_rate": round(pf, 4),
                "feasible": True,
            }
            break

    if feasible:
        return feasible

    best: dict[str, Any] | None = None
    for p in range(99, 49, -1):
        th = float(np.percentile(ok_raw, p))
        ok_exc = sum(1 for s in ok_raw if s > th) / len(ok_raw)
        pf = sum(1 for s in pseudo_raw if s > th) / len(pseudo_raw) if pseudo_raw else 0.0
        if ok_exc <= max_ok_exceed and (best is None or pf < best["pseudo_false_positive_rate"]):
            best = {
                "method": "grid_percentile_fallback",
                "percentile": p,
                "raw_threshold": round(th, 6),
                "ok_exceed_rate": round(ok_exc, 4),
                "pseudo_false_positive_rate": round(pf, 4),
                "feasible": pf <= max_pseudo_fp,
            }
    if best:
        return best

    p95 = float(np.percentile(ok_raw, 95))
    pf95 = sum(1 for s in pseudo_raw if s > p95) / len(pseudo_raw) if pseudo_raw else 0.0
    return {
        "method": "p95_default",
        "percentile": 95,
        "raw_threshold": round(p95, 6),
        "ok_exceed_rate": round(sum(1 for s in ok_raw if s > p95) / len(ok_raw), 4),
        "pseudo_false_positive_rate": round(pf95, 4),
        "feasible": pf95 <= max_pseudo_fp,
    }


def build_datamodule(ad_cfg: dict[str, Any], ad_root: Path):
    import inspect

    Folder, _, _ = _require_anomalib()
    from anomalib.data.utils import TestSplitMode

    # anomalib 2.x：Folder 无 image_size；尺寸由 Patchcore.configure_pre_processor 控制
    kwargs: dict[str, Any] = {
        "name": "station_a_ok_bank",
        "root": str(ad_root),
        "normal_dir": "ok_bank",
        "test_split_mode": TestSplitMode.SYNTHETIC,
        "train_batch_size": ad_cfg["batch_size"],
        "eval_batch_size": ad_cfg["batch_size"],
        "num_workers": ad_cfg["num_workers"],
    }
    allowed = inspect.signature(Folder.__init__).parameters
    folder_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
    dropped = set(kwargs) - set(folder_kwargs)
    if dropped:
        logger.debug("Folder ignores unsupported kwargs: %s", sorted(dropped))

    datamodule = Folder(**folder_kwargs)
    datamodule.setup()
    return datamodule


def build_model(ad_cfg: dict[str, Any]):
    ensure_backbone_ready(
        ad_cfg["backbone"],
        Path(ad_cfg["weights_path"]) if ad_cfg.get("weights_path") else None,
        try_download=ad_cfg.get("try_download_backbone", True),
    )
    _, _, Patchcore = _require_anomalib()
    pre_processor = Patchcore.configure_pre_processor(image_size=ad_cfg["image_size"])
    # pre_trained=False + 本地 .pth：弱网下勿让 timm 1.x 打 HuggingFace
    model = Patchcore(
        backbone=ad_cfg["backbone"],
        layers=ad_cfg["layers"],
        pre_trained=False,
        coreset_sampling_ratio=ad_cfg["coreset_sampling_ratio"],
        num_neighbors=ad_cfg["num_neighbors"],
        pre_processor=pre_processor,
    )
    load_patchcore_backbone_weights(model, ad_cfg["backbone"])
    return model


def train_patchcore(
    ad_cfg: dict[str, Any],
    *,
    ad_root: Path,
    train_project: Path,
    device: str,
) -> Path:
    Folder, Engine, Patchcore = _require_anomalib()

    ok_count = _count_images(ad_root / "ok_bank")
    if ok_count < ad_cfg["min_ok_count"]:
        logger.error(
            "ok_bank has %d images (need >= %d) — run prepare_ad_datasets.py",
            ok_count,
            ad_cfg["min_ok_count"],
        )
        raise SystemExit(1)

    datamodule = build_datamodule(ad_cfg, ad_root)
    model = build_model(ad_cfg)

    accelerator = "gpu" if device not in ("cpu", "-1") else "cpu"
    devices = 1 if accelerator == "cpu" else int(device) if str(device).isdigit() else 1

    ensure_dir(train_project)
    engine = Engine(
        default_root_dir=str(train_project),
        max_epochs=1,
        accelerator=accelerator,
        devices=devices,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    logger.info(
        "Training PatchCore on %d ok_bank patches (%s, image=%s)",
        ok_count,
        ad_cfg["backbone"],
        ad_cfg["image_size"],
    )

    fit_fn = getattr(engine, "fit", None) or getattr(engine, "train")
    fit_fn(model=model, datamodule=datamodule)

    ckpt = _latest_ckpt(train_project)
    if ckpt is None:
        logger.error("No .ckpt found under %s after training", train_project)
        raise SystemExit(1)
    logger.info("Training checkpoint: %s", ckpt)
    return ckpt


def _find_exported_pt(export_path: Path | str | None, out_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if export_path:
        candidates.append(Path(export_path))
    candidates.extend(out_dir.rglob("*.pt"))
    seen: set[Path] = set()
    for p in sorted(candidates, key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        if not p.exists() or p in seen:
            continue
        seen.add(p)
        if p.suffix == ".pt" and p.stat().st_size > 1000:
            return p
    return None


def export_torch_model(
    ad_cfg: dict[str, Any],
    ckpt_path: Path,
    out_dir: Path,
    train_project: Path,
) -> Path:
    _, Engine, _ = _require_anomalib()
    from anomalib.deploy import ExportType

    model = build_model(ad_cfg)
    engine = Engine(
        default_root_dir=str(train_project),
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    ensure_dir(out_dir)

    export_path = engine.export(
        model=model,
        export_type=ExportType.TORCH,
        ckpt_path=str(ckpt_path),
        export_root=str(out_dir),
    )
    found = _find_exported_pt(export_path, out_dir)
    if found is None:
        logger.error("Torch export produced no .pt under %s", out_dir)
        raise SystemExit(1)

    target = out_dir / "model.pt"
    if found.resolve() != target.resolve():
        if target.exists():
            target.unlink()
        shutil.copy2(found, target)
    logger.info("Exported Torch model -> %s", target)
    return target


def evaluate_ad(
    ad_cfg: dict[str, Any],
    *,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """用 ad_roi 在 ok_bank + pseudo_defect 上标定并算伪缺陷误报率。"""
    ok_dir = Path(ad_cfg["ok_bank_dir"])
    pseudo_dir = Path(ad_cfg["pseudo_defect_dir"])
    ckpt_dir = Path(ad_cfg["checkpoint_dir"])

    ckpt = checkpoint_path or (ckpt_dir / "model.pt")
    if not ckpt.exists():
        ckpt = _resolve_ckpt_or_exit(ckpt_dir)

    scorer = PatchCoreRoiScorer(
        checkpoint_path=ckpt,
        device=str(ad_cfg["device"]),
        image_size=None,
    )

    ok_scores = score_folder(scorer, ok_dir)
    pseudo_scores = score_folder(scorer, pseudo_dir) if pseudo_dir.exists() else []

    ok_raw = [r["ad_raw"] for r in ok_scores]
    pseudo_raw = [r["ad_raw"] for r in pseudo_scores]
    pct = _percentiles(ok_raw, (50, 90, 95, 99))

    max_ok_exceed = float(ad_cfg.get("max_ok_exceed_rate", 0.05))
    cal = _calibrate_threshold(
        ok_raw,
        pseudo_raw,
        max_ok_exceed=max_ok_exceed,
        max_pseudo_fp=ad_cfg["target_pseudo_fp_rate"],
    )
    threshold = cal["raw_threshold"]
    fp_rate = cal["pseudo_false_positive_rate"]
    fp_count = sum(1 for s in pseudo_raw if s > threshold)
    pseudo_n = len(pseudo_scores)

    ok_mean = round(float(np.mean(ok_raw)), 6) if ok_raw else 0.0
    pseudo_mean = round(float(np.mean(pseudo_raw)), 6) if pseudo_raw else 0.0

    # 用标定阈值刷新归一化分（供 L3）
    calib = AdCalibration(
        ok_p50=pct.get("ok_p50", 0.0),
        ok_p95=pct.get("ok_p95", 1.0),
        ok_p99=pct.get("ok_p99", pct.get("ok_p95", 1.0)),
        raw_threshold=threshold,
    )
    for row in ok_scores + pseudo_scores:
        row["ad_score"] = round(calib.normalize(row["ad_raw"]), 6)

    payload: dict[str, Any] = {
        "model": "patchcore",
        "backbone": ad_cfg["backbone"],
        "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        "image_size": list(ad_cfg["image_size"]),
        "ok_bank_dir": str(ok_dir.relative_to(ROOT)).replace("\\", "/"),
        "pseudo_defect_dir": str(pseudo_dir.relative_to(ROOT)).replace("\\", "/"),
        "ok_count": len(ok_scores),
        "pseudo_count": pseudo_n,
        "calibration": {
            **pct,
            **cal,
            "threshold_percentile": cal["percentile"],
            "max_ok_exceed_rate": max_ok_exceed,
        },
        "ok_score_mean": ok_mean,
        "pseudo_score_mean": pseudo_mean,
        "ok_exceed_rate": cal["ok_exceed_rate"],
        "pseudo_false_positives": fp_count,
        "pseudo_false_positive_rate": fp_rate,
        "target_fp_rate_max": ad_cfg["target_pseudo_fp_rate"],
        "passed": bool(cal.get("feasible", False)),
        "ok_samples": ok_scores[:3],
        "pseudo_samples": pseudo_scores[:3],
    }
    return payload


def _resolve_ckpt_or_exit(checkpoint_dir: Path) -> Path:
    pt = checkpoint_dir / "model.pt"
    if pt.exists():
        return pt
    ckpt = _latest_ckpt(checkpoint_dir)
    if ckpt:
        return ckpt
    logger.error("No PatchCore weights in %s — run without --eval-only first", checkpoint_dir)
    raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PatchCore on ok_bank (V2-Lite L2.1).")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--ad-root", type=Path, default=ROOT / "data" / "processed" / "ad")
    p.add_argument("--device", type=str, default=None, help="0|cpu (default: config ad.train.device)")
    p.add_argument("--eval-only", action="store_true", help="Skip training; run pseudo_defect eval via ad_roi")
    p.add_argument("--skip-export", action="store_true", help="Keep .ckpt only, skip Torch export")
    p.add_argument("--min-ok", type=int, default=None, help="Minimum ok_bank images (default: config)")
    p.add_argument("--weights-path", type=Path, default=None, help="Local timm backbone .pth (offline)")
    p.add_argument(
        "--offline",
        action="store_true",
        help="Do not attempt network download for backbone weights",
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="Allow backbone download when cache/local .pth missing",
    )
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip verify_ad_ready checks",
    )
    return p.parse_args()


def _merge_ad_cfg(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from ivp.cave.ad_backbone import is_backbone_cached

    ad_cfg = parse_ad_cfg(cfg)
    if args.device is not None:
        ad_cfg["device"] = args.device
    ad_cfg["min_ok_count"] = args.min_ok if args.min_ok is not None else int(
        cfg.get("ad", {}).get("min_ok_count", 200)
    )
    if args.weights_path is not None:
        ad_cfg["weights_path"] = args.weights_path
    weights = Path(ad_cfg["weights_path"])
    cached = is_backbone_cached(ad_cfg["backbone"])
    offline_default = bool(cfg.get("ad", {}).get("train", {}).get("offline_backbone", True))
    if args.online:
        ad_cfg["try_download_backbone"] = True
    elif args.offline:
        ad_cfg["try_download_backbone"] = False
    else:
        ad_cfg["try_download_backbone"] = not (offline_default and (cached or weights.exists()))
    ad_cfg["target_pseudo_fp_rate"] = float(cfg.get("ad", {}).get("target_pseudo_fp_rate", 0.05))
    ad_cfg["max_ok_exceed_rate"] = float(
        cfg.get("ad", {}).get("inference", {}).get("max_ok_exceed_rate", 0.05)
    )
    ad_cfg["num_workers"] = int(cfg.get("ad", {}).get("train", {}).get("num_workers", 0))
    ad_cfg["train_project"] = Path(
        cfg.get("ad", {}).get("train_project", ROOT / "results" / "station_a" / "patchcore_train")
    )
    return ad_cfg


def _run_preflight(cfg: dict[str, Any]) -> None:
    from station_a_defect.scripts.verify_ad_ready import check_ad_ready

    passed, errors, hints = check_ad_ready(cfg)
    if passed:
        logger.info("Preflight PASSED")
        return
    logger.error("Preflight FAILED — fix before train_ad:")
    for e in errors:
        logger.error("  - %s", e)
    for h in hints:
        logger.error("  %s", h)
    raise SystemExit(1)


def _configure_windows_console() -> None:
    """避免 Lightning Rich 进度条在 GBK 控制台下 UnicodeEncodeError。"""
    if sys.platform != "win32":
        return
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def main() -> int:
    _configure_windows_console()
    args = parse_args()
    cfg = env_override_data_root(load_yaml(args.config))
    if not args.skip_preflight and not args.eval_only:
        _run_preflight(cfg)
    ad_cfg = _merge_ad_cfg(cfg, args)

    ad_root = args.ad_root.resolve()
    ckpt_dir = checkpoints_dir("station_a") / "patchcore"
    ensure_dir(ckpt_dir)
    train_project = Path(ad_cfg["train_project"])

    if not args.eval_only:
        os.environ.setdefault("TRUST_REMOTE_CODE", "1")
        ckpt_path = train_patchcore(
            ad_cfg,
            ad_root=ad_root,
            train_project=train_project,
            device=str(ad_cfg["device"]),
        )
        shutil.copy2(ckpt_path, ckpt_dir / "last.ckpt")

        if not args.skip_export:
            export_torch_model(ad_cfg, ckpt_path, ckpt_dir, train_project)

    if args.eval_only:
        model_pt = ckpt_dir / "model.pt"
        if not model_pt.exists():
            last_ckpt = ckpt_dir / "last.ckpt"
            if last_ckpt.exists():
                logger.info("Exporting model.pt from %s", last_ckpt)
                export_torch_model(ad_cfg, last_ckpt, ckpt_dir, train_project)
            else:
                _resolve_ckpt_or_exit(ckpt_dir)

    metrics = evaluate_ad(
        ad_cfg,
        checkpoint_path=ckpt_dir / "model.pt" if (ckpt_dir / "model.pt").exists() else None,
    )
    metrics_path = save_metrics("station_a", "ad_train_metrics", metrics)

    logger.info(
        "AD eval: ok=%d pseudo=%d FP=%d rate=%.2f%% (target <%.0f%%) passed=%s",
        metrics["ok_count"],
        metrics["pseudo_count"],
        metrics["pseudo_false_positives"],
        metrics["pseudo_false_positive_rate"] * 100,
        metrics["target_fp_rate_max"] * 100,
        metrics["passed"],
    )
    logger.info("Metrics: %s", metrics_path)

    if not metrics["passed"]:
        logger.warning(
            "pseudo_defect FP rate %.1f%% exceeds target %.0f%% — L3 fusion may still help",
            metrics["pseudo_false_positive_rate"] * 100,
            metrics["target_fp_rate_max"] * 100,
        )
    if args.eval_only:
        return 0
    # 训练+导出+评估跑通即 exit 0；pseudo_fp 是否达标见 passed 字段与 warning
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
