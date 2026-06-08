#!/usr/bin/env python3
"""T1-1 + T1-2 一键：8n fine-tune + yolo11n 预训练起训（A/B）。

干什么：
  自动备份 Phase 1 best.pt → 跑 8n --finetune → 存 ab/ → 恢复备份
  → 跑 11n（--weights yolo11n.pt，勿用 8n 权重）→ 存 ab/ → 再恢复备份
  可选打 t1_output.zip；本机默认见 docs/training/STATION_A_T1_LOCAL.md

通俗类比：
  两位选手（8n 老将加训、11n 新人同规加训）各跑一轮，成绩单放进 ab/ 文件夹，
  产线用的「正式工牌」best.pt 始终不动。

大概逻辑：
  1. verify_dataset（可 --skip-verify）
  2. 备份 checkpoints/station_a/best.pt
  3. subprocess 调 train.py 两路，每路后拷贝权重与 train_metrics
  4. 写 t1_finetune_ab_manifest.json；--pack 打 zip

产出：
  checkpoints/station_a/ab/best_8n_finetune_v2.pt
  checkpoints/station_a/ab/best_11n_finetune_v2.pt
  modelscope_t1_output.zip（--pack，魔搭回传用）

文档：docs/training/STATION_A_T1_LOCAL.md（本机）· STATION_A_T1_MODELSCOPE.md（备选）
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("t1_finetune_ab")

AB_DIR = ROOT / "checkpoints" / "station_a" / "ab"
PROD_BEST = ROOT / "checkpoints" / "station_a" / "best.pt"
BACKUP_BEST = ROOT / "checkpoints" / "station_a" / "best_phase1_backup.pt"
TRAIN_PY = ROOT / "station_a_defect" / "scripts" / "train.py"
METRICS_JSON = ROOT / "results" / "station_a" / "train_metrics.json"
RUN_11N_NAME = "neu_det_finetune_11n_v2"
OUT_8N = AB_DIR / "best_8n_finetune_v2.pt"
OUT_11N = AB_DIR / "best_11n_finetune_v2.pt"
MANIFEST = AB_DIR / "t1_finetune_ab_manifest.json"
PACK_ZIP = ROOT / "modelscope_t1_output.zip"
YOLO11N_CACHED = ROOT / "checkpoints" / "station_a" / "cache" / "yolo11n.pt"
# 残缺下载（<4MB）会导致 torch.load OSError；AMP 检查用的 yolo26n 同理
_MIN_PT_BYTES = 4_000_000


def _scrub_corrupt_weight_stubs() -> None:
    for name in ("yolo26n.pt", "yolo11n.pt", "yolov8n.pt"):
        p = ROOT / name
        if p.exists() and p.stat().st_size < _MIN_PT_BYTES:
            logger.warning("Remove corrupt partial weight %s (%d bytes)", p, p.stat().st_size)
            p.unlink()


def _resolve_11n_weights() -> str:
    if YOLO11N_CACHED.exists() and YOLO11N_CACHED.stat().st_size >= _MIN_PT_BYTES:
        logger.info("11n weights from bundled cache: %s", YOLO11N_CACHED)
        return str(YOLO11N_CACHED)
    logger.warning(
        "No bundled yolo11n in %s — will use yolo11n.pt (Ultralytics may download from GitHub)",
        YOLO11N_CACHED,
    )
    return "yolo11n.pt"


def _run_train(extra_args: list[str]) -> int:
    cmd = [sys.executable, str(TRAIN_PY), *extra_args]
    logger.info("RUN: %s", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


def _backup_prod_best() -> None:
    if not PROD_BEST.exists():
        raise FileNotFoundError(f"Missing Phase 1 weights: {PROD_BEST}")
    shutil.copy2(PROD_BEST, BACKUP_BEST)
    logger.info("Backed up prod best.pt -> %s", BACKUP_BEST)


def _restore_prod_best() -> None:
    if BACKUP_BEST.exists():
        shutil.copy2(BACKUP_BEST, PROD_BEST)
        logger.info("Restored prod best.pt from backup")


def _copy_run_artifact(run_name: str, out_pt: Path, metrics_suffix: str) -> dict:
    run_best = ROOT / "results" / "station_a" / run_name / "weights" / "best.pt"
    if not run_best.exists():
        raise FileNotFoundError(f"Training finished but missing: {run_best}")
    AB_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_best, out_pt)
    metrics_copy = AB_DIR / f"train_metrics_{metrics_suffix}.json"
    if METRICS_JSON.exists():
        shutil.copy2(METRICS_JSON, metrics_copy)
    logger.info("Saved %s (%d KB)", out_pt, out_pt.stat().st_size // 1024)
    return {
        "weights": str(out_pt.relative_to(ROOT)).replace("\\", "/"),
        "run_dir": f"results/station_a/{run_name}",
        "metrics": str(metrics_copy.relative_to(ROOT)).replace("\\", "/") if metrics_copy.exists() else None,
    }


def _write_manifest(payload: dict) -> Path:
    AB_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Manifest: %s", MANIFEST)
    return MANIFEST


def _pack_output() -> Path:
    import zipfile

    if PACK_ZIP.exists():
        PACK_ZIP.unlink()
    with zipfile.ZipFile(PACK_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in (OUT_8N, OUT_11N, MANIFEST):
            if path.exists():
                zf.write(path, path.relative_to(ROOT).as_posix())
        for extra in AB_DIR.glob("train_metrics_*.json"):
            zf.write(extra, extra.relative_to(ROOT).as_posix())
    logger.info("Pack zip: %s (%d KB)", PACK_ZIP, PACK_ZIP.stat().st_size // 1024)
    return PACK_ZIP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T1-1 8n fine-tune + T1-2 11n A/B in one shot.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-8n", action="store_true", help="Skip 8n fine-tune (resume 11n only)")
    p.add_argument("--skip-11n", action="store_true", help="Skip 11n run")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="Override finetune epochs (smoke: 3)")
    p.add_argument("--smoke", action="store_true", help="Shorthand: --epochs 3 for both runs")
    p.add_argument("--pack", action="store_true", help="Write modelscope_t1_output.zip after training")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = env_override_data_root(load_yaml(args.config))
    finetune_cfg = cfg.get("training", {}).get("finetune", {})
    run_8n_name = finetune_cfg.get("name", "neu_det_finetune_v2")

    _scrub_corrupt_weight_stubs()

    sync_py = ROOT / "station_a_defect" / "scripts" / "sync_data_yaml_path.py"
    logger.info("Syncing data.yaml path for current environment...")
    if subprocess.call([sys.executable, str(sync_py)], cwd=str(ROOT)) != 0:
        logger.error("sync_data_yaml_path failed")
        return 1

    if not args.skip_verify:
        verify_py = ROOT / "station_a_defect" / "scripts" / "verify_dataset.py"
        logger.info("Running verify_dataset...")
        if subprocess.call([sys.executable, str(verify_py)], cwd=str(ROOT)) != 0:
            logger.error("verify_dataset failed — fix data before T1")
            return 1

    epochs_args: list[str] = []
    if args.smoke:
        epochs_args = ["--epochs", "3"]
    elif args.epochs is not None:
        epochs_args = ["--epochs", str(args.epochs)]
    batch_args: list[str] = []
    if args.batch_size is not None:
        batch_args = ["--batch-size", str(args.batch_size)]

    manifest: dict = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform_hint": "local / modelscope / autodl",
        "runs": {},
    }

    try:
        if not args.skip_8n:
            _backup_prod_best()
            rc = _run_train(["--finetune", *epochs_args, *batch_args])
            if rc != 0:
                logger.error("8n fine-tune failed (exit %d)", rc)
                _restore_prod_best()
                return rc
            manifest["runs"]["8n"] = _copy_run_artifact(run_8n_name, OUT_8N, "8n")
            _restore_prod_best()

        if not args.skip_11n:
            _backup_prod_best()
            weights_11n = _resolve_11n_weights()
            rc = _run_train(
                ["--weights", weights_11n, "--name", RUN_11N_NAME, *epochs_args, *batch_args]
            )
            if rc != 0:
                logger.error("11n run failed (exit %d)", rc)
                _restore_prod_best()
                return rc
            manifest["runs"]["11n"] = _copy_run_artifact(RUN_11N_NAME, OUT_11N, "11n")
            _restore_prod_best()

    except FileNotFoundError as exc:
        logger.error("%s", exc)
        _restore_prod_best()
        return 1

    _write_manifest(manifest)
    if args.pack:
        _pack_output()

    logger.info(
        "T1 A/B done. Weights: %s , %s | prod best.pt unchanged (restored from backup)",
        OUT_8N,
        OUT_11N,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
