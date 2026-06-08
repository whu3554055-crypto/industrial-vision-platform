#!/usr/bin/env python3
"""打包 Kaggle 上传用 zip：数据集 / 代码 / 权重。

干什么：
  本机一键生成 neu_det_kaggle.zip、ivp_code.zip、best_pt_kaggle.zip、ad_kaggle.zip，
  上传到 Kaggle Dataset 后，按 docs/training/STATION_A_NEU_DET_KAGGLE.md 跑 Notebook。

通俗类比：
  像出远门前的三个行李箱——训练数据、最新代码、旧 best.pt 起点权重，分别打标再 upload。

大概逻辑：
  1. 可选跑 verify_dataset（默认 data 包前检查）
  2. zip 内路径一律 posix（/），避免 Windows Compress-Archive 反斜杠被拒
  3. 写到 repo 根或 --out-dir

产出：neu_det_kaggle.zip、ivp_code.zip、best_pt_kaggle.zip、ad_kaggle.zip（L2）
文档：docs/training/STATION_A_NEU_DET_KAGGLE.md（Phase 1 §3、L1.2 §10、L2 §11）
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("pack_kaggle")

DATA_SRC = ROOT / "data" / "processed" / "neu_det"
AD_SRC = ROOT / "data" / "processed" / "ad"
WEIGHTS_SRC = ROOT / "checkpoints" / "station_a" / "best.pt"

CODE_DIRS = ("ivp", "station_a_defect", "scripts", "deploy", "orchestrator")
CODE_FILES = ("config.yaml", "requirements.txt", "requirements-local-full.txt")
SKIP_PARTS = frozenset({".venv", ".git", "__pycache__", "data", "checkpoints", "results"})


def _write_zip(out: Path, pairs: list[tuple[Path, str]]) -> None:
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in pairs:
            zf.write(src, arc)
    logger.info("Wrote %s (%d files)", out.resolve(), len(pairs))


def pack_data(out_dir: Path) -> Path:
    if not (DATA_SRC / "data.yaml").exists():
        raise FileNotFoundError(f"Missing {DATA_SRC / 'data.yaml'} — run prepare_neu_det.py first")
    pairs: list[tuple[Path, str]] = []
    for f in DATA_SRC.rglob("*"):
        if f.is_file():
            pairs.append((f, f.relative_to(DATA_SRC).as_posix()))
    out = out_dir / "neu_det_kaggle.zip"
    _write_zip(out, pairs)
    return out


def pack_code(out_dir: Path) -> Path:
    pairs: list[tuple[Path, str]] = []
    for dname in CODE_DIRS:
        base = ROOT / dname
        if not base.exists():
            logger.warning("Skip missing dir: %s", base)
            continue
        for f in base.rglob("*"):
            if f.is_file() and not any(part in SKIP_PARTS for part in f.parts):
                pairs.append((f, f.relative_to(ROOT).as_posix()))
    for name in CODE_FILES:
        f = ROOT / name
        if f.exists():
            pairs.append((f, f.as_posix()))
    train_py = ROOT / "station_a_defect" / "scripts" / "train.py"
    if not train_py.exists():
        raise FileNotFoundError(f"Missing {train_py}")
    out = out_dir / "ivp_code.zip"
    _write_zip(out, pairs)
    return out


def pack_weights(out_dir: Path) -> Path:
    if not WEIGHTS_SRC.exists():
        raise FileNotFoundError(f"Missing {WEIGHTS_SRC} — need Phase 1 best.pt for L1.2 fine-tune")
    out = out_dir / "best_pt_kaggle.zip"
    _write_zip(out, [(WEIGHTS_SRC, "best.pt")])
    return out


def pack_ad(out_dir: Path) -> Path:
    ok_dir = AD_SRC / "ok_bank"
    pseudo_dir = AD_SRC / "pseudo_defect"
    if not ok_dir.exists() or not any(ok_dir.glob("*.jpg")):
        raise FileNotFoundError(
            f"Missing {ok_dir} — run prepare_ad_datasets.py first (need ok_bank/*.jpg)"
        )
    pairs: list[tuple[Path, str]] = []
    for sub in ("ok_bank", "pseudo_defect"):
        base = AD_SRC / sub
        if not base.exists():
            logger.warning("Skip missing AD subdir: %s", base)
            continue
        for f in base.rglob("*"):
            if f.is_file():
                pairs.append((f, f.relative_to(AD_SRC).as_posix()))
    out = out_dir / "ad_kaggle.zip"
    _write_zip(out, pairs)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Pack zips for Kaggle Dataset upload.")
    p.add_argument(
        "--target",
        choices=("all", "data", "code", "weights", "ad"),
        default="all",
        help="Which zip(s) to build (default: all = data+code+weights; L2 AD 用 --target ad)",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT, help="Output directory for zip files")
    p.add_argument("--skip-verify", action="store_true", help="Do not run verify_dataset before data zip")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = ("data", "code", "weights") if args.target == "all" else (args.target,)

    if "data" in targets and not args.skip_verify:
        from station_a_defect.scripts import verify_dataset

        logger.info("Running verify_dataset before packing data...")
        rc = verify_dataset.main()
        if rc != 0:
            logger.error("verify_dataset failed — fix data before packing")
            return rc

    built: list[Path] = []
    try:
        if "data" in targets:
            built.append(pack_data(args.out_dir))
        if "code" in targets:
            built.append(pack_code(args.out_dir))
        if "weights" in targets:
            built.append(pack_weights(args.out_dir))
        if "ad" in targets:
            built.append(pack_ad(args.out_dir))
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1

    for path in built:
        logger.info("OK: %s", path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
