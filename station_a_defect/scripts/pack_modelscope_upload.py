#!/usr/bin/env python3
"""打包魔搭 ModelScope T1 上传用单包 zip（代码 + 数据 + Phase1 权重）。

干什么：
  生成 ivp_t1_modelscope.zip，魔搭 Notebook 解压即用，无需 Git、无需分三个 Dataset。

通俗类比：
  一个行李箱装齐「代码 + NEU 数据 + 起点 best.pt」，上传到魔搭后一条命令开训。

大概逻辑：
  1. 默认先跑 verify_dataset
  2. 打包 ivp/、station_a_defect/、config 等 + data/processed/neu_det + best.pt
  3. zip 内路径 posix，解压到任意目录后设 IVP_ROOT 即可

产出：ivp_t1_modelscope.zip（默认在仓库根目录）
文档：docs/training/STATION_A_T1_MODELSCOPE.md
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

logger = setup_logger("pack_modelscope")

DATA_SRC = ROOT / "data" / "processed" / "neu_det"
WEIGHTS_SRC = ROOT / "checkpoints" / "station_a" / "best.pt"

CODE_DIRS = ("ivp", "station_a_defect", "scripts", "deploy", "orchestrator", "config")
CODE_FILES = ("config.yaml", "requirements.txt", "requirements-local-full.txt")
SKIP_PARTS = frozenset({".venv", ".git", "__pycache__", "data", "checkpoints", "results"})


def collect_pairs() -> tuple[list[tuple[Path, str]], list[Path]]:
    pairs: list[tuple[Path, str]] = []
    tmp_cleanup: list[Path] = []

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

    if not (DATA_SRC / "data.yaml").exists():
        raise FileNotFoundError(f"Missing {DATA_SRC / 'data.yaml'} — run prepare_neu_det.py first")
    import tempfile

    import yaml

    for f in DATA_SRC.rglob("*"):
        if not f.is_file():
            continue
        arc = f.relative_to(ROOT).as_posix()
        if f.name == "data.yaml" and f.parent == DATA_SRC:
            meta = yaml.safe_load(f.read_text(encoding="utf-8"))
            meta["path"] = "."
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".yaml") as tmp:
                yaml.dump(meta, tmp, allow_unicode=True, default_flow_style=False)
                tmp_path = Path(tmp.name)
            tmp_cleanup.append(tmp_path)
            pairs.append((tmp_path, arc))
            logger.info("Packed portable data.yaml with path='.'")
            continue
        pairs.append((f, arc))

    if not WEIGHTS_SRC.exists():
        raise FileNotFoundError(f"Missing {WEIGHTS_SRC} — need Phase 1 best.pt")
    pairs.append((WEIGHTS_SRC, "checkpoints/station_a/best.pt"))

    return pairs, tmp_cleanup


def pack(out_path: Path) -> Path:
    pairs, tmp_cleanup = collect_pairs()
    if out_path.exists():
        out_path.unlink()
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in pairs:
            zf.write(src, arc)
    for t in tmp_cleanup:
        t.unlink(missing_ok=True)
    logger.info("Wrote %s (%d files, %d KB)", out_path.resolve(), len(pairs), out_path.stat().st_size // 1024)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Pack single zip for ModelScope T1 upload.")
    p.add_argument("--out-dir", type=Path, default=ROOT, help="Output directory")
    p.add_argument("--skip-verify", action="store_true")
    args = p.parse_args()

    if not args.skip_verify:
        from station_a_defect.scripts import verify_dataset

        logger.info("Running verify_dataset before pack...")
        if verify_dataset.main() != 0:
            logger.error("verify_dataset failed")
            return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        out = pack(args.out_dir / "ivp_t1_modelscope.zip")
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Upload this file to ModelScope Notebook, then run bootstrap_modelscope_t1.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
