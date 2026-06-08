#!/usr/bin/env python3
"""打包魔搭 ModelScope T1 上传用单包 zip（代码 + 数据 + Phase1 权重）。

干什么：
  生成 ivp_t1_modelscope.zip，魔搭 Notebook 解压即用，无需 Git、无需分三个 Dataset。

通俗类比：
  一个行李箱装齐「代码 + NEU 数据 + 起点 best.pt」，上传到魔搭后一条命令开训。

大概逻辑：
  1. 默认先跑 verify_dataset
  2. 打包 ivp/、station_a_defect/、config 等 + data/processed/neu_det + best.pt
  3. 本机拉取 yolo11n.pt 打进 zip（魔搭免下 GitHub）
  4. zip 内路径 posix，解压到任意目录后设 IVP_ROOT 即可

产出：ivp_t1_modelscope.zip（默认在仓库根目录）
文档：docs/training/STATION_A_T1_MODELSCOPE.md
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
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
YOLO11N_CACHE = ROOT / "checkpoints" / "station_a" / "cache" / "yolo11n.pt"
# 国内优先（本机已验证 ghfast + curl --ssl-no-revoke 可下）
YOLO11N_URLS = (
    "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "https://ghps.cc/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "https://mirrors.tuna.tsinghua.edu.cn/github-release/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "https://mirror.ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
)
_MIN_PT_BYTES = 4_000_000

CODE_DIRS = ("ivp", "station_a_defect", "scripts", "deploy", "orchestrator", "config")
CODE_FILES = ("config.yaml", "requirements.txt", "requirements-local-full.txt")
SKIP_PARTS = frozenset({".venv", ".venv-ms", ".git", "__pycache__", "data", "checkpoints", "results"})
PACK_REQUIRED = (
    "station_a_defect/requirements-modelscope.txt",
    "station_a_defect/scripts/bootstrap_modelscope_t1.py",
    "station_a_defect/scripts/run_t1_finetune_ab.py",
    "checkpoints/station_a/best.pt",
    "data/processed/neu_det/data.yaml",
)


def _local_yolo11n_candidates() -> list[Path]:
    home = Path.home()
    return [
        YOLO11N_CACHE,
        ROOT / "yolo11n.pt",
        home / "AppData" / "Roaming" / "Ultralytics" / "weights" / "yolo11n.pt",
        home / "AppData" / "Roaming" / "Ultralytics" / "yolo11n.pt",
    ]


def _copy_valid_yolo11n(src: Path) -> Path:
    YOLO11N_CACHE.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != YOLO11N_CACHE.resolve():
        shutil.copy2(src, YOLO11N_CACHE)
    logger.info("yolo11n from %s (%d KB)", src, YOLO11N_CACHE.stat().st_size // 1024)
    return YOLO11N_CACHE


def _download_curl(url: str, dest: Path) -> bool:
    cmd = [
        "curl.exe",
        "-L",
        "--ssl-no-revoke",
        "-m",
        "180",
        "-o",
        str(dest),
        url,
    ]
    logger.info("curl download: %s", url)
    rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return rc == 0 and dest.exists() and dest.stat().st_size >= _MIN_PT_BYTES


def ensure_yolo11n_cache(*, skip_fetch: bool, manual: Path | None) -> Path | None:
    if manual is not None:
        if not manual.exists() or manual.stat().st_size < _MIN_PT_BYTES:
            raise FileNotFoundError(f"Invalid --yolo11n-path: {manual} (need >=4MB)")
        return _copy_valid_yolo11n(manual)

    for cand in _local_yolo11n_candidates():
        if cand.exists() and cand.stat().st_size >= _MIN_PT_BYTES:
            if cand.resolve() == YOLO11N_CACHE.resolve():
                logger.info("yolo11n cache OK: %s", YOLO11N_CACHE)
                return YOLO11N_CACHE
            return _copy_valid_yolo11n(cand)

    if skip_fetch:
        logger.warning("Skip yolo11n fetch — pack without 11n; ModelScope use --skip-11n")
        return None

    YOLO11N_CACHE.parent.mkdir(parents=True, exist_ok=True)
    for url in YOLO11N_URLS:
        if YOLO11N_CACHE.exists():
            YOLO11N_CACHE.unlink()
        if _download_curl(url, YOLO11N_CACHE):
            logger.info("Cached yolo11n.pt (%d KB) via curl", YOLO11N_CACHE.stat().st_size // 1024)
            return YOLO11N_CACHE

    raise RuntimeError(
        "yolo11n.pt download failed. Manual:\n"
        "  curl.exe -L --ssl-no-revoke -o checkpoints\\station_a\\cache\\yolo11n.pt "
        '"https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"\n'
        "  then re-run pack_modelscope_upload.py"
    )


def collect_pairs(*, yolo11n: Path | None) -> tuple[list[tuple[Path, str]], list[Path]]:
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
    if yolo11n is not None:
        pairs.append((yolo11n, "checkpoints/station_a/cache/yolo11n.pt"))

    return pairs, tmp_cleanup


def pack(out_path: Path, *, yolo11n: Path | None) -> Path:
    pairs, tmp_cleanup = collect_pairs(yolo11n=yolo11n)
    if out_path.exists():
        out_path.unlink()
    arcs = {arc for _, arc in pairs}
    missing_pack = [r for r in PACK_REQUIRED if r not in arcs]
    if missing_pack:
        raise FileNotFoundError(f"Pack incomplete — missing: {missing_pack}")
    if yolo11n is not None and "checkpoints/station_a/cache/yolo11n.pt" not in arcs:
        raise FileNotFoundError("Pack missing bundled yolo11n.pt")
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
    p.add_argument(
        "--skip-fetch-yolo11n",
        action="store_true",
        help="Pack without yolo11n (ModelScope: run_t1 --skip-11n)",
    )
    p.add_argument(
        "--yolo11n-path",
        type=Path,
        default=None,
        help="Use existing yolo11n.pt (browser/curl 下载后指定)",
    )
    args = p.parse_args()

    if not args.skip_verify:
        from station_a_defect.scripts import verify_dataset

        logger.info("Running verify_dataset before pack...")
        if verify_dataset.main() != 0:
            logger.error("verify_dataset failed")
            return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        yolo11n = ensure_yolo11n_cache(skip_fetch=args.skip_fetch_yolo11n, manual=args.yolo11n_path)
        out = pack(args.out_dir / "ivp_t1_modelscope.zip", yolo11n=yolo11n)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    logger.info(
        "Upload ivp_t1_modelscope.zip to ModelScope, unzip, then:\n"
        "  python station_a_defect/scripts/bootstrap_modelscope_t1.py --preflight-only\n"
        "  python station_a_defect/scripts/bootstrap_modelscope_t1.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
