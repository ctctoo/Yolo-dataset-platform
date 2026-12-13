"""
数据目录清理工具（只清运行产物，不碰数据集图片/标注/权重）。

清理四类东西：
  1. 孤儿任务目录  data/jobs/{id}        —— DB 里已没有这个任务
  2. 孤儿数据集目录 data/datasets/{id}   —— DB 里已没有这个数据集
  3. 临时预览图    jobs/{id}/predictions —— 每点一次「运行推理」就多一张，只保留最近 N 张
  4. 空目录

默认是**预览模式**，只打印不删除；确认后加 --apply。

    python tools/cleanup.py                 # 看看能清出多少
    python tools/cleanup.py --apply         # 执行
    python tools/cleanup.py --keep 20 --apply
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import settings  # noqa: E402


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    ap = argparse.ArgumentParser(description="清理 data/ 下的孤儿目录与临时预览图")
    ap.add_argument("--apply", action="store_true", help="真正执行删除（默认只预览）")
    ap.add_argument("--keep", type=int, default=10, help="每个任务保留最近 N 张临时预览图")
    ap.add_argument("--skip-orphans", action="store_true", help="跳过孤儿目录清理")
    args = ap.parse_args()

    db_path = settings.DB_PATH
    if not db_path.exists():
        print(f"[error] 找不到数据库 {db_path}")
        return 2

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    job_ids = {r["id"] for r in conn.execute("SELECT id FROM jobs")}
    ds_ids = {r["id"] for r in conn.execute("SELECT id FROM datasets")}
    conn.close()

    mode = "执行" if args.apply else "预览（加 --apply 才会真正删除）"
    print("=" * 66)
    print(f" 清理模式：{mode}")
    print(f" 数据库：{len(job_ids)} 个任务 / {len(ds_ids)} 个数据集")
    print("=" * 66)

    freed = 0
    removed_items = 0

    # ---- 1) 孤儿任务目录
    if not args.skip_orphans and settings.JOBS_DIR.exists():
        orphans = [
            d for d in settings.JOBS_DIR.iterdir()
            if d.is_dir() and d.name.isdigit() and int(d.name) not in job_ids
        ]
        if orphans:
            print("\n[孤儿任务目录]")
            for d in sorted(orphans, key=lambda p: int(p.name)):
                size = dir_size(d)
                freed += size
                removed_items += 1
                print(f"  - jobs/{d.name:<6} {human(size):>9}")
                if args.apply:
                    shutil.rmtree(d, ignore_errors=True)

    # ---- 2) 孤儿数据集目录
    if not args.skip_orphans and settings.DATASETS_DIR.exists():
        orphans = [
            d for d in settings.DATASETS_DIR.iterdir()
            if d.is_dir() and d.name.isdigit() and int(d.name) not in ds_ids
        ]
        if orphans:
            print("\n[孤儿数据集目录]")
            for d in sorted(orphans, key=lambda p: int(p.name)):
                size = dir_size(d)
                freed += size
                removed_items += 1
                print(f"  - datasets/{d.name:<6} {human(size):>9}  ← 整个数据集（图片/标注）")
                if args.apply:
                    shutil.rmtree(d, ignore_errors=True)

    # ---- 3) 临时预览图（长期任务才留，避免无限增长）
    pre_total = 0
    pre_files = 0
    if settings.JOBS_DIR.exists():
        rows = []
        for d in settings.JOBS_DIR.iterdir():
            if not (d.is_dir() and d.name.isdigit()):
                continue
            p = d / "predictions"
            if not p.is_dir():
                continue
            files = sorted(p.glob("*.jpg"), key=lambda f: f.stat().st_mtime, reverse=True)
            stale = files[args.keep:]
            if stale:
                rows.append((d.name, len(files), stale))
        if rows:
            print(f"\n[临时预览图]（每个任务保留最近 {args.keep} 张）")
            for name, total_n, stale in rows:
                size = sum(f.stat().st_size for f in stale)
                pre_total += size
                pre_files += len(stale)
                print(f"  - jobs/{name:<6} 共 {total_n} 张，清理 {len(stale)} 张 {human(size):>8}")
                if args.apply:
                    for f in stale:
                        f.unlink(missing_ok=True)
    freed += pre_total

    # ---- 4) 空目录
    empties = []
    if settings.JOBS_DIR.exists():
        for p in sorted(settings.JOBS_DIR.rglob("*"), key=lambda x: len(str(x)), reverse=True):
            if p.is_dir() and not any(p.iterdir()):
                empties.append(p)
    if empties:
        print(f"\n[空目录] {len(empties)} 个")
        for p in empties[:10]:
            print(f"  - {p.relative_to(settings.DATA_DIR)}")
        if len(empties) > 10:
            print(f"  ... 还有 {len(empties) - 10} 个")
        if args.apply:
            for p in empties:
                try:
                    p.rmdir()
                except OSError:
                    pass

    print("\n" + "-" * 66)
    if freed == 0 and not empties:
        print(" 没有需要清理的内容 ✓")
        return 0
    print(f" 可释放：{human(freed)}（{removed_items} 个目录 + {pre_files} 张预览图）")
    print(" 已执行删除 ✓" if args.apply else " 这是预览结果，加 --apply 执行删除")
    return 0


if __name__ == "__main__":
    sys.exit(main())
