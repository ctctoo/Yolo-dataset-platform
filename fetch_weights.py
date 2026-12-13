"""
下载 YOLO 预训练权重到 weights/（受限网络的救命工具）。

背景：`YOLO("yolo11n.pt")` 默认会去 GitHub Releases 下载，网络受限时训练会在启动阶段失败。
本脚本提前把权重取回来，平台检测到 weights/ 下有同名文件就会直接用本地文件。

用法：
    python fetch_weights.py                     # 默认下 yolo11n.pt
    python fetch_weights.py yolo11n.pt yolo11s.pt
    python fetch_weights.py yolo11n.pt --mirror  # 优先走镜像（国内更快）
    python fetch_weights.py --list              # 看平台支持的模型名
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.services import weights_service  # noqa: E402
from config import settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 YOLO 预训练权重")
    ap.add_argument("models", nargs="*", default=None, help="权重文件名，如 yolo11n.pt")
    ap.add_argument("--mirror", action="store_true", help="优先使用国内镜像")
    ap.add_argument("--timeout", type=float, default=30.0, help="单次请求超时（秒）")
    ap.add_argument("--list", action="store_true", help="列出平台支持的模型名")
    args = ap.parse_args()

    if args.list:
        print("平台支持的模型：")
        for m in settings.ALLOWED_MODELS:
            mark = "✓ 本地已有" if weights_service.find_local(m) else " "
            print(f"  {mark} {m}")
        return 0

    models = args.models or ["yolo11n.pt"]
    ok, fail = 0, 0
    for name in models:
        if not name.lower().endswith(".pt"):
            print(f"[skip] {name} 不是 .pt 权重（.yaml 无需下载）")
            continue
        existing = weights_service.find_local(name)
        if existing:
            print(f"[have] {existing}  ({existing.stat().st_size / 1024 / 1024:.2f} MB)")
            ok += 1
            continue

        print(f"[get ] {name} ...")
        t0 = time.time()
        try:
            path = weights_service.download(Path(name).name, timeout=args.timeout,
                                            mirrors_first=args.mirror)
            print(f"[ok  ] {path}  {path.stat().st_size / 1024 / 1024:.2f} MB  "
                  f"{time.time() - t0:.1f}s")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {name}: {exc}")
            fail += 1

    print(f"\n完成：成功 {ok}，失败 {fail}；目录 {settings.WEIGHTS_DIR}")
    if fail:
        print("提示：可在有网机器上下好 .pt 直接拷到 weights/ 目录，效果等同。")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
