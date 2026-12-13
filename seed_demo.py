"""
演示数据生成 + 一键灌入平台（用于快速验证完整链路）。

用法（服务需已启动）：
    python seed_demo.py                       # 24 张合成图片，2 类
    python seed_demo.py --count 60 --port 8000

生成内容：随机背景上的圆 / 矩形，同时写出 YOLO txt 标签，
走 `import/directory` 接口导入（等价于用户"本地目录导入"）。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

CLASSES = ["circle", "square"]


def make_dataset(root: Path, count: int, seed: int = 7) -> None:
    rnd = random.Random(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)

    for i in range(count):
        W, H = 480, 360
        bg = tuple(rnd.randint(30, 90) for _ in range(3))
        img = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(img)
        lines = []

        for _ in range(rnd.randint(1, 3)):
            cls = rnd.randint(0, 1)
            if cls == 0:
                r = rnd.randint(26, 64)
                cx = rnd.randint(r + 4, W - r - 4)
                cy = rnd.randint(r + 4, H - r - 4)
                color = (rnd.randint(160, 255), rnd.randint(100, 200), rnd.randint(60, 140))
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
                bw, bh = 2 * r, 2 * r
            else:
                w = rnd.randint(48, 120)
                h = rnd.randint(48, 120)
                x = rnd.randint(4, W - w - 4)
                y = rnd.randint(4, H - h - 4)
                color = (rnd.randint(60, 160), rnd.randint(150, 255), rnd.randint(80, 160))
                draw.rectangle([x, y, x + w, y + h], fill=color)
                cx, cy, bw, bh = x + w / 2, y + h / 2, w, h

            xc = round(cx / W, 6)
            yc = round(cy / H, 6)
            nw = round(bw / W, 6)
            nh = round(bh / H, 6)
            lines.append(f"{cls} {xc} {yc} {nw} {nh}")

        name = f"demo_{i:03d}"
        img.save(root / "images" / f"{name}.jpg", quality=92)
        (root / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (root / "classes.txt").write_text("\n".join(CLASSES), encoding="utf-8")


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_datasets(base: str) -> list[dict]:
    with urllib.request.urlopen(f"{base}/api/datasets", timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("items", [])


def delete_dataset(base: str, ds_id: int) -> None:
    req = urllib.request.Request(f"{base}/api/datasets/{ds_id}", method="DELETE")
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--name", default="demo-shapes")
    ap.add_argument("--keep", action="store_true", help="同名数据集保留，自动加后缀")
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"
    cwd = Path(__file__).resolve().parent

    dst = cwd / "data" / "tmp" / "demo_src"
    shutil.rmtree(dst, ignore_errors=True)
    make_dataset(dst, args.count)
    print(f"[seed] 已生成 {args.count} 张合成图片 -> {dst}")

    name = args.name
    existing = [d for d in list_datasets(base) if d["name"] == name]
    if existing:
        if args.keep:
            name = f"{name}-{len(existing) + 1}"
        else:
            delete_dataset(base, existing[0]["id"])
            print(f"[seed] 已删除同名旧数据集 #{existing[0]['id']}")

    ds = post_json(f"{base}/api/datasets", {"name": name, "description": "合成图形演示数据"})
    print(f"[seed] 数据集 #{ds['id']} {ds['name']}")

    url = (
        f"{base}/api/datasets/{ds['id']}/import/directory"
        f"?path={urllib.request.quote(str(dst))}&recursive=true"
    )
    req = urllib.request.Request(url, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        report = json.loads(resp.read().decode("utf-8"))
    print("[seed] 导入结果:", json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[seed] 打开 {base} 查看数据集 #{ds['id']}")


if __name__ == "__main__":
    main()
