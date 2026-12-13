"""
用训练好的权重跑推理（独立于 Web 平台，可直接部署到现场）。

支持的数据源：
    单张图片      --source demo.jpg
    图片文件夹    --source D:/images
    视频文件      --source demo.mp4
    摄像头        --source 0
    RTSP 流       --source rtsp://user:pwd@ip:554/stream

示例：
    # 1) 用 Web 平台上第 4 号任务的模型跑一张图
    python predict.py --model job:4 --source demo.jpg

    # 2) 跑整个文件夹，保存标注图 + JSON/CSV，指定阈值与类别
    python predict.py --model weights/best.pt --source D:/imgs --conf 0.4 \
        --save-json out.json --csv out.csv

    # 3) 视频（每 2 帧处理一次）并输出带框 mp4
    python predict.py --model weights/best.pt --source demo.mp4 --stride 2

    # 4) 实时摄像头演示（按 q 退出）
    python predict.py --model weights/best.pt --source 0

    # 5) 纯测速：50 张图统计 FPS
    python predict.py --model weights/best.pt --source D:/imgs --benchmark 50 --no-show
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import settings  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}


# ------------------------------------------------------------------ 参数
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="YOLO 模型推理 / 部署运行器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("-m", "--model", required=True,
                    help="权重路径（best.pt），或 job:<id> 复用平台某次训练结果")
    ap.add_argument("-s", "--source", required=True,
                    help="图片 / 文件夹 / 视频 / 摄像头序号(0) / RTSP URL")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值（默认 0.45）")
    ap.add_argument("--imgsz", type=int, default=640, help="推理分辨率（默认 640）")
    ap.add_argument("--device", default="auto", help="auto / cpu / 0")
    ap.add_argument("--classes", default="", help="只保留指定类别，逗号分隔，如 person,helmet")
    ap.add_argument("-o", "--out", default=str(BASE_DIR / "runs" / "predict"),
                    help="输出目录（默认 runs/predict）")
    ap.add_argument("--stride", type=int, default=1, help="视频跳帧间隔（默认 1=每帧）")
    ap.add_argument("--max-frames", type=int, default=0, help="视频最多处理帧数，0=不限")
    ap.add_argument("--benchmark", type=int, default=0, help="只测速：处理 N 张后输出 FPS")
    ap.add_argument("--no-show", action="store_true", help="不弹窗显示（服务器/无桌面环境）")
    ap.add_argument("--no-save-img", action="store_true", help="不保存带框图（只出数据）")
    ap.add_argument("--save-txt", action="store_true", help="同时保存 YOLO 格式 txt")
    ap.add_argument("--save-json", default="", help="把检测结果写成 JSON 文件")
    ap.add_argument("--csv", default="", help="把检测结果写成 CSV 文件")
    return ap.parse_args()


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def resolve_model(model_arg: str) -> Path:
    """支持 job:<id>：直接复用平台训练产物。"""
    if model_arg.startswith("job:"):
        import sqlite3

        job_id = int(model_arg.split(":", 1)[1])
        conn = sqlite3.connect(settings.DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT model_path FROM jobs WHERE id = ?", (job_id,)).fetchone()
        conn.close()
        if not row or not row["model_path"]:
            raise SystemExit(f"[error] 任务 {job_id} 没有可用模型")
        return Path(row["model_path"])

    path = Path(model_arg).expanduser()
    if path.is_file():
        return path
    local = settings.WEIGHTS_DIR / path.name
    if local.is_file():
        return local
    raise SystemExit(f"[error] 找不到权重文件：{model_arg}（也可用 --model job:<id>）")


def collect_images(source: str) -> list[Path]:
    p = Path(source).expanduser()
    if p.is_dir():
        return sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
    return [p]


# ------------------------------------------------------------------ 输出
class Recorder:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.rows: list[dict] = []
        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.saved = 0

    def add(self, name: str, dets: list[dict]) -> None:
        for d in dets:
            self.rows.append({"file": name, **d})

    def save_image(self, name: str, annotated) -> None:
        if self.args.no_save_img:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.out_dir / f"{Path(name).stem}_pred.jpg"), annotated)
        self.saved += 1

    def save_label(self, name: str, dets: list[dict]) -> None:
        if not self.args.save_txt:
            return
        lines = [f"{d['class_index']} {d['xc']:.6f} {d['yc']:.6f} {d['w']:.6f} {d['h']:.6f}"
                 for d in dets]
        (self.out_dir / "labels").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "labels" / f"{Path(name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )

    def flush(self) -> None:
        if self.args.save_json:
            out = Path(self.args.save_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(self.rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[out] JSON -> {out}")
        if self.args.csv:
            out = Path(self.args.csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=["file", "class_index", "class_name", "conf", "xc", "yc", "w", "h"])
                w.writeheader()
                w.writerows(self.rows)
            print(f"[out] CSV  -> {out}")
        if self.saved:
            print(f"[out] 标注图 {self.saved} 张 -> {self.out_dir}")


def to_dets(result, keep: set[int] | None) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    names = result.names if isinstance(result.names, dict) else {}
    xywhn = boxes.xywhn.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    out = []
    for (xc, yc, w, h), c, cf in zip(xywhn, cls, conf):
        ci = int(c)
        if keep and ci not in keep:
            continue
        out.append({
            "class_index": ci,
            "class_name": str(names.get(ci, f"class_{ci}")),
            "conf": round(float(cf), 4),
            "xc": round(float(xc), 6), "yc": round(float(yc), 6),
            "w": round(float(w), 6), "h": round(float(h), 6),
        })
    return out


def print_dets(name: str, dets: list[dict], ms: float) -> None:
    print(f"\n{name}  ({len(dets)} 个目标, {ms:.0f} ms)")
    for d in dets[:12]:
        print(f"   - {d['class_name']:<12} conf={d['conf']:.3f}  "
              f"center=({d['xc']:.3f},{d['yc']:.3f}) size=({d['w']:.3f}x{d['h']:.3f})")
    if len(dets) > 12:
        print(f"   ... 还有 {len(dets) - 12} 个")


# ------------------------------------------------------------------ 主流程
def main() -> int:
    args = parse_args()
    model_path = resolve_model(args.model)
    device = resolve_device(args.device)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[error] 未安装 ultralytics，请先 pip install ultralytics")
        return 2

    print(f"[init] model={model_path}  device={device}  conf={args.conf}  iou={args.iou}  imgsz={args.imgsz}")
    model = YOLO(str(model_path))
    names = model.names if isinstance(model.names, dict) else {}
    print(f"[init] 类别({len(names)}): {', '.join(str(names[i]) for i in sorted(names))}")

    keep: set[int] | None = None
    if args.classes:
        wanted = {c.strip() for c in args.classes.split(",") if c.strip()}
        keep = {i for i, n in names.items() if str(n) in wanted}
        if not keep:
            print(f"[warn] 指定的类别不在模型里：{wanted}")
        else:
            print(f"[init] 只保留类别：{sorted(names[i] for i in keep)}")

    src = args.source
    is_camera = src.isdigit()
    is_stream = src.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    is_video = is_stream or is_camera or Path(src).suffix.lower() in VIDEO_EXTS

    recorder = Recorder(args)
    t_all = time.perf_counter()
    frames = 0

    if is_video:
        cap = cv2.VideoCapture(int(src) if is_camera else src)
        if not cap.isOpened():
            print(f"[error] 无法打开视频源：{src}")
            return 3
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[init] 视频源 {w}x{h} @ {fps:.1f}fps  stride={args.stride}")

        writer = None
        if not is_camera and not is_stream:
            out_video = recorder.out_dir / f"{Path(src).stem}_pred.mp4"
            writer = cv2.VideoWriter(
                str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                max(1.0, (fps or 25) / max(1, args.stride)), (w, h),
            )
            print(f"[init] 输出视频 -> {out_video}")

        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, args.stride) == 0:
                    t0 = time.perf_counter()
                    result = model.predict(source=frame, conf=args.conf, iou=args.iou,
                                           imgsz=args.imgsz, device=device, verbose=False)[0]
                    ms = (time.perf_counter() - t0) * 1000
                    dets = to_dets(result, keep)
                    name = f"frame_{idx:06d}"
                    recorder.add(name, dets)
                    annotated = result.plot()
                    if writer:
                        writer.write(annotated)
                    # 视频模式每 30 帧存一张样张即可，避免输出几百张图
                    if frames % 30 == 0:
                        recorder.save_image(name, annotated)
                    frames += 1
                    if not args.no_show:
                        cv2.imshow("YOLO", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            print("[run] 用户中断")
                            break
                    if frames % 10 == 0:
                        print(f"   ... 已处理 {frames} 帧, 最近 {ms:.0f} ms/帧")
                    if args.max_frames and frames >= args.max_frames:
                        break
                idx += 1
        finally:
            cap.release()
            if writer:
                writer.release()
            if not args.no_show:
                cv2.destroyAllWindows()
    else:
        images = collect_images(src)
        if not images:
            print(f"[error] 没有找到图片：{src}")
            return 3
        if args.benchmark:
            images = images[: args.benchmark]
        print(f"[init] 图片 {len(images)} 张")
        for i, path in enumerate(images, 1):
            if not path.exists():
                print(f"[skip] 文件不存在：{path}")
                continue
            t0 = time.perf_counter()
            result = model.predict(source=str(path), conf=args.conf, iou=args.iou,
                                   imgsz=args.imgsz, device=device, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
            dets = to_dets(result, keep)
            recorder.add(path.name, dets)
            annotated = result.plot()
            recorder.save_image(path.name, annotated)
            recorder.save_label(path.name, dets)
            frames += 1
            if not args.benchmark:
                print_dets(path.name, dets, ms)
                if not args.no_show:
                    cv2.imshow("YOLO", annotated)
                    if cv2.waitKey(0) & 0xFF == ord("q"):
                        break
        if not args.no_show and not args.benchmark:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - t_all
    recorder.flush()

    print("\n" + "=" * 56)
    print(f" 处理帧/图: {frames}    总耗时: {wall:.2f}s    平均: {wall / frames * 1000:.1f} ms" if frames
          else " 没有处理任何输入")
    if wall > 0 and frames:
        print(f" 吞吐: {frames / wall:.2f} FPS   检测框总数: {len(recorder.rows)}")
    if recorder.rows:
        from collections import Counter

        cc = Counter(r["class_name"] for r in recorder.rows)
        print(" 类别分布: " + ", ".join(f"{k}={v}" for k, v in cc.most_common()))
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
