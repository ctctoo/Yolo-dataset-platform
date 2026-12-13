"""
模型推理与结果预览。

功能：用训练产物 best.pt 对一张图做推理，返回
  * 检测框（归一化，与标注同一套坐标）；
  * 叠加了预测框的预览图 URL；
  * 若带 image_id，则顺带给出「预测 vs 标注」的逐图 TP/FP/FN，方便抽样验收。
模型按路径缓存，避免每次请求重新加载权重。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from app import db
from app.services import annotation_service
from app.utils import job_dir
from config import settings

_cache: dict[str, object] = {}
_lock = threading.Lock()
_MAX_CACHE = 3


def load_model(model_path: Path):
    """按「路径 + 修改时间」缓存，重新训练覆盖同名文件时会自动重载。"""
    try:
        mtime = model_path.stat().st_mtime
    except OSError:
        mtime = 0.0
    key = f"{model_path}::{mtime}"
    with _lock:
        if key in _cache:
            return _cache[key]
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        if len(_cache) >= _MAX_CACHE:
            _cache.pop(next(iter(_cache)))
        _cache[key] = model
        return model


def _iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def warmup(model_path: Path) -> float:
    """
    预热：首次 predict 会包含权重加载、线程池/CUDA 初始化，
    不预热的话批量统计的第一张会被放大到秒级，指标失真。
    返回预热耗时（毫秒）。
    """
    import numpy as np

    t0 = time.perf_counter()
    model = load_model(model_path)
    model.predict(source=np.zeros((64, 64, 3), dtype=np.uint8), imgsz=64, verbose=False)
    return round((time.perf_counter() - t0) * 1000, 1)


def predict(
    job_id: int,
    model_path: Path,
    image_path: Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    dataset_id: int | None = None,
    gt_boxes: list[dict] | None = None,
    out_dir: Path | None = None,
) -> dict:
    if not model_path.exists():
        raise ValueError("模型文件不存在，请先完成训练")
    model = load_model(model_path)

    t0 = time.perf_counter()
    results = model.predict(source=str(image_path), conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    r = results[0]

    names = r.names if isinstance(r.names, dict) else {}
    detections = []
    xywhn = r.boxes.xywhn.cpu().numpy() if r.boxes is not None and len(r.boxes) else []
    cls_arr = r.boxes.cls.cpu().numpy() if r.boxes is not None and len(r.boxes) else []
    conf_arr = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else []

    for (xc, yc, w, h), c, cf in zip(xywhn, cls_arr, conf_arr):
        ci = int(c)
        detections.append(
            {
                "class_index": ci,
                "class_name": str(names.get(ci, f"class_{ci}")),
                "conf": round(float(cf), 4),
                "xc": round(float(xc), 6),
                "yc": round(float(yc), 6),
                "w": round(float(w), 6),
                "h": round(float(h), 6),
            }
        )

    # 画框图：ultralytics 自带 plot()，颜色和标签都带好
    preview_path = out_dir or (job_dir(job_id) / "predictions")
    preview_path.mkdir(parents=True, exist_ok=True)
    dest = preview_path / f"{int(time.time() * 1000)}_{image_path.stem}.jpg"
    try:
        import cv2

        annotated = r.plot()  # BGR ndarray
        cv2.imwrite(str(dest), annotated)
        preview_url = annotation_service.media_url(dest)
    except Exception:  # noqa: BLE001  画图失败不影响数值结果
        preview_url = None

    payload: dict = {
        "detections": detections,
        "count": len(detections),
        "elapsed_ms": round(elapsed_ms, 1),
        "preview_url": preview_url,
        "model": Path(model_path).name,
    }

    # 与人工标注对比（简单贪心匹配，IoU 阈值 0.5）
    if gt_boxes is not None and dataset_id is not None:
        classes = {c["id"]: c["name"] for c in db.query_all(
            "SELECT id, name FROM classes WHERE dataset_id = ?", (dataset_id,))}
        gt_named = [
            {"class_name": classes.get(g["class_id"], "?"), "xc": g["xc"], "yc": g["yc"],
             "w": g["w"], "h": g["h"]}
            for g in gt_boxes
        ]
        matched_gt: set[int] = set()
        tp = 0
        for d in detections:
            best_i, best_v = -1, 0.0
            for i, g in enumerate(gt_named):
                if i in matched_gt or g["class_name"] != d["class_name"]:
                    continue
                v = _iou((d["xc"] - d["w"] / 2, d["yc"] - d["h"] / 2, d["w"], d["h"]),
                         (g["xc"] - g["w"] / 2, g["yc"] - g["h"] / 2, g["w"], g["h"]))
                if v > best_v:
                    best_i, best_v = i, v
            if best_i >= 0 and best_v >= 0.5:
                matched_gt.add(best_i)
                tp += 1
        payload["compare"] = {
            "tp": tp,
            "fp": len(detections) - tp,
            "fn": len(gt_named) - tp,
            "gt_count": len(gt_named),
        }
    return payload
