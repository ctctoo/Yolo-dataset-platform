"""
模型推理与结果预览。

功能：用训练产物 best.pt 对一张图做推理，返回
  * 检测框（归一化，与标注同一套坐标）；
  * 叠加了预测框的预览图 URL；
  * 若带 image_id，则顺带给出「预测 vs 标注」的逐图 TP/FP/FN，方便抽样验收。
模型按路径缓存，避免每次请求重新加载权重。
"""
from __future__ import annotations

import re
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


def compare_with_gt(detections: list[dict], gt_named: list[dict], iou_thr: float = 0.5) -> dict:
    """贪心匹配：同类别且 IoU≥阈值算 TP。未匹配的检测=FP，未匹配的标注=FN。"""
    matched: set[int] = set()
    tp = 0
    for d in detections:
        best_i, best_v = -1, 0.0
        for i, g in enumerate(gt_named):
            if i in matched or g["class_name"] != d["class_name"]:
                continue
            v = _iou(
                (d["xc"] - d["w"] / 2, d["yc"] - d["h"] / 2, d["w"], d["h"]),
                (g["xc"] - g["w"] / 2, g["yc"] - g["h"] / 2, g["w"], g["h"]),
            )
            if v > best_v:
                best_i, best_v = i, v
        if best_i >= 0 and best_v >= iou_thr:
            matched.add(best_i)
            tp += 1
    return {"tp": tp, "fp": len(detections) - tp, "fn": len(gt_named) - tp, "gt_count": len(gt_named)}


def _extract(result) -> tuple[list[dict], str | None]:
    """把 ultralytics 的 Results 转成统一的检测列表 + 带框图路径。"""
    names = result.names if isinstance(result.names, dict) else {}
    detections: list[dict] = []
    boxes = getattr(result, "boxes", None)
    if boxes is not None and len(boxes):
        xywhn = boxes.xywhn.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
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
    return detections, names


def _save_plot(result, dest: Path) -> str | None:
    """
    把带框图写到 dest 并返回 URL。
    两个坑都在这儿处理：
      1. 目录可能还不存在（cv2.imwrite 不会自动建目录，且失败只返回 False 不抛异常）；
      2. Windows 下 cv2.imwrite 对含中文的路径可能静默失败 —— 改用 imencode + ndarray.tofile
         （tofile 走 Python 文件 API，Unicode 安全）。
    """
    try:
        import cv2

        dest.parent.mkdir(parents=True, exist_ok=True)
        annotated = result.plot()  # BGR ndarray
        ok, buf = cv2.imencode(".jpg", annotated)
        if not ok:
            return None
        buf.tofile(str(dest))
        if not dest.exists() or dest.stat().st_size == 0:
            return None
        return annotation_service.media_url(dest)
    except Exception:  # noqa: BLE001  画图失败不影响数值结果
        return None


def predict_many(
    model_path: Path,
    paths: list[Path],
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    out_dir: Path | None = None,
    batch: int = 16,
) -> list[dict]:
    """
    批量推理：一次 submit 多张图，ultralytics 内部会拼 batch。
    GPU 下这是唯一能吃到吞吐的方式（逐张调用会被每帧提交开销吃掉 90% 的算力）。
    """
    if not paths:
        return []
    model = load_model(model_path)
    out_dir = out_dir or (job_dir(0) / "predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = model.predict(
        source=[str(p) for p in paths],
        conf=conf, iou=iou, imgsz=imgsz,
        batch=max(1, min(batch, len(paths))),
        verbose=False,
    )
    total_ms = (time.perf_counter() - t0) * 1000
    per_image_ms = total_ms / len(paths)

    out: list[dict] = []
    for path, r in zip(paths, results):
        dets, _ = _extract(r)
        safe = re.sub(r"[^\w\-]+", "_", path.stem)[:48] or "img"
        url = _save_plot(r, out_dir / f"{safe}_pred.jpg")
        out.append(
            {
                "filename": path.name,
                "count": len(dets),
                "detections": dets,
                "elapsed_ms": round(per_image_ms, 1),
                "preview_url": url,
            }
        )
    return out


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
    """单张推理（用于"结果预览"这类交互式场景）。批量场景请用 predict_many。"""
    if not model_path.exists():
        raise ValueError("模型文件不存在，请先完成训练")
    model = load_model(model_path)

    t0 = time.perf_counter()
    results = model.predict(source=str(image_path), conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    r = results[0]

    detections, _names = _extract(r)
    safe_stem = re.sub(r"[^\w\-]+", "_", image_path.stem)[:48] or "img"
    dest = (out_dir or (job_dir(job_id) / "predictions")) / f"{int(time.time() * 1000)}_{safe_stem}.jpg"
    preview_url = _save_plot(r, dest)

    payload: dict = {
        "detections": detections,
        "count": len(detections),
        "elapsed_ms": round(elapsed_ms, 1),
        "preview_url": preview_url,
        "model": Path(model_path).name,
    }

    if gt_boxes is not None and dataset_id is not None:
        classes = {c["id"]: c["name"] for c in db.query_all(
            "SELECT id, name FROM classes WHERE dataset_id = ?", (dataset_id,))}
        gt_named = [
            {"class_name": classes.get(g["class_id"], "?"), "xc": g["xc"], "yc": g["yc"],
             "w": g["w"], "h": g["h"]}
            for g in gt_boxes
        ]
        payload["compare"] = compare_with_gt(detections, gt_named)
    return payload
