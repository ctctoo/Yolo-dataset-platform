"""
模型运行服务（把训练好的 best.pt 真正跑起来）。

三种运行形态，共用同一套结果落盘与聚合逻辑：
  1) 数据集批量：挑数据集里的图片跑，可与人工标注做 TP/FP/FN 对比；
  2) 上传图片：拖几张新图进来直接跑；
  3) 视频：逐帧推理（自动跳帧以控制耗时），输出带框的 mp4。

每次运行都：
  * 新建独立目录 jobs/{job_id}/runs/{时间戳}_{类型}/，并发不可互相覆盖；
  * 输出 annotated 图/视频 + results.json + results.csv；
  * 写一条 runs 记录，可回看、可打包下载。

为什么不做成异步任务队列：单机场景一次批量通常几十秒内，
同步返回能让前端直接拿到结果；耗时更长的请用 predict.py CLI（支持摄像头/长视频）。
"""
from __future__ import annotations

import csv
import json
import math
import time
import zipfile
from collections import Counter
from datetime import datetime
from urllib.parse import quote
from pathlib import Path

from app import db
from app.services import inference_service
from app.utils import images_dir, job_dir, normalize_image
from config import settings

MAX_BATCH_IMAGES = 200          # 单次批量上限，超过请用 CLI
MAX_VIDEO_MB = 300
MAX_VIDEO_FRAMES = 1200         # 单次视频推理的处理上限（超出自动跳帧）


# ------------------------------------------------------------------ 模型清单
def list_models(dataset_id: int | None = None) -> list[dict]:
    sql = """SELECT j.id, j.name, j.model, j.dataset_id, j.best_map, j.total_epochs,
                    j.model_path, j.finished_at, d.name AS dataset_name
             FROM jobs j JOIN datasets d ON d.id = j.dataset_id
             WHERE j.status = 'succeeded' AND j.model_path IS NOT NULL"""
    params: list = []
    if dataset_id:
        sql += " AND j.dataset_id = ?"
        params.append(dataset_id)
    sql += " ORDER BY j.id DESC"

    out = []
    for r in db.query_all(sql, params):
        path = Path(r["model_path"])
        if not path.exists():
            continue
        names = [
            c["name"]
            for c in db.query_all(
                "SELECT name FROM classes WHERE dataset_id = ? ORDER BY id", (r["dataset_id"],)
            )
        ]
        size_mb = round(path.stat().st_size / 1024 / 1024, 2)
        out.append(
            {
                "job_id": r["id"],
                "name": r["name"],
                "model": r["model"],
                "dataset_id": r["dataset_id"],
                "dataset_name": r["dataset_name"],
                "best_map": r["best_map"],
                "epochs": r["total_epochs"],
                "finished_at": r["finished_at"],
                "classes": names,
                "size_mb": size_mb,
                "download_url": f"/api/jobs/{r['id']}/model",
            }
        )
    return out


def _require_model(job_id: int) -> tuple[dict, Path]:
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise KeyError("任务不存在")
    if job["status"] != "succeeded" or not job["model_path"]:
        raise ValueError("该任务还没有可用的模型（需训练成功）")
    path = Path(job["model_path"])
    if not path.exists():
        raise ValueError("模型文件已丢失，请重新训练或恢复 weights/best.pt")
    return job, path


# ------------------------------------------------------------------ 运行记录
def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def new_run_dir(job_id: int, kind: str) -> tuple[str, Path]:
    stamp = _now()
    out = job_dir(job_id) / "runs" / f"{stamp}_{kind}"
    n = 1
    while out.exists():
        n += 1
        out = job_dir(job_id) / "runs" / f"{stamp}_{kind}{n}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    return out.name, out


def _summarize(records: list[dict], kg: str = "image") -> dict:
    class_counts = Counter()
    for rec in records:
        for d in rec.get("detections", []):
            class_counts[d["class_name"]] += 1
    dets = sum(r.get("count", 0) for r in records)
    elapsed = sum(r.get("elapsed_ms", 0) for r in records)
    with_det = sum(1 for r in records if r.get("count", 0) > 0)
    return {
        "images": len(records),
        "with_detection": with_det,
        "detections": dets,
        "class_counts": dict(class_counts.most_common()),
        "avg_ms": round(elapsed / len(records), 1) if records else 0,
        "total_ms": round(elapsed, 1),
        "fps": round(1000 / (elapsed / len(records)), 1) if records and elapsed else None,
        "kind": kg,
    }


def _write_outputs(out: Path, records: list[dict], summary: dict, params: dict) -> None:
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "params": params, "items": records},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "class", "conf", "xc", "yc", "w", "h"])
        for rec in records:
            name = rec.get("filename") or rec.get("frame")
            if not rec["detections"]:
                writer.writerow([name, "", "", "", "", "", ""])
            for d in rec["detections"]:
                writer.writerow([name, d["class_name"], d["conf"], d["xc"], d["yc"], d["w"], d["h"]])


def _insert_run(job_id: int, kind: str, label: str, params: dict, out: Path,
                summary: dict) -> int:
    return db.insert(
        """INSERT INTO runs(job_id, kind, label, params, summary, out_dir,
                            image_count, det_count, created_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            job_id, kind, label, db.dumps(params), db.dumps(summary), str(out),
            int(summary.get("images", 0)), int(summary.get("detections", 0)), db.now_iso(),
        ),
    )


def list_runs(job_id: int | None = None, dataset_id: int | None = None, limit: int = 50) -> list[dict]:
    sql = """SELECT r.*, j.name AS job_name, j.dataset_id, d.name AS dataset_name
             FROM runs r JOIN jobs j ON j.id = r.job_id JOIN datasets d ON d.id = j.dataset_id"""
    where, params = [], []
    if job_id:
        where.append("r.job_id = ?")
        params.append(job_id)
    if dataset_id:
        where.append("j.dataset_id = ?")
        params.append(dataset_id)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY r.id DESC LIMIT ?"
    params.append(limit)

    rows = db.query_all(sql, params)
    for r in rows:
        r["params"] = db.loads(r["params"], {})
        r["summary"] = db.loads(r["summary"], {})
    return rows


def get_run(run_id: int) -> dict:
    row = db.query_one(
        """SELECT r.*, j.name AS job_name, d.name AS dataset_name, j.model
           FROM runs r JOIN jobs j ON j.id = r.job_id JOIN datasets d ON d.id = j.dataset_id
           WHERE r.id = ?""",
        (run_id,),
    )
    if not row:
        raise KeyError("运行记录不存在")
    row["params"] = db.loads(row["params"], {})
    row["summary"] = db.loads(row["summary"], {})
    out = Path(row["out_dir"])
    data = {}
    if (out / "results.json").exists():
        data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    row["items"] = data.get("items", [])
    video = next(out.glob("*.mp4"), None)
    if video:
        row["video_url"] = media_url(video)
    return row


def media_url(path: Path) -> str:
    rel = path.relative_to(settings.DATA_DIR).as_posix()
    return "/media/" + quote(rel)


# ------------------------------------------------------------------ 入口 1：数据集图片
def run_dataset_images(
    job_id: int,
    image_ids: list[int] | None = None,
    split: str = "all",
    limit: int = 24,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> dict:
    job, model_path = _require_model(job_id)
    ds_id = job["dataset_id"]

    if image_ids:
        placeholders = ",".join("?" * len(image_ids))
        rows = db.query_all(
            f"""SELECT * FROM images WHERE dataset_id = ? AND id IN ({placeholders})
                ORDER BY sort_index, id""",
            (ds_id, *image_ids),
        )
    else:
        sql = "SELECT * FROM images WHERE dataset_id = ?"
        params: list = [ds_id]
        if split and split != "all":
            sql += " AND split = ?"
            params.append(split)
        sql += " ORDER BY sort_index, id LIMIT ?"
        params.append(max(1, min(limit, MAX_BATCH_IMAGES)))
        rows = db.query_all(sql, params)

    if not rows:
        raise ValueError("没有可运行的图片，请检查筛选条件")
    if len(rows) > MAX_BATCH_IMAGES:
        raise ValueError(f"单次最多运行 {MAX_BATCH_IMAGES} 张，更多请用 predict.py CLI")

    name, out = new_run_dir(job_id, "images")
    params = {"conf": conf, "iou": iou, "imgsz": imgsz, "split": split, "limit": limit}
    load_ms = inference_service.warmup(model_path)

    # 只保留真实存在的图片，保持 rows 与 paths 一一对应
    targets = [(r, images_dir(ds_id) / r["filename"]) for r in rows]
    targets = [(r, p) for r, p in targets if p.exists()]
    paths = [p for _r, p in targets]

    # 一次提交整批：ultralytics 内部拼 batch，GPU/CPU 都能吃到吞吐
    batch = 16 if len(paths) >= 16 else max(1, len(paths))
    try:
        preds = inference_service.predict_many(
            model_path, paths, conf=conf, iou=iou, imgsz=imgsz,
            out_dir=out / "images", batch=batch,
        )
    except Exception:  # noqa: BLE001  批量失败时退回逐张，保证不整批丢结果
        preds = [
            inference_service.predict(job_id, model_path, p, conf=conf, iou=iou,
                                      imgsz=imgsz, out_dir=out / "images")
            for p in paths
        ]

    classes = {c["id"]: c["name"] for c in db.query_all(
        "SELECT id, name FROM classes WHERE dataset_id = ?", (ds_id,))}
    records: list[dict] = []
    for (r, _src), pred in zip(targets, preds):
        gt = db.query_all(
            "SELECT class_id, xc, yc, w, h FROM annotations WHERE image_id = ?", (r["id"],)
        )
        rec = {
            "id": r["id"],
            "filename": r["filename"],
            "width": r["width"],
            "height": r["height"],
            "count": pred["count"],
            "detections": pred["detections"],
            "elapsed_ms": pred["elapsed_ms"],
            "preview_url": pred["preview_url"],
        }
        gt_named = [
            {"class_name": classes.get(g["class_id"], "?"), "xc": g["xc"], "yc": g["yc"],
             "w": g["w"], "h": g["h"]}
            for g in gt
        ]
        if gt_named:
            rec["compare"] = inference_service.compare_with_gt(pred["detections"], gt_named)
        records.append(rec)

    summary = _summarize(records)
    summary["model_load_ms"] = load_ms
    summary["batch_size"] = batch
    if any(rec.get("compare") for rec in records):
        tp = sum(rec["compare"]["tp"] for rec in records if rec.get("compare"))
        fp = sum(rec["compare"]["fp"] for rec in records if rec.get("compare"))
        fn = sum(rec["compare"]["fn"] for rec in records if rec.get("compare"))
        summary["compare"] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        }

    _write_outputs(out, records, summary, params)
    run_id = _insert_run(job_id, "images", f"数据集 {len(records)} 张", params, out, summary)

    return {
        "run_id": run_id,
        "job_id": job_id,
        "kind": "images",
        "out_dir": str(out),
        "summary": summary,
        "items": records,
        "download_url": f"/api/runs/{run_id}/download",
    }



# ------------------------------------------------------------------ 入口 2：上传图片
def run_uploads(
    job_id: int,
    files: list[tuple[str, bytes]],
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> dict:
    _job, model_path = _require_model(job_id)
    if not files:
        raise ValueError("没有收到图片")
    if len(files) > MAX_BATCH_IMAGES:
        raise ValueError(f"单次最多 {MAX_BATCH_IMAGES} 张")

    name, out = new_run_dir(job_id, "upload")
    params = {"conf": conf, "iou": iou, "imgsz": imgsz}
    load_ms = inference_service.warmup(model_path)

    records: list[dict] = []
    targets: list[tuple[str, Path]] = []
    for fname, raw in files:
        try:
            data, _w, _h, ext = normalize_image(raw)
        except ValueError as exc:
            records.append({"filename": fname, "count": 0, "detections": [],
                            "elapsed_ms": 0, "error": str(exc)})
            continue
        safe = f"{Path(fname).stem}{ext}"
        (out / "uploads").mkdir(parents=True, exist_ok=True)
        target = out / "uploads" / safe
        target.write_bytes(data)
        targets.append((fname, target))

    batch = 16 if len(targets) >= 16 else max(1, len(targets))
    try:
        preds = inference_service.predict_many(
            model_path, [t for _f, t in targets], conf=conf, iou=iou, imgsz=imgsz,
            out_dir=out / "images", batch=batch,
        )
    except Exception:  # noqa: BLE001
        preds = [
            inference_service.predict(job_id, model_path, t, conf=conf, iou=iou,
                                      imgsz=imgsz, out_dir=out / "images")
            for _f, t in targets
        ]

    for (fname, _t), pred in zip(targets, preds):
        records.append({
            "filename": fname,
            "count": pred["count"],
            "detections": pred["detections"],
            "elapsed_ms": pred["elapsed_ms"],
            "preview_url": pred["preview_url"],
        })

    summary = _summarize(records)
    summary["model_load_ms"] = load_ms
    summary["batch_size"] = batch
    _write_outputs(out, records, summary, params)
    run_id = _insert_run(job_id, "upload", f"上传 {len(files)} 张", params, out, summary)
    return {
        "run_id": run_id,
        "job_id": job_id,
        "kind": "upload",
        "summary": summary,
        "items": records,
        "download_url": f"/api/runs/{run_id}/download",
    }



# ------------------------------------------------------------------ 入口 3：视频
def run_video(
    job_id: int,
    payload: bytes,
    filename: str = "video.mp4",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    stride: int | None = None,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> dict:
    """逐帧推理并输出带框视频。stride=None 时按 max_frames 自动跳帧。"""
    import cv2

    _require_model(job_id)
    if len(payload) > MAX_VIDEO_MB * 1024 * 1024:
        raise ValueError(f"视频超过 {MAX_VIDEO_MB}MB 上限，请用 predict.py CLI 处理")
    if not payload:
        raise ValueError("视频内容为空")

    name, out = new_run_dir(job_id, "video")
    src_path = out / f"input{Path(filename).suffix or '.mp4'}"
    src_path.write_bytes(payload)

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError("视频无法解码（编码格式不支持？建议转为 H.264 mp4）")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width == 0 or height == 0:
        cap.release()
        raise ValueError("无法读取视频分辨率")

    step = int(stride) if stride else max(1, math.ceil(total / max_frames)) if total else 1
    out_fps = max(1.0, round(fps / step, 2))

    dst_path = out / "annotated.mp4"
    writer = cv2.VideoWriter(str(dst_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("无法创建输出视频（缺少 mp4v 编码支持）")

    _, model_path = _require_model(job_id)
    model = inference_service.load_model(model_path)
    load_ms = inference_service.warmup(model_path)

    processed = 0
    idx = 0
    elapsed_total = 0.0
    class_counts: Counter = Counter()
    frames_detail: list[dict] = []
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                t0 = time.perf_counter()
                result = model.predict(source=frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
                elapsed_total += (time.perf_counter() - t0) * 1000
                annotated = result.plot()
                writer.write(annotated)
                processed += 1

                n = int(len(result.boxes)) if result.boxes is not None else 0
                names = result.names if isinstance(result.names, dict) else {}
                for c in (result.boxes.cls.cpu().numpy() if n else []):
                    class_counts[str(names.get(int(c), int(c)))] += 1
                if len(frames_detail) < 40:
                    frames_detail.append({"frame": idx, "count": n})
            idx += 1
            if processed >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    wall = time.perf_counter() - t_start
    summary = {
        "kind": "video",
        "frames_total": total,
        "frames_processed": processed,
        "stride": step,
        "src_fps": round(float(fps), 2),
        "out_fps": out_fps,
        "duration_s": round(total / fps, 2) if fps else None,
        "avg_ms": round(elapsed_total / processed, 1) if processed else 0,
        "fps": round(processed / wall, 2) if wall else None,
        "detections": sum(class_counts.values()),
        "class_counts": dict(class_counts.most_common()),
        "frames": frames_detail,
        "model_load_ms": load_ms,
    }
    params = {"conf": conf, "iou": iou, "imgsz": imgsz, "stride": step, "max_frames": max_frames}
    _write_outputs(out, [{"frame": f["frame"], "detections": []} for f in frames_detail], summary, params)
    run_id = _insert_run(job_id, "video", f"视频 {Path(filename).name}", params, out, summary)

    return {
        "run_id": run_id,
        "job_id": job_id,
        "kind": "video",
        "summary": summary,
        "video_url": media_url(dst_path),
        "download_url": f"/api/runs/{run_id}/download",
        "items": [],
    }


# ------------------------------------------------------------------ 打包下载
def zip_run(run_id: int) -> Path:
    row = get_run(run_id)
    out = Path(row["out_dir"])
    if not out.exists():
        raise KeyError("运行结果目录已不存在")
    zip_path = settings.EXPORT_DIR / f"run_{run_id}_{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(out).as_posix())
    return zip_path
