"""训练任务、日志、指标、推理预览、产物下载与导出下载 路由。"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import FileResponse

from app import db
from app.schemas import PredictRequest, TrainRequest
from app.services import annotation_service, inference_service, train_service
from config import settings
from app.utils import images_dir

router = APIRouter(prefix="/api", tags=["train"])


@router.get("/jobs")
def list_jobs(dataset_id: int | None = None):
    return {"items": train_service.list_jobs(dataset_id)}


@router.post("/jobs", status_code=201)
def create_job(body: TrainRequest):
    return train_service.create_job(body.dataset_id, body.name, body.params.model_dump(),
                                    auto_start=body.auto_start)


@router.get("/jobs/{job_id}")
def get_job(job_id: int):
    job = train_service.get_job(job_id)
    if not job:
        raise KeyError("任务不存在")
    return job


@router.post("/jobs/{job_id}/launch")
def relaunch_job(job_id: int):
    """重新启动（失败任务重试 / 复用同一配置再训练）。"""
    return train_service.launch_job(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int):
    return train_service.cancel_job(job_id)


@router.delete("/jobs/{job_id}")
def delete_job(job_id: int):
    train_service.delete_job(job_id)
    return {"deleted": True}


@router.get("/jobs/{job_id}/log")
def job_log(job_id: int, offset: int | None = None, max_bytes: int = 65536):
    """
    日志读取。带 offset 时只返回增量（轮询用），不带则返回尾部（首屏用）。
    返回 {content, offset, size, truncated, has_more}。
    """
    if not db.query_one("SELECT id FROM jobs WHERE id = ?", (job_id,)):
        raise KeyError("任务不存在")
    max_bytes = max(1024, min(max_bytes, settings.JOB_LOG_TAIL_BYTES * 4))
    data = train_service.read_log(job_id, offset=offset, max_bytes=max_bytes)
    data["job_id"] = job_id
    return data


@router.get("/jobs/{job_id}/metrics")
def job_metrics(job_id: int):
    if not db.query_one("SELECT id FROM jobs WHERE id = ?", (job_id,)):
        raise KeyError("任务不存在")
    return train_service.read_metrics(job_id)


@router.get("/jobs/{job_id}/model")
def download_model(job_id: int):
    job = train_service.get_job(job_id)
    if not job or not job["model_path"] or not Path(job["model_path"]).exists():
        raise KeyError("模型文件不存在")
    return FileResponse(
        job["model_path"],
        filename=f"{job['name']}_best.pt",
        media_type="application/octet-stream",
    )


@router.post("/jobs/{job_id}/predict")
def predict_with_image(job_id: int, body: PredictRequest):
    """用该任务的 best.pt 对数据集内图片做推理，并给出与标注的对比。"""
    job = train_service.get_job(job_id)
    if not job:
        raise KeyError("任务不存在")
    if not job["model_path"]:
        raise ValueError("该任务还没有可用模型（需训练成功）")
    if not body.image_id:
        raise ValueError("请提供 image_id")

    img = db.query_one("SELECT * FROM images WHERE id = ?", (body.image_id,))
    if not img:
        raise KeyError("图片不存在")
    path = images_dir(img["dataset_id"]) / img["filename"]

    gt = db.query_all(
        "SELECT class_id, xc, yc, w, h FROM annotations WHERE image_id = ?", (body.image_id,)
    )
    result = inference_service.predict(
        job_id,
        Path(job["model_path"]),
        path,
        conf=body.conf,
        iou=body.iou,
        imgsz=body.imgsz,
        dataset_id=img["dataset_id"],
        gt_boxes=gt,
    )
    result.update({"image_id": body.image_id, "url": annotation_service.media_url(path)})
    return result


@router.post("/jobs/{job_id}/predict/upload")
async def predict_with_upload(
    job_id: int,
    file: UploadFile = File(...),
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
):
    """对任意上传图片做推理（"模型效果试一试"）。"""
    job = train_service.get_job(job_id)
    if not job:
        raise KeyError("任务不存在")
    if not job["model_path"]:
        raise ValueError("该任务还没有可用模型")

    data = await file.read()
    tmp_dir = Path(tempfile.mkdtemp(dir=settings.TMP_DIR, prefix="predict_"))
    tmp = tmp_dir / (file.filename or "upload.jpg")
    tmp.write_bytes(data)
    try:
        result = inference_service.predict(
            job_id, Path(job["model_path"]), tmp, conf=conf, iou=iou, imgsz=imgsz
        )
    finally:
        tmp.unlink(missing_ok=True)
        tmp_dir.rmdir()
    return result


@router.get("/exports/{filename}")
def download_export(filename: str):
    # 只允许取 exports 目录下的文件，防目录穿越
    path = (settings.EXPORT_DIR / Path(filename).name)
    if not path.exists():
        raise KeyError("导出文件不存在")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")
