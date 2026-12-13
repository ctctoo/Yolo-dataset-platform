"""模型运行（推理）路由：模型清单、批量图片、上传图片、视频、运行记录与下载。"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import FileResponse

from app.schemas import RunImagesRequest
from app.services import run_service

router = APIRouter(prefix="/api", tags=["run"])


@router.get("/models")
def list_models(dataset_id: int | None = None):
    """所有可直接运行的模型（训练成功且 best.pt 存在）。"""
    return {"items": run_service.list_models(dataset_id)}


@router.post("/models/{job_id}/run/images")
def run_images(job_id: int, body: RunImagesRequest):
    return run_service.run_dataset_images(
        job_id,
        image_ids=body.image_ids,
        split=body.split,
        limit=body.limit,
        conf=body.conf,
        iou=body.iou,
        imgsz=body.imgsz,
    )


@router.post("/models/{job_id}/run/upload")
async def run_upload(
    job_id: int,
    files: list[UploadFile] = File(...),
    conf: float = Query(default=0.25, gt=0, le=1),
    iou: float = Query(default=0.45, gt=0, le=1),
    imgsz: int = Query(default=640, ge=64, le=2048),
):
    payload = []
    for f in files:
        payload.append((f.filename or "image.jpg", await f.read()))
    return run_service.run_uploads(job_id, payload, conf=conf, iou=iou, imgsz=imgsz)


@router.post("/models/{job_id}/run/video")
async def run_video(
    job_id: int,
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, gt=0, le=1),
    iou: float = Query(default=0.45, gt=0, le=1),
    imgsz: int = Query(default=640, ge=64, le=2048),
    stride: int | None = Query(default=None, ge=1, le=30),
    max_frames: int = Query(default=600, ge=10, le=1200),
):
    data = await file.read()
    return run_service.run_video(
        job_id, data, filename=file.filename or "video.mp4",
        conf=conf, iou=iou, imgsz=imgsz, stride=stride, max_frames=max_frames,
    )


@router.get("/runs")
def list_runs(job_id: int | None = None, dataset_id: int | None = None, limit: int = 30):
    return {"items": run_service.list_runs(job_id=job_id, dataset_id=dataset_id, limit=limit)}


@router.get("/runs/{run_id}")
def get_run(run_id: int):
    return run_service.get_run(run_id)


@router.get("/runs/{run_id}/download")
def download_run(run_id: int):
    path = Path(run_service.zip_run(run_id))
    return FileResponse(path, filename=path.name, media_type="application/zip")
