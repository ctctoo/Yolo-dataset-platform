"""数据集 / 类别 / 导入 / 划分 / 导出 路由。"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, UploadFile

from app import db
from app.schemas import (
    ClassCreate,
    ClassUpdate,
    DatasetClone,
    DatasetCreate,
    DatasetUpdate,
    ExportRequest,
    SplitRequest,
)
from app.services import dataset_service, export_service, import_service, split_service
from app.utils import dataset_dir, yolo_dir

router = APIRouter(prefix="/api", tags=["dataset"])


# ------------------------------------------------------------------ 数据集
@router.get("/datasets")
def list_datasets():
    return {"items": dataset_service.list_datasets()}


@router.post("/datasets", status_code=201)
def create_dataset(body: DatasetCreate):
    return dataset_service.create_dataset(body.name, body.description)


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: int):
    ds = dataset_service.get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")
    return ds


@router.post("/datasets/{dataset_id}/clone", status_code=201)
def clone_dataset(dataset_id: int, body: DatasetClone):
    """复制数据集：硬链接图片、重建类别与标注（不含训练任务）。"""
    return dataset_service.clone_dataset(dataset_id, body.name, body.with_splits)


@router.get("/datasets/{dataset_id}/impact")
def dataset_impact(dataset_id: int):
    """删除前的影响面：图片/标注/类别/任务/磁盘占用。"""
    return dataset_service.dataset_impact(dataset_id)


@router.patch("/datasets/{dataset_id}")
def update_dataset(dataset_id: int, body: DatasetUpdate):
    return dataset_service.update_dataset(dataset_id, body.name, body.description)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: int):
    dataset_service.delete_dataset(dataset_id)
    return {"deleted": True}


@router.get("/datasets/{dataset_id}/stats")
def dataset_stats(dataset_id: int):
    return dataset_service.dataset_stats(dataset_id)


# ------------------------------------------------------------------ 类别
@router.get("/datasets/{dataset_id}/classes")
def list_classes(dataset_id: int):
    return {"items": dataset_service.list_classes(dataset_id)}


@router.post("/datasets/{dataset_id}/classes", status_code=201)
def create_class(dataset_id: int, body: ClassCreate):
    return dataset_service.create_class(dataset_id, body.name, body.color)


@router.patch("/classes/{class_id}")
def update_class(class_id: int, body: ClassUpdate):
    return dataset_service.update_class(class_id, body.name, body.color)


@router.delete("/classes/{class_id}")
def delete_class(class_id: int, force: bool = False):
    return dataset_service.delete_class(class_id, force=force)


# ------------------------------------------------------------------ 导入
@router.post("/datasets/{dataset_id}/import/images")
async def import_images(dataset_id: int, files: list[UploadFile] = File(...)):
    payload = []
    for f in files:
        payload.append((f.filename or "image.jpg", await f.read()))
    return import_service.import_uploaded_files(dataset_id, payload)


@router.post("/datasets/{dataset_id}/import/zip")
async def import_zip(dataset_id: int, file: UploadFile = File(...)):
    data = await file.read()
    return import_service.import_zip(dataset_id, data, file.filename or "upload.zip")


@router.post("/datasets/{dataset_id}/import/directory")
def import_directory(dataset_id: int, path: str, recursive: bool = True):
    return import_service.import_directory(dataset_id, path, recursive)


# ------------------------------------------------------------------ 划分
@router.get("/datasets/{dataset_id}/train/bases")
def train_bases(dataset_id: int):
    """可作为训练初始权重的模型：官方预训练 / 本地 weights / 平台已训练模型。"""
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")
    from app.services import train_service

    return train_service.list_train_bases(dataset_id)


@router.get("/datasets/{dataset_id}/health")
def dataset_health(dataset_id: int):
    """数据体检：类别均衡、目标尺寸、标注质量、划分完整性 + 训练参数建议。"""
    from app.services import health_service

    return health_service.dataset_health(dataset_id)


@router.get("/datasets/{dataset_id}/split")
def get_split(dataset_id: int):
    return split_service._split_counts(dataset_id)


@router.post("/datasets/{dataset_id}/split")
def do_split(dataset_id: int, body: SplitRequest):
    return split_service.split_dataset(
        dataset_id,
        body.train,
        body.val,
        body.test,
        seed=body.seed,
        clear_existing=body.clear_existing,
    )


@router.get("/datasets/{dataset_id}/yaml")
def preview_yaml(dataset_id: int):
    """返回 data.yaml 预览（物化后的真实内容），方便用户核对类别映射。"""
    layout = split_service.build_yolo_layout(dataset_id, require_val=False)
    text = Path(layout["yaml_path"]).read_text(encoding="utf-8")
    return {"yaml_path": layout["yaml_path"], "counts": layout["counts"], "content": text}


# ------------------------------------------------------------------ 导出
@router.post("/datasets/{dataset_id}/export")
def export_dataset(dataset_id: int, body: ExportRequest):
    if body.format == "yolo":
        path = export_service.export_yolo(dataset_id, body.split, body.include_empty)
        fmt = "yolo"
    else:
        path = export_service.export_coco(dataset_id, body.split, body.include_empty)
        fmt = "coco"
    return {
        "format": fmt,
        "filename": path.name,
        "size": path.stat().st_size,
        "download_url": f"/api/exports/{path.name}",
    }


# ------------------------------------------------------------------ 磁盘视图
@router.get("/datasets/{dataset_id}/storage")
def dataset_storage(dataset_id: int):
    """展示数据集在磁盘上的真实结构（用户可直接拿去训练/迁移）。"""
    root = yolo_dir(dataset_id)
    files = db.query_all(
        "SELECT split, COUNT(*) n FROM images WHERE dataset_id = ? GROUP BY split", (dataset_id,)
    )
    return {
        "dataset_dir": str(dataset_dir(dataset_id)),
        "yolo_dir": str(root),
        "yaml_exists": (root / "data.yaml").exists(),
        "db_counts": {r["split"]: r["n"] for r in files},
    }
