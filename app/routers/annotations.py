"""图片浏览与标注 CRUD 路由。"""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import AnnotationsReplace
from app.services import annotation_service, dataset_service

router = APIRouter(prefix="/api", tags=["annotation"])


@router.get("/datasets/{dataset_id}/images")
def list_images(
    dataset_id: int,
    split: str | None = None,
    status: str | None = None,
    keyword: str | None = None,
    page: int = 1,
    page_size: int = 60,
):
    return annotation_service.list_images(
        dataset_id, split=split, status=status, keyword=keyword, page=page, page_size=page_size
    )


@router.get("/images/{image_id}")
def get_image(image_id: int):
    return annotation_service.get_image(image_id)


@router.put("/images/{image_id}/annotations")
def replace_annotations(image_id: int, body: AnnotationsReplace):
    """整图覆盖保存（编辑器"保存"按钮语义，幂等）。"""
    boxes = [b.model_dump() for b in body.boxes]
    return annotation_service.replace_annotations(image_id, boxes)


@router.delete("/annotations/{annotation_id}")
def delete_annotation(annotation_id: int):
    return annotation_service.delete_annotation(annotation_id)


@router.delete("/images/{image_id}")
def delete_image(image_id: int):
    dataset_service.delete_image(image_id)
    return {"deleted": True}
