"""
接口出入参模型（Pydantic v2）。

显式建模的好处：请求体在进入 service 层之前就完成类型/范围校验，
错误以 422 + 中文字段说明返回，前端可直接展示。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=500)

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("数据集名称不能为空")
        return v


class DatasetClone(BaseModel):
    name: str | None = Field(default=None, max_length=64)
    with_splits: bool = Field(default=True, description="是否保留原划分（否则全部置为未分配）")


class DatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=500)


class ClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("类别名称不能为空")
        return v


class ClassUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")


class BoxIn(BaseModel):
    """归一化坐标（相对图像宽高，取值 0~1），与 YOLO 标签一致。"""
    class_id: int
    xc: float
    yc: float
    w: float
    h: float


class AnnotationsReplace(BaseModel):
    boxes: list[BoxIn] = Field(default_factory=list, max_length=1000)


class SplitRequest(BaseModel):
    train: float = Field(default=0.7, ge=0, le=1)
    val: float = Field(default=0.2, ge=0, le=1)
    test: float = Field(default=0.1, ge=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    clear_existing: bool = False

    @field_validator("test")
    @classmethod
    def _sum(cls, v: float, info):
        train = info.data.get("train", 0)
        val = info.data.get("val", 0)
        if abs(train + val + v - 1.0) > 1e-6:
            raise ValueError(f"train+val+test 必须等于 1，当前 {train + val + v:.3f}")
        return v


class TrainParams(BaseModel):
    model_config = {"extra": "forbid"}

    model: str = "yolo11n.pt"
    epochs: int = Field(default=50, ge=1, le=1000)
    imgsz: int = Field(default=640, ge=64, le=2048)
    batch: int = Field(default=16, ge=1, le=512)
    device: str = "auto"
    optimizer: Literal["auto", "SGD", "Adam", "AdamW"] = "auto"
    lr0: float = Field(default=0.01, gt=0, le=1)
    lrf: float = Field(default=0.01, gt=0, le=1)
    momentum: float = Field(default=0.937, ge=0, le=0.99)
    weight_decay: float = Field(default=0.0005, ge=0, le=1)
    warmup_epochs: float = Field(default=3.0, ge=0, le=20)
    patience: int = Field(default=50, ge=0, le=1000)
    workers: int = Field(default=2, ge=0, le=32)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    cos_lr: bool = False
    amp: bool = True
    cache: bool = False
    mosaic: float = Field(default=1.0, ge=0, le=1)
    close_mosaic: int = Field(default=10, ge=0, le=1000)
    degrees: float = Field(default=0.0, ge=0, le=180)
    translate: float = Field(default=0.1, ge=0, le=1)
    scale: float = Field(default=0.5, ge=0, le=1)
    fliplr: float = Field(default=0.5, ge=0, le=1)
    flipud: float = Field(default=0.0, ge=0, le=1)
    hsv_h: float = Field(default=0.015, ge=0, le=1)
    hsv_s: float = Field(default=0.7, ge=0, le=1)
    hsv_v: float = Field(default=0.4, ge=0, le=1)


class TrainRequest(BaseModel):
    dataset_id: int
    name: str | None = Field(default=None, max_length=80)
    params: TrainParams = Field(default_factory=TrainParams)
    auto_start: bool = Field(default=True, description="false 只创建待启动任务（用于预检/排期）")


class ExportRequest(BaseModel):
    format: Literal["yolo", "coco"] = "yolo"
    split: Literal["all", "train", "val", "test"] = "all"
    include_empty: bool = True


class PredictRequest(BaseModel):
    image_id: int | None = None
    conf: float = Field(default=0.25, gt=0, le=1)
    iou: float = Field(default=0.45, gt=0, le=1)
    imgsz: int = Field(default=640, ge=64, le=2048)


class RunImagesRequest(BaseModel):
    """数据集批量推理：给 image_ids 则按 id 跑，否则按 split + limit 取样。"""
    image_ids: list[int] | None = None
    split: Literal["all", "train", "val", "test", "unassigned"] = "all"
    limit: int = Field(default=24, ge=1, le=200)
    conf: float = Field(default=0.25, gt=0, le=1)
    iou: float = Field(default=0.45, gt=0, le=1)
    imgsz: int = Field(default=640, ge=64, le=2048)
