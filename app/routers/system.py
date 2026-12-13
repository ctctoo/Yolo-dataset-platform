"""系统信息路由：健康检查、环境能力探测、默认参数。"""
from __future__ import annotations

from fastapi import APIRouter

from app import db
from app.services import train_service
from config import settings

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok", "time": db.now_iso()}


@router.get("/system/info")
def system_info():
    import platform
    import sys

    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import ultralytics

        versions["ultralytics"] = ultralytics.__version__
    except Exception:  # noqa: BLE001
        versions["ultralytics"] = None
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        versions["torch"] = None

    local_weights = sorted(p.name for p in settings.WEIGHTS_DIR.glob("*.pt"))
    models = settings.ALLOWED_MODELS + [w for w in local_weights if w not in settings.ALLOWED_MODELS]

    return {
        "versions": versions,
        "device": train_service.device_info(),
        "models": models,
        "local_weights": local_weights,
        "weights_dir": str(settings.WEIGHTS_DIR),
        "default_train_params": settings.DEFAULT_TRAIN_PARAMS,
        "splits": list(settings.SPLITS),
        "limits": {
            "image_exts": sorted(settings.IMAGE_EXTS),
            "max_single_image_mb": settings.MAX_SINGLE_IMAGE_MB,
            "max_zip_mb": settings.MAX_ZIP_MB,
            "min_image_side": settings.MIN_IMAGE_SIDE,
            "max_upload_files": settings.MAX_UPLOAD_FILES,
        },
        "data_dir": str(settings.DATA_DIR),
    }
