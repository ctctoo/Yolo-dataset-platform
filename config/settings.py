"""
全局配置。

设计原则：所有路径都从 BASE_DIR 派生，运行期数据全部落在 data/ 下，
方便整体备份 / 迁移 / 清理，代码目录不产生任何运行垃圾。
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- 路径
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("YOLO_PLATFORM_DATA_DIR", str(BASE_DIR / "data"))).resolve()
DB_PATH = DATA_DIR / "app.db"

DATASETS_DIR = DATA_DIR / "datasets"
JOBS_DIR = DATA_DIR / "jobs"
EXPORT_DIR = DATA_DIR / "exports"
TMP_DIR = DATA_DIR / "tmp"
WEB_DIR = BASE_DIR / "web"
WEIGHTS_DIR = BASE_DIR / "weights"   # 手动放置的预训练权重（国内网络受限时用）

for _d in (DATA_DIR, DATASETS_DIR, JOBS_DIR, EXPORT_DIR, TMP_DIR, WEIGHTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 导入约束
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_EXTS = {".txt"}
MIN_IMAGE_SIDE = 16              # 小于该边长的图片视为脏数据
MAX_IMAGE_SIDE = 20000           # 超过该边长拒绝，防止 OOM
MAX_SINGLE_IMAGE_MB = 32         # 单图上限
MAX_ZIP_MB = 2048                # 压缩包上限
MAX_ZIP_ENTRIES = 50000          # 压缩包条目上限（防 zip bomb）
MAX_UPLOAD_FILES = 500           # 单次批量上传文件数上限
THUMB_SIDE = 320                 # 缩略图长边

# ---------------------------------------------------------------- 划分 / 标注
SPLITS = ("train", "val", "test")
DATASET_YAML_NAME = "data.yaml"   # ultralytics 读取的数据集描述文件名

# 标注归一化坐标的合法范围（允许 2% 越界后自动裁剪）
BOX_MIN_SIDE = 1e-3

# 训练集是否纳入「未标注」图片。
# False（默认）：只训练有标注的图片，避免把"还没标"的图当成负样本污染模型；
# True：把所有图片都纳入，未标注的按背景图训练（适合确定无目标的负样本场景）。
INCLUDE_UNLABELED_IMAGES = False

# 类别默认配色（16 色，循环使用；前端同样使用该色板）
CLASS_COLORS = [
    "#e5484d", "#e97f2b", "#eab308", "#46a758", "#12a594", "#0091ff", "#3e63dd",
    "#6e56cf", "#8e4ec6", "#d6409f", "#e93d82", "#8d7c4d", "#4a83d6", "#2f9e75",
    "#b8562f", "#5c6bc0",
]

# ---------------------------------------------------------------- 训练
# 允许提交的模型：既支持官方预训练权重（.pt，首次使用会联网下载），
# 也支持从结构 yaml 冷启动（.yaml，完全离线可用）。
ALLOWED_MODELS = [
    "yolo11n.pt", "yolo11s.pt", "yolo11m.pt",
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt",
    "yolov5n.pt", "yolov5s.pt",
    "yolo11n.yaml", "yolov8n.yaml",
]

DEFAULT_TRAIN_PARAMS: dict = {
    "model": "yolo11n.pt",
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "device": "auto",          # auto | cpu | 0 | 0,1
    "optimizer": "auto",       # auto | SGD | Adam | AdamW
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "patience": 50,
    "workers": 2,
    "seed": 0,
    "cos_lr": False,
    "amp": True,
    "cache": False,
    # 数据增强
    "mosaic": 1.0,
    "close_mosaic": 10,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
}

# 传给 ultralytics 的参数白名单（其它字段一律丢弃，防注入）
TRAIN_PARAM_KEYS = set(DEFAULT_TRAIN_PARAMS) - {"model", "device"}

# ---------------------------------------------------------------- 服务
HOST = os.getenv("YOLO_PLATFORM_HOST", "127.0.0.1")
PORT = int(os.getenv("YOLO_PLATFORM_PORT", "8000"))
MONITOR_INTERVAL = 2.0          # 训练监控线程轮询间隔（秒）
JOB_LOG_TAIL_BYTES = 200 * 1024  # 单次返回日志的最大字节数
