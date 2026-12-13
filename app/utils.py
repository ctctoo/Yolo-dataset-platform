"""
通用工具：路径推导、文件名安全化、图片校验与落盘、YOLO 标签读写、进程探活。
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import os
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps

from config import settings

_UNSAFE = re.compile(r"[^\w\u4e00-\u9fff.\-]+", re.UNICODE)


# ------------------------------------------------------------------ 文件
def link_or_copy(src: Path, dst: Path) -> None:
    """优先硬链接（同盘零拷贝），跨盘或文件系统不支持时退化为复制。"""
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


# ------------------------------------------------------------------ 路径
def dataset_dir(dataset_id: int) -> Path:
    return settings.DATASETS_DIR / str(dataset_id)


def images_dir(dataset_id: int) -> Path:
    return dataset_dir(dataset_id) / "images"


def labels_dir(dataset_id: int) -> Path:
    return dataset_dir(dataset_id) / "labels"


def splits_dir(dataset_id: int) -> Path:
    return dataset_dir(dataset_id) / "splits"


def thumbs_dir(dataset_id: int) -> Path:
    return dataset_dir(dataset_id) / "thumbs"


def yolo_dir(dataset_id: int) -> Path:
    return dataset_dir(dataset_id) / "yolo"


def job_dir(job_id: int) -> Path:
    return settings.JOBS_DIR / str(job_id)


def ensure_dataset_dirs(dataset_id: int) -> None:
    for d in (
        images_dir(dataset_id),
        labels_dir(dataset_id),
        splits_dir(dataset_id),
        thumbs_dir(dataset_id),
    ):
        d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ 命名
def sanitize_filename(name: str) -> str:
    """保留中文与常规字符，把路径分隔符 / 控制字符替换为下划线。"""
    name = name.replace("\\", "/").split("/")[-1].strip()
    name = _UNSAFE.sub("_", name)
    name = name.strip(". ") or "unnamed"
    return name[:120]


def unique_name(folder: Path, filename: str) -> str:
    """同名文件自动追加 _1 / _2，避免覆盖。"""
    stem, suffix = Path(filename).stem, Path(filename).suffix.lower()
    candidate, i = f"{stem}{suffix}", 1
    while (folder / candidate).exists():
        candidate = f"{stem}_{i}{suffix}"
        i += 1
    return candidate


def md5_of_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ------------------------------------------------------------------ 图片
def normalize_image(data: bytes) -> tuple[bytes, int, int, str]:
    """
    校验并规范化图片：
      * 能解码、非动图、边长在合法区间；
      * 统一转为 RGB（JPG 不支持 alpha，PNG 保留 alpha 也不影响检测训练）；
      * EXIF 方向纠正，避免"躺着"的图片导致框错位。
    返回 (字节流, 宽, 高, 扩展名)。校验失败抛 ValueError。
    """
    if len(data) == 0:
        raise ValueError("空文件")
    if len(data) > settings.MAX_SINGLE_IMAGE_MB * 1024 * 1024:
        raise ValueError(f"文件超过 {settings.MAX_SINGLE_IMAGE_MB}MB")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"图片无法解码: {exc}") from exc

    if getattr(img, "is_animated", False):
        img.seek(0)
    img = ImageOps.exif_transpose(img)

    w, h = img.size
    if w < settings.MIN_IMAGE_SIDE or h < settings.MIN_IMAGE_SIDE:
        raise ValueError(f"分辨率过小 {w}x{h}，最小 {settings.MIN_IMAGE_SIDE}px")
    if w > settings.MAX_IMAGE_SIDE or h > settings.MAX_IMAGE_SIDE:
        raise ValueError(f"分辨率过大 {w}x{h}，上限 {settings.MAX_IMAGE_SIDE}px")

    fmt = (img.format or "").upper()
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA") if img.mode != "P" else img.convert("RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), w, h, ".png"

    img = img.convert("RGB")
    if fmt in ("PNG", "BMP", "WEBP", "TIFF"):
        ext = {"PNG": ".png", "BMP": ".bmp", "WEBP": ".webp", "TIFF": ".tif"}[fmt]
        buf = io.BytesIO()
        img.save(buf, format={".png": "PNG", ".bmp": "BMP", ".webp": "WEBP", ".tif": "TIFF"}[ext])
        return buf.getvalue(), w, h, ext

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), w, h, ".jpg"


def make_thumb(src: Path, dst: Path) -> None:
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((settings.THUMB_SIDE, settings.THUMB_SIDE))
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, format="JPEG", quality=82)
    except Exception:  # noqa: BLE001  缩略图失败不影响主流程
        pass


# ------------------------------------------------------------------ YOLO 标签
def clamp_box(xc: float, yc: float, w: float, h: float) -> tuple[float, float, float, float]:
    """把归一化框裁剪到 [0,1]，并保证最小边长，防止退化框。"""
    w = max(settings.BOX_MIN_SIDE, min(1.0, w))
    h = max(settings.BOX_MIN_SIDE, min(1.0, h))
    xc = min(max(xc, w / 2), 1 - w / 2)
    yc = min(max(yc, h / 2), 1 - h / 2)
    return round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)


def parse_yolo_line(parts: list[str]) -> tuple[int, float, float, float, float] | None:
    """支持检测格式(5个数)与分割格式(>6个数，取多边形外接框)。"""
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        nums = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if len(parts) == 5:
        return cls, nums[0], nums[1], nums[2], nums[3]

    xs, ys = nums[0::2], nums[1::2]
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return cls, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)


def read_label_file(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            item = parse_yolo_line(line.split())
            if item:
                boxes.append(item)
    except OSError:
        return []
    return boxes


def write_label_file(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


# ------------------------------------------------------------------ 进程
def is_pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"
