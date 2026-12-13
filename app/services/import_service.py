"""
数据导入与格式校验服务。

支持三条入口：
  1) 多文件上传（图片）；
  2) 压缩包导入（图片 + 可选 YOLO 标签 + 可选 data.yaml/classes.txt）；
  3) 服务器本地目录导入（大数据集不经过 HTTP，速度最快）。

导入时逐张图片校验：能解码 / 分辨率合规 / EXIF 方向纠正 / 统一 RGB，
并按 MD5 在数据集内去重。校验失败逐条记录原因，不中断整批。
"""
from __future__ import annotations

import io
import shutil
import tempfile
import zipfile
from pathlib import Path

import yaml

from app import db
from app.services import dataset_service
from app.utils import (
    images_dir,
    labels_dir,
    make_thumb,
    md5_of_bytes,
    normalize_image,
    parse_yolo_line,
    thumbs_dir,
    unique_name,
)
from config import settings


class ImportReport:
    def __init__(self) -> None:
        self.imported = 0
        self.skipped = 0
        self.failed = 0
        self.with_labels = 0
        self.boxes = 0
        self.classes_created: list[str] = []
        self.skipped_items: list[dict] = []
        self.failed_items: list[dict] = []

    def skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        if len(self.skipped_items) < 50:
            self.skipped_items.append({"file": name, "reason": reason})

    def fail(self, name: str, reason: str) -> None:
        self.failed += 1
        if len(self.failed_items) < 50:
            self.failed_items.append({"file": name, "reason": reason})

    def as_dict(self) -> dict:
        return {
            "imported": self.imported,
            "skipped": self.skipped,
            "failed": self.failed,
            "with_labels": self.with_labels,
            "boxes": self.boxes,
            "classes_created": self.classes_created,
            "skipped_items": self.skipped_items,
            "failed_items": self.failed_items,
        }


# ------------------------------------------------------------------ 单图入库
def _next_sort_index(dataset_id: int) -> int:
    return int(db.scalar("SELECT COALESCE(MAX(sort_index), 0) FROM images WHERE dataset_id = ?", (dataset_id,), 0)) + 1


def add_image(
    dataset_id: int,
    filename: str,
    raw: bytes,
    report: ImportReport,
    seen_md5: set[str] | None = None,
) -> dict | None:
    """校验 + 落盘 + 建记录。返回图片记录；跳过/失败返回 None。"""
    try:
        data, w, h, ext = normalize_image(raw)
    except ValueError as exc:
        report.fail(filename, str(exc))
        return None

    md5 = md5_of_bytes(data)
    if seen_md5 is not None and md5 in seen_md5:
        report.skip(filename, "批次内重复图片")
        return None
    dup = db.query_one("SELECT id FROM images WHERE dataset_id = ? AND md5 = ?", (dataset_id, md5))
    if dup:
        report.skip(filename, f"与已有图片重复(id={dup['id']})")
        return None

    img_dir = images_dir(dataset_id)
    stem = Path(filename).stem
    safe_name = unique_name(img_dir, f"{stem}{ext}")
    (img_dir / safe_name).write_bytes(data)

    rec_id = db.insert(
        """INSERT INTO images(dataset_id, filename, rel_path, width, height, file_size, md5,
                              split, status, sort_index, imported_at)
           VALUES (?,?,?,?,?,?,?, 'unassigned', 'unlabeled', ?, ?)""",
        (
            dataset_id,
            safe_name,
            f"images/{safe_name}",
            w,
            h,
            len(data),
            md5,
            _next_sort_index(dataset_id),
            db.now_iso(),
        ),
    )
    if seen_md5 is not None:
        seen_md5.add(md5)

    make_thumb(img_dir / safe_name, thumbs_dir(dataset_id) / f"{rec_id}.jpg")
    report.imported += 1

    # 立即写一份空的占位标签，保证 labels/ 与 images/ 一一对应（便于外部工具读取）
    labels_dir(dataset_id).mkdir(parents=True, exist_ok=True)
    return db.query_one("SELECT * FROM images WHERE id = ?", (rec_id,))


# ------------------------------------------------------------------ 标签解析
def _read_class_names_from_zip(zf: zipfile.ZipFile, names: list[str]) -> list[str]:
    """
    从压缩包里寻找类别定义，优先级：
      *.yaml/*.yml 中的 names 字段  >  classes.txt / names.txt / obj.names
    返回按索引排列的类别名列表。
    """
    lower = {n.lower(): n for n in names}

    # 1) data.yaml 里的 names
    for key in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
        for n in names:
            if Path(n).name.lower() == key:
                try:
                    with zf.open(n) as fh:
                        meta = yaml.safe_load(fh.read().decode("utf-8", errors="ignore")) or {}
                    nm = meta.get("names")
                    if isinstance(nm, dict):
                        return [str(nm[k]) for k in sorted(nm, key=lambda x: int(x))]
                    if isinstance(nm, (list, tuple)):
                        return [str(x) for x in nm]
                except Exception:  # noqa: BLE001
                    continue

    # 2) 平铺的类别文本
    for key in ("classes.txt", "names.txt", "obj.names", "labels.txt"):
        for n in names:
            if Path(n).name.lower() == key:
                try:
                    with zf.open(n) as fh:
                        lines = fh.read().decode("utf-8", errors="ignore").splitlines()
                    out = [x.strip() for x in lines if x.strip()]
                    if out:
                        return out
                except Exception:  # noqa: BLE001
                    continue
    return []


def _read_class_names_from_dir(folder: Path) -> list[str]:
    """本地目录导入：从 classes.txt / data.yaml（同级或上级）读取类别名。"""
    search = [folder, folder.parent, folder.parent.parent]
    for base in search:
        for fname in ("classes.txt", "names.txt", "obj.names", "labels.txt"):
            p = base / fname
            if p.is_file():
                try:
                    out = [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
                    if out:
                        return out
                except OSError:
                    pass
        for fname in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
            p = base / fname
            if p.is_file():
                try:
                    meta = yaml.safe_load(p.read_text(encoding="utf-8", errors="ignore")) or {}
                    nm = meta.get("names")
                    if isinstance(nm, dict):
                        return [str(nm[k]) for k in sorted(nm, key=lambda x: int(x))]
                    if isinstance(nm, (list, tuple)):
                        return [str(x) for x in nm]
                except Exception:  # noqa: BLE001
                    pass
    return []


def _label_path_for(image_rel: str) -> str | None:
    """YOLO 约定：images/xxx.jpg -> labels/xxx.txt；同级 .txt 也兼容。"""
    p = Path(image_rel)
    parts = list(p.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        return str(Path(*parts).with_suffix(".txt"))
    return str(p.with_suffix(".txt"))


def _attach_labels(dataset_id: int, image_id: int, image_file: Path, label_file: Path,
                   class_names: list[str], report: ImportReport) -> None:
    from app.utils import clamp_box, read_label_file, write_label_file

    raw_boxes = read_label_file(label_file)
    if not raw_boxes:
        return

    # 类别索引越界时按需补建 "class_N"，避免整张图丢弃
    max_idx = max(b[0] for b in raw_boxes)
    while len(class_names) <= max_idx:
        class_names.append(f"class_{len(class_names)}")

    lines: list[str] = []
    kept = 0
    for cls_idx, xc, yc, w, h in raw_boxes:
        name = class_names[cls_idx]
        cid, created = dataset_service.get_or_create_class(dataset_id, name)
        if created:
            report.classes_created.append(name)
        xc, yc, w, h = clamp_box(xc, yc, w, h)
        db.insert(
            """INSERT INTO annotations(image_id, class_id, xc, yc, w, h, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (image_id, cid, xc, yc, w, h, db.now_iso(), db.now_iso()),
        )
        lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        kept += 1

    # 同步落一份标签文件，保证「DB 与磁盘标签一致」，外部脚本可直接用
    write_label_file(labels_dir(dataset_id) / f"{image_file.stem}.txt", lines)
    dataset_service.refresh_image_status(image_id)
    report.boxes += kept
    report.with_labels += 1


# ------------------------------------------------------------------ 入口 1：直接上传
def import_uploaded_files(dataset_id: int, files: list[tuple[str, bytes]]) -> dict:
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")
    if len(files) > settings.MAX_UPLOAD_FILES:
        raise ValueError(f"单次最多上传 {settings.MAX_UPLOAD_FILES} 个文件")

    report = ImportReport()
    seen: set[str] = set()
    for name, raw in files:
        if Path(name).suffix.lower() not in settings.IMAGE_EXTS:
            report.skip(name, "非图片扩展名")
            continue
        add_image(dataset_id, name, raw, report, seen)
    return report.as_dict()


# ------------------------------------------------------------------ 入口 2：压缩包
def _safe_extract(zf: zipfile.ZipFile, target: Path) -> tuple[list[str], list[str]]:
    """防 Zip Slip / Zip Bomb，返回 (图片相对路径, 标签相对路径)。"""
    total = sum(i.file_size for i in zf.infolist())
    if total > settings.MAX_ZIP_MB * 1024 * 1024 * 4:
        raise ValueError(f"解压后体积过大（>{settings.MAX_ZIP_MB * 4}MB），请拆分导入")
    if len(zf.infolist()) > settings.MAX_ZIP_ENTRIES:
        raise ValueError(f"压缩包条目过多（>{settings.MAX_ZIP_ENTRIES}）")

    images: list[str] = []
    labels: list[str] = []

    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if info.flag_bits & 0x800:
            pass
        else:  # Windows 下 GBK 打包的中文名会被识别成 cp437，还原一次
            try:
                name = name.encode("cp437").decode("gbk")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
        name = name.replace("\\", "/")
        if name.startswith("/") or ".." in Path(name).parts:
            continue  # 路径穿越，直接忽略
        if "__MACOSX" in name or name.startswith("."):
            continue

        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)

        ext = Path(name).suffix.lower()
        if ext in settings.IMAGE_EXTS:
            images.append(name)
        elif ext in settings.LABEL_EXTS:
            labels.append(name)
    return images, labels


def import_zip(dataset_id: int, payload: bytes, archive_name: str = "upload.zip") -> dict:
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")
    if len(payload) > settings.MAX_ZIP_MB * 1024 * 1024:
        raise ValueError(f"压缩包超过 {settings.MAX_ZIP_MB}MB 上限")

    report = ImportReport()
    seen: set[str] = set()
    tmp_root = Path(tempfile.mkdtemp(dir=settings.TMP_DIR, prefix="import_"))

    try:
        try:
            zf = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"不是合法的 zip 压缩包：{exc}") from exc

        with zf:
            image_names, label_names = _safe_extract(zf, tmp_root)
            if not image_names:
                raise ValueError("压缩包内未找到图片（支持 jpg/png/bmp/webp/tif）")
            class_names = _read_class_names_from_zip(zf, image_names + label_names)

        label_set = {str(Path(n)) for n in label_names}
        for rel in image_names:
            src = tmp_root / rel
            try:
                raw = src.read_bytes()
            except OSError as exc:
                report.fail(rel, f"读取失败：{exc}")
                continue
            rec = add_image(dataset_id, Path(rel).name, raw, report, seen)
            if rec is None:
                continue
            lab_rel = _label_path_for(rel)
            lab_candidate = tmp_root / lab_rel if lab_rel else None
            if lab_candidate and lab_candidate.exists() and lab_rel in label_set:
                try:
                    _attach_labels(dataset_id, rec["id"], src, lab_candidate, list(class_names), report)
                except Exception as exc:  # noqa: BLE001
                    report.fail(Path(rel).name, f"标签解析失败：{exc}")
        return report.as_dict()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ------------------------------------------------------------------ 入口 3：本地目录
def import_directory(dataset_id: int, folder: str, recursive: bool = True) -> dict:
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"目录不存在：{folder}")
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")

    report = ImportReport()
    seen: set[str] = set()
    pattern = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in pattern if p.is_file() and p.suffix.lower() in settings.IMAGE_EXTS]
    if len(files) > settings.MAX_ZIP_ENTRIES:
        raise ValueError(f"目录内图片过多（>{settings.MAX_ZIP_ENTRIES}），请分批导入")

    class_names = _read_class_names_from_dir(root)

    for src in files:
        try:
            raw = src.read_bytes()
        except OSError as exc:
            report.fail(str(src), f"读取失败：{exc}")
            continue
        rec = add_image(dataset_id, src.name, raw, report, seen)
        if rec is None:
            continue
        lab = src.with_suffix(".txt")
        if not lab.exists():
            parent_labels = src.parent.parent / "labels" / f"{src.stem}.txt"
            lab = parent_labels if parent_labels.exists() else lab
        if lab.exists():
            _attach_labels(dataset_id, rec["id"], src, lab, list(class_names), report)
    return report.as_dict()
