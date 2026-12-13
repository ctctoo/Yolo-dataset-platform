"""
标注结果导出。

两种格式：
  * YOLO  zip：images/ + labels/ + data.yaml + classes.txt，可直接交给 ultralytics 或其它标注工具；
  * COCO  json：通用评测/平台对接最常用的交换格式（bbox 为绝对像素 xywh）。
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from app import db
from app.services import dataset_service
from app.utils import images_dir, labels_dir, yolo_dir
from config import settings


def _select_images(dataset_id: int, split: str, include_empty: bool) -> list[dict]:
    sql = """SELECT i.*, (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id) AS box_count
             FROM images i WHERE i.dataset_id = ?"""
    params: list = [dataset_id]
    if split != "all":
        sql += " AND i.split = ?"
        params.append(split)
    sql += " ORDER BY i.sort_index, i.id"
    rows = db.query_all(sql, params)
    return [r for r in rows if include_empty or r["box_count"] > 0]


def export_yolo(dataset_id: int, split: str = "all", include_empty: bool = True) -> Path:
    ds = dataset_service.get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")
    classes = dataset_service.list_classes(dataset_id)
    images = _select_images(dataset_id, split, include_empty)
    if not images:
        raise ValueError("没有可导出的图片")

    stamp = db.now_iso().replace("-", "").replace(":", "").replace(" ", "_")
    out = settings.EXPORT_DIR / f"{ds['name']}_{split}_{stamp}_yolo.zip"

    # 先确保 yolo/ 布局是最新的（含最新标注）
    from app.services import split_service

    try:
        split_service.build_yolo_layout(dataset_id, require_val=False)
        layout_ok = True
    except ValueError:
        layout_ok = False

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for img in images:
            src = images_dir(dataset_id) / img["filename"]
            if src.exists():
                zf.write(src, f"images/{img['filename']}")
            lab = labels_dir(dataset_id) / f"{Path(img['filename']).stem}.txt"
            if lab.exists():
                zf.write(lab, f"labels/{lab.name}")

        names = [c["name"] for c in classes]
        yaml_text = (
            "path: .\n"
            "train: images\n"
            "val: images\n"
            f"nc: {len(names)}\n"
            "names:\n" + "\n".join(f"  {i}: {n}" for i, n in enumerate(names)) + "\n"
        )
        zf.writestr("data.yaml", yaml_text)
        zf.writestr("classes.txt", "\n".join(names))
        zf.writestr(
            "README.txt",
            "YOLO 检测数据集导出\n"
            f"来源数据集：{ds['name']}\n"
            f"图片数：{len(images)}    类别数：{len(names)}\n"
            "结构：images/*.jpg 与 labels/*.txt 一一对应，标签格式 cls xc yc w h（归一化）\n",
        )
    _ = layout_ok
    return out


def export_coco(dataset_id: int, split: str = "all", include_empty: bool = True) -> Path:
    ds = dataset_service.get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")
    classes = dataset_service.list_classes(dataset_id)
    cid_to_idx = {c["id"]: i + 1 for i, c in enumerate(classes)}  # COCO 的 id 从 1 开始

    images = _select_images(dataset_id, split, include_empty)
    if not images:
        raise ValueError("没有可导出的图片")

    coco = {
        "info": {"description": f"{ds['name']} ({split})", "version": "1.0", "date_created": db.now_iso()},
        "licenses": [],
        "categories": [
            {"id": cid_to_idx[c["id"]], "name": c["name"], "supercategory": "object"} for c in classes
        ],
        "images": [],
        "annotations": [],
    }

    ann_id = 1
    for idx, img in enumerate(images):
        anns = db.query_all(
            "SELECT * FROM annotations WHERE image_id = ? ORDER BY id", (img["id"],)
        )
        coco["images"].append(
            {
                "id": img["id"],
                "file_name": img["filename"],
                "width": img["width"],
                "height": img["height"],
                "license": 0,
                "coco_url": "",
            }
        )
        for a in anns:
            if a["class_id"] not in cid_to_idx:
                continue
            w_px = a["w"] * img["width"]
            h_px = a["h"] * img["height"]
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img["id"],
                    "category_id": cid_to_idx[a["class_id"]],
                    "bbox": [
                        round(a["xc"] * img["width"] - w_px / 2, 2),
                        round(a["yc"] * img["height"] - h_px / 2, 2),
                        round(w_px, 2),
                        round(h_px, 2),
                    ],
                    "area": round(w_px * h_px, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

    stamp = db.now_iso().replace("-", "").replace(":", "").replace(" ", "_")
    out = settings.EXPORT_DIR / f"{ds['name']}_{split}_{stamp}_coco.json"
    out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
