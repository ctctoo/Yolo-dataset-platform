"""
数据集划分 + YOLO 目录物化。

划分：按 ratio 随机（可固定 seed 复现）把图片分配到 train/val/test，结果写回 images.split。
物化：把 DB 里的标注「投影」成 ultralytics 可直接训练的标准目录：

    yolo/
      images/{train,val,test}/xxx.jpg     ← 硬链接（同卷秒建，不占额外空间），跨卷降级为复制
      labels/{train,val,test}/xxx.txt     ← 由 annotations 表实时生成
      data.yaml                           ← path / train / val / nc / names

这样平台内部改标注、外部脚本训练，看到的是同一份数据。
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import yaml

from app import db
from app.services import dataset_service
from app.utils import images_dir, labels_dir, splits_dir, write_label_file, yolo_dir
from config import settings


def split_dataset(
    dataset_id: int,
    train: float,
    val: float,
    test: float,
    seed: int = 42,
    clear_existing: bool = False,
    only_labeled: bool = False,
) -> dict:
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")

    sql = "SELECT id, filename, status FROM images WHERE dataset_id = ?"
    params: list = [dataset_id]
    if not clear_existing:
        # 未勾选"重新划分"时，只处理从未分配过的图片，保留人工调整结果
        sql += " AND split = 'unassigned'"
    if only_labeled:
        sql += " AND status = 'labeled'"
    rows = db.query_all(sql + " ORDER BY sort_index, id", params)

    if not rows:
        return {
            "message": "没有需要划分的图片",
            "counts": _split_counts(dataset_id),
        }

    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_train = int(round(n * train))
    n_val = int(round(n * val))
    # 保证「比例非零则至少 1 张」，否则 val 为空会导致训练直接失败
    if train > 0 and n_train == 0:
        n_train = 1
    if val > 0 and n_val == 0:
        n_val = 1
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val
    if test > 0 and n_test == 0 and n - n_train - n_val > 0:
        n_test = n - n_train - n_val

    assignment = (
        [(r["id"], "train") for r in rows[:n_train]]
        + [(r["id"], "val") for r in rows[n_train : n_train + n_val]]
        + [(r["id"], "test") for r in rows[n_train + n_val :]]
    )

    with db.tx() as conn:
        conn.executemany("UPDATE images SET split = ? WHERE id = ?", [(s, i) for i, s in assignment])

    _write_split_lists(dataset_id)
    return {
        "message": "划分完成",
        "assigned": len(assignment),
        "ratios": {"train": train, "val": val, "test": test},
        "counts": _split_counts(dataset_id),
    }


def _split_counts(dataset_id: int) -> dict:
    rows = db.query_all(
        "SELECT split, COUNT(*) n FROM images WHERE dataset_id = ? GROUP BY split", (dataset_id,)
    )
    out = {s: 0 for s in ("unassigned", "train", "val", "test")}
    for r in rows:
        out[r["split"]] = r["n"]
    out["total"] = sum(out[s] for s in ("train", "val", "test"))
    return out


def _write_split_lists(dataset_id: int) -> None:
    """额外输出纯文件名清单，便于用户核对划分结果。"""
    folder = splits_dir(dataset_id)
    folder.mkdir(parents=True, exist_ok=True)
    for split in settings.SPLITS:
        rows = db.query_all(
            "SELECT filename FROM images WHERE dataset_id = ? AND split = ? ORDER BY sort_index",
            (dataset_id, split),
        )
        (folder / f"{split}.txt").write_text(
            "\n".join(r["filename"] for r in rows), encoding="utf-8"
        )


# ------------------------------------------------------------------ 物化
def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)  # 硬链接：同一 inode，零拷贝
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def build_yolo_layout(dataset_id: int, require_val: bool = True) -> dict:
    """
    生成 yolo/ 标准目录与 data.yaml。
    返回 {yaml_path, counts:{split:{images,instances}}, names:[...]}。
    """
    ds = dataset_service.get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")
    classes = dataset_service.list_classes(dataset_id)
    if not classes:
        raise ValueError("数据集还没有任何类别，请先创建类别并标注")
    idx_map = {c["id"]: i for i, c in enumerate(classes)}

    root = yolo_dir(dataset_id)
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    for split in settings.SPLITS:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict] = {}
    for split in settings.SPLITS:
        rows = db.query_all(
            "SELECT * FROM images WHERE dataset_id = ? AND split = ? ORDER BY sort_index",
            (dataset_id, split),
        )
        instances = 0
        considered = 0
        skipped_unlabeled = 0
        for r in rows:
            src = images_dir(dataset_id) / r["filename"]
            if not src.exists():
                continue

            anns = db.query_all(
                "SELECT class_id, xc, yc, w, h FROM annotations WHERE image_id = ? ORDER BY id",
                (r["id"],),
            )
            # 默认跳过未标注图片：否则它们会被当成"背景负样本"参与训练
            if not anns and not settings.INCLUDE_UNLABELED_IMAGES:
                skipped_unlabeled += 1
                continue

            _link_or_copy(src, root / "images" / split / r["filename"])
            lines = [
                f"{idx_map[a['class_id']]} {a['xc']:.6f} {a['yc']:.6f} {a['w']:.6f} {a['h']:.6f}"
                for a in anns
                if a["class_id"] in idx_map
            ]
            instances += len(lines)
            considered += 1
            write_label_file(root / "labels" / split / f"{Path(r['filename']).stem}.txt", lines)
        counts[split] = {
            "images": considered,
            "instances": instances,
            "skipped_unlabeled": skipped_unlabeled,
        }

    if counts["train"]["images"] == 0:
        raise ValueError("训练集为空：请先完成标注并划分数据集（train 比例 > 0）")
    if require_val and counts["val"]["images"] == 0:
        raise ValueError("验证集为空：请重新划分数据集，把 val 比例设置为大于 0")

    yaml_path = root / settings.DATASET_YAML_NAME
    payload = {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": [c["name"] for c in classes],
    }
    if counts["test"]["images"] > 0:
        payload["test"] = "images/test"
    yaml_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # 兼容 labelImg / 其它工具的 classes.txt
    (root / "classes.txt").write_text(
        "\n".join(c["name"] for c in classes), encoding="utf-8"
    )

    return {"yaml_path": yaml_path.as_posix(), "counts": counts, "names": payload["names"]}
