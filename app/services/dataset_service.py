"""
数据集与类别领域服务。

数据集是平台的一级隔离单元：每个数据集独立持有 图片 / 类别 / 标注 / 划分 / 训练任务，
删除数据集 = 删 DB 记录（级联）+ 删磁盘目录。
"""
from __future__ import annotations

import shutil
from pathlib import Path

from app import db
from app.utils import (
    dataset_dir,
    ensure_dataset_dirs,
    images_dir,
    job_dir,
    labels_dir,
    link_or_copy,
    sanitize_filename,
    thumbs_dir,
)


# ------------------------------------------------------------------ 数据集
def create_dataset(name: str, description: str = "") -> dict:
    name = sanitize_filename(name).strip() or "dataset"
    exists = db.query_one("SELECT id FROM datasets WHERE name = ?", (name,))
    if exists:
        raise ValueError(f"数据集名称已存在：{name}")
    now = db.now_iso()
    ds_id = db.insert(
        "INSERT INTO datasets(name, description, created_at, updated_at) VALUES (?,?,?,?)",
        (name, description.strip(), now, now),
    )
    ensure_dataset_dirs(ds_id)
    return get_dataset(ds_id)  # type: ignore[return-value]


def list_datasets() -> list[dict]:
    rows = db.query_all(
        """
        SELECT d.*,
               (SELECT COUNT(*) FROM images i WHERE i.dataset_id = d.id) AS image_count,
               (SELECT COUNT(*) FROM images i WHERE i.dataset_id = d.id AND i.status = 'labeled') AS labeled_count,
               (SELECT COUNT(*) FROM classes c WHERE c.dataset_id = d.id) AS class_count,
               (SELECT COUNT(*) FROM annotations a JOIN images i2 ON a.image_id = i2.id
                 WHERE i2.dataset_id = d.id) AS box_count,
               (SELECT COUNT(*) FROM jobs j WHERE j.dataset_id = d.id) AS job_count
        FROM datasets d ORDER BY d.id DESC
        """
    )
    return rows


def get_dataset(dataset_id: int) -> dict | None:
    row = db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if not row:
        return None
    row["image_count"] = db.scalar("SELECT COUNT(*) FROM images WHERE dataset_id = ?", (dataset_id,))
    row["labeled_count"] = db.scalar(
        "SELECT COUNT(*) FROM images WHERE dataset_id = ? AND status = 'labeled'", (dataset_id,)
    )
    row["class_count"] = db.scalar("SELECT COUNT(*) FROM classes WHERE dataset_id = ?", (dataset_id,))
    return row


def update_dataset(dataset_id: int, name: str | None, description: str | None) -> dict:
    row = db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if not row:
        raise KeyError("数据集不存在")
    if name:
        name = sanitize_filename(name).strip()
        dup = db.query_one("SELECT id FROM datasets WHERE name = ? AND id != ?", (name, dataset_id))
        if dup:
            raise ValueError(f"数据集名称已存在：{name}")
    db.update(
        "UPDATE datasets SET name = ?, description = ?, updated_at = ? WHERE id = ?",
        (
            name or row["name"],
            description if description is not None else row["description"],
            db.now_iso(),
            dataset_id,
        ),
    )
    return get_dataset(dataset_id)  # type: ignore[return-value]


def dataset_impact(dataset_id: int) -> dict:
    """删除前的"影响面"盘点：让用户在确认框里看到到底会失去什么。"""
    ds = get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")

    jobs = db.query_all("SELECT id, status FROM jobs WHERE dataset_id = ?", (dataset_id,))
    running = sum(1 for j in jobs if j["status"] in ("running", "pending"))
    boxes = db.scalar(
        "SELECT COUNT(*) FROM annotations a JOIN images i ON i.id = a.image_id WHERE i.dataset_id = ?",
        (dataset_id,),
    )

    def dir_size(path: Path) -> int:
        if not path.exists():
            return 0
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    total = dir_size(dataset_dir(dataset_id))
    for j in jobs:
        total += dir_size(job_dir(j["id"]))

    return {
        "dataset_id": dataset_id,
        "name": ds["name"],
        "images": ds["image_count"],
        "labeled": ds["labeled_count"],
        "boxes": boxes,
        "classes": ds["class_count"],
        "jobs": len(jobs),
        "running_jobs": running,
        "disk_bytes": total,
        "disk_mb": round(total / 1024 / 1024, 2),
    }


def clone_dataset(dataset_id: int, name: str | None = None, with_splits: bool = True) -> dict:
    """
    复制数据集：图片走硬链接（零拷贝），类别/标注/划分全部重建为新 id。
    用途：保留原始标注做对照实验（换划分比例、清空重标、试不同增强策略）。
    训练任务不复制——任务属于某次实验，不是数据的一部分。
    """
    src = get_dataset(dataset_id)
    if not src:
        raise KeyError("数据集不存在")

    base = sanitize_filename((name or f"{src['name']}-副本").strip()) or "dataset-copy"
    final, n = base, 2
    while db.query_one("SELECT id FROM datasets WHERE name = ?", (final,)):
        final = f"{base}-{n}"
        n += 1

    now = db.now_iso()
    new_id = db.insert(
        "INSERT INTO datasets(name, description, created_at, updated_at) VALUES (?,?,?,?)",
        (final, src["description"], now, now),
    )
    ensure_dataset_dirs(new_id)

    # 类别：保持顺序与配色（顺序即训练时的 names 索引）
    cmap: dict[int, int] = {}
    for c in db.query_all("SELECT * FROM classes WHERE dataset_id = ? ORDER BY id", (dataset_id,)):
        cmap[c["id"]] = db.insert(
            "INSERT INTO classes(dataset_id, name, color, created_at) VALUES (?,?,?,?)",
            (new_id, c["name"], c["color"], now),
        )

    # 图片：DB 行 + 文件（images/labels/thumbs 三类）
    imap: dict[int, int] = {}
    src_thumbs, dst_thumbs = thumbs_dir(dataset_id), thumbs_dir(new_id)
    for im in db.query_all(
        "SELECT * FROM images WHERE dataset_id = ? ORDER BY sort_index, id", (dataset_id,)
    ):
        split = im["split"] if with_splits else "unassigned"
        new_iid = db.insert(
            """INSERT INTO images(dataset_id, filename, rel_path, width, height, file_size,
                                  md5, split, status, sort_index, imported_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (new_id, im["filename"], im["rel_path"], im["width"], im["height"], im["file_size"],
             im["md5"], split, im["status"], im["sort_index"], im["imported_at"]),
        )
        imap[im["id"]] = new_iid

        src_img = images_dir(dataset_id) / im["filename"]
        if src_img.is_file():
            link_or_copy(src_img, images_dir(new_id) / im["filename"])
        stem = Path(im["filename"]).stem
        src_lab = labels_dir(dataset_id) / f"{stem}.txt"
        if src_lab.is_file():
            link_or_copy(src_lab, labels_dir(new_id) / f"{stem}.txt")
        src_thumb = src_thumbs / f"{im['id']}.jpg"
        if src_thumb.is_file():
            link_or_copy(src_thumb, dst_thumbs / f"{new_iid}.jpg")

    # 标注
    rows = db.query_all(
        """SELECT a.* FROM annotations a JOIN images i ON i.id = a.image_id
           WHERE i.dataset_id = ? ORDER BY a.id""",
        (dataset_id,),
    )
    for a in rows:
        new_cid = cmap.get(a["class_id"])
        if new_cid is None:
            continue
        db.insert(
            """INSERT INTO annotations(image_id, class_id, xc, yc, w, h, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (imap[a["image_id"]], new_cid, a["xc"], a["yc"], a["w"], a["h"], now, now),
        )

    return get_dataset(new_id)  # type: ignore[return-value]


def delete_dataset(dataset_id: int) -> None:
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")

    # 先记下该数据集下的训练任务：DB 会级联删行，但磁盘上的 jobs/{id} 不会自己消失
    job_rows = db.query_all("SELECT id, status FROM jobs WHERE dataset_id = ?", (dataset_id,))

    # 有任务还在跑就先取消，否则子进程会继续往即将删除的目录里写
    for row in job_rows:
        if row["status"] in ("running", "pending"):
            try:
                from app.services import train_service  # 延迟导入，避免循环依赖

                train_service.cancel_job(row["id"])
            except Exception:  # noqa: BLE001
                pass

    db.update("DELETE FROM datasets WHERE id = ?", (dataset_id,))  # 级联删除子表
    shutil.rmtree(dataset_dir(dataset_id), ignore_errors=True)
    for row in job_rows:
        shutil.rmtree(job_dir(row["id"]), ignore_errors=True)


def dataset_stats(dataset_id: int) -> dict:
    """标注页/训练页共用的聚合统计。"""
    ds = get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")

    split_rows = db.query_all(
        "SELECT split, COUNT(*) AS n FROM images WHERE dataset_id = ? GROUP BY split", (dataset_id,)
    )
    splits = {s: 0 for s in ("unassigned", "train", "val", "test")}
    for r in split_rows:
        splits[r["split"]] = r["n"]

    class_rows = db.query_all(
        """
        SELECT c.id, c.name, c.color,
               COUNT(a.id) AS box_count,
               COUNT(DISTINCT a.image_id) AS image_count
        FROM classes c LEFT JOIN annotations a ON a.class_id = c.id
        WHERE c.dataset_id = ?
        GROUP BY c.id ORDER BY c.id
        """,
        (dataset_id,),
    )
    empty_classes = sum(1 for c in class_rows if c["box_count"] == 0)

    return {
        **ds,
        "splits": splits,
        "classes": class_rows,
        "empty_classes": empty_classes,
        "total_boxes": sum(c["box_count"] for c in class_rows),
        "unlabeled_count": ds["image_count"] - ds["labeled_count"],
    }


# ------------------------------------------------------------------ 类别
def list_classes(dataset_id: int) -> list[dict]:
    return db.query_all(
        """
        SELECT c.id, c.dataset_id, c.name, c.color, c.created_at,
               (SELECT COUNT(*) FROM annotations a WHERE a.class_id = c.id) AS box_count
        FROM classes c WHERE c.dataset_id = ? ORDER BY c.id
        """,
        (dataset_id,),
    )


def _next_color(dataset_id: int) -> str:
    from config.settings import CLASS_COLORS

    used = db.scalar("SELECT COUNT(*) FROM classes WHERE dataset_id = ?", (dataset_id,))
    return CLASS_COLORS[int(used) % len(CLASS_COLORS)]


def create_class(dataset_id: int, name: str, color: str | None = None) -> dict:
    if not db.query_one("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        raise KeyError("数据集不存在")
    name = name.strip()
    if not name:
        raise ValueError("类别名称不能为空")
    if db.query_one("SELECT id FROM classes WHERE dataset_id = ? AND name = ?", (dataset_id, name)):
        raise ValueError(f"类别已存在：{name}")
    cid = db.insert(
        "INSERT INTO classes(dataset_id, name, color, created_at) VALUES (?,?,?,?)",
        (dataset_id, name, color or _next_color(dataset_id), db.now_iso()),
    )
    return db.query_one("SELECT * FROM classes WHERE id = ?", (cid,))  # type: ignore[return-value]


def get_or_create_class(dataset_id: int, name: str, color: str | None = None) -> tuple[int, bool]:
    """导入已有标签时用：存在即取，不存在则建。返回 (class_id, 是否新建)。"""
    row = db.query_one("SELECT id FROM classes WHERE dataset_id = ? AND name = ?", (dataset_id, name))
    if row:
        return row["id"], False
    return create_class(dataset_id, name, color)["id"], True


def update_class(class_id: int, name: str | None, color: str | None) -> dict:
    row = db.query_one("SELECT * FROM classes WHERE id = ?", (class_id,))
    if not row:
        raise KeyError("类别不存在")
    if name and name.strip() != row["name"]:
        name = name.strip()
        if db.query_one(
            "SELECT id FROM classes WHERE dataset_id = ? AND name = ? AND id != ?",
            (row["dataset_id"], name, class_id),
        ):
            raise ValueError(f"类别已存在：{name}")
        db.update("UPDATE classes SET name = ? WHERE id = ?", (name, class_id))
    if color:
        db.update("UPDATE classes SET color = ? WHERE id = ?", (color, class_id))
    return db.query_one("SELECT * FROM classes WHERE id = ?", (class_id,))  # type: ignore[return-value]


def delete_class(class_id: int, force: bool = False) -> dict:
    """
    删除类别。默认 force=False：若仍有标注框则拒绝（409），避免静默丢标注；
    force=True：连同该类的所有标注框一起删除。
    """
    row = db.query_one("SELECT * FROM classes WHERE id = ?", (class_id,))
    if not row:
        raise KeyError("类别不存在")
    box_count = db.scalar("SELECT COUNT(*) FROM annotations WHERE class_id = ?", (class_id,))
    if box_count and not force:
        raise ValueError(f"该类别下还有 {box_count} 个标注框，确认后可强制删除")
    touched = db.query_all(
        "SELECT DISTINCT image_id FROM annotations WHERE class_id = ?", (class_id,)
    )
    db.update("DELETE FROM classes WHERE id = ?", (class_id,))
    for t in touched:
        refresh_image_status(t["image_id"])
    return {"deleted": True, "removed_boxes": box_count}


# ------------------------------------------------------------------ 状态维护
def refresh_image_status(image_id: int) -> None:
    n = db.scalar("SELECT COUNT(*) FROM annotations WHERE image_id = ?", (image_id,))
    db.update(
        "UPDATE images SET status = ? WHERE id = ?", ("labeled" if n else "unlabeled", image_id)
    )


def delete_image(image_id: int) -> None:
    row = db.query_one("SELECT * FROM images WHERE id = ?", (image_id,))
    if not row:
        raise KeyError("图片不存在")
    ds_id = row["dataset_id"]
    db.update("DELETE FROM images WHERE id = ?", (image_id,))
    stem = Path(row["filename"]).stem
    (images_dir(ds_id) / row["filename"]).unlink(missing_ok=True)
    (labels_dir(ds_id) / f"{stem}.txt").unlink(missing_ok=True)
    from app.utils import thumbs_dir

    (thumbs_dir(ds_id) / f"{image_id}.jpg").unlink(missing_ok=True)
