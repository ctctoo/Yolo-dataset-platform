"""
在线标注服务。

坐标约定（与 YOLO 完全一致）：
  xc, yc 为中心点，w, h 为宽高，全部除以图像宽高归一化到 [0,1]。
  好处：前端缩放/后端换分辨率都不需要换算，导出标签零转换。

双写策略：
  SQLite 是唯一事实来源；每次标注变更同步重写 images 对应的 labels/*.txt，
  这样磁盘上的数据集随时可被 ultralytics / labelImg 直接复用。
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from app import db
from app.services import dataset_service
from app.utils import (
    clamp_box,
    images_dir,
    labels_dir,
    thumbs_dir,
    write_label_file,
)
from config import settings


def media_url(path: Path) -> str:
    """把 data/ 下的绝对路径转成可静态访问的 URL（对中文/&/空格等做百分号编码）。"""
    rel = path.relative_to(settings.DATA_DIR).as_posix()
    return "/media/" + quote(rel)


def class_index_map(dataset_id: int) -> dict[int, int]:
    """class_id -> YOLO 类别索引（按类别创建顺序，即训练时 names 的下标）。"""
    rows = db.query_all("SELECT id FROM classes WHERE dataset_id = ? ORDER BY id", (dataset_id,))
    return {r["id"]: i for i, r in enumerate(rows)}


# ------------------------------------------------------------------ 查询
def list_images(
    dataset_id: int,
    split: str | None = None,
    status: str | None = None,
    keyword: str | None = None,
    page: int = 1,
    page_size: int = 60,
) -> dict:
    where = ["dataset_id = ?"]
    params: list = [dataset_id]
    if split and split != "all":
        where.append("split = ?")
        params.append(split)
    if status and status != "all":
        where.append("status = ?")
        params.append(status)
    if keyword:
        where.append("filename LIKE ?")
        params.append(f"%{keyword}%")

    clause = " AND ".join(where)
    total = int(db.scalar(f"SELECT COUNT(*) FROM images WHERE {clause}", params, 0))
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    offset = (page - 1) * page_size

    rows = db.query_all(
        f"""SELECT i.*, (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id) AS box_count
            FROM images i WHERE {clause}
            ORDER BY i.sort_index, i.id LIMIT ? OFFSET ?""",
        (*params, page_size, offset),
    )
    items = [
        {
            "id": r["id"],
            "filename": r["filename"],
            "width": r["width"],
            "height": r["height"],
            "split": r["split"],
            "status": r["status"],
            "box_count": r["box_count"],
            "thumb_url": media_url(thumbs_dir(dataset_id) / f"{r['id']}.jpg"),
            "url": media_url(images_dir(dataset_id) / r["filename"]),
        }
        for r in rows
    ]
    return {"total": total, "page": page, "page_size": page_size, "items": items}


def get_image(image_id: int) -> dict:
    row = db.query_one(
        """SELECT i.*, d.name AS dataset_name FROM images i
           JOIN datasets d ON d.id = i.dataset_id WHERE i.id = ?""",
        (image_id,),
    )
    if not row:
        raise KeyError("图片不存在")
    ds_id = row["dataset_id"]

    anns = db.query_all(
        """SELECT a.*, c.name AS class_name, c.color AS class_color
           FROM annotations a JOIN classes c ON c.id = a.class_id
           WHERE a.image_id = ? ORDER BY a.id""",
        (image_id,),
    )
    idx_map = class_index_map(ds_id)
    annotations = [
        {
            "id": a["id"],
            "class_id": a["class_id"],
            "class_name": a["class_name"],
            "class_color": a["class_color"],
            "class_index": idx_map.get(a["class_id"], -1),
            "xc": a["xc"],
            "yc": a["yc"],
            "w": a["w"],
            "h": a["h"],
        }
        for a in anns
    ]

    # 标注时的前后翻页：返回同筛选序列下的相邻图片 id
    neighbors = db.query_all(
        "SELECT id FROM images WHERE dataset_id = ? ORDER BY sort_index, id", (ds_id,)
    )
    ids = [n["id"] for n in neighbors]
    pos = ids.index(image_id) if image_id in ids else -1
    return {
        "id": row["id"],
        "dataset_id": ds_id,
        "filename": row["filename"],
        "width": row["width"],
        "height": row["height"],
        "split": row["split"],
        "status": row["status"],
        "url": media_url(images_dir(ds_id) / row["filename"]),
        "annotations": annotations,
        "prev_id": ids[pos - 1] if pos > 0 else None,
        "next_id": ids[pos + 1] if 0 <= pos < len(ids) - 1 else None,
        "index": pos + 1,
        "total": len(ids),
    }


# ------------------------------------------------------------------ 写入
def _validate_class(dataset_id: int, class_id: int) -> None:
    if not db.query_one(
        "SELECT id FROM classes WHERE id = ? AND dataset_id = ?", (class_id, dataset_id)
    ):
        raise ValueError(f"类别不存在或不属于该数据集：class_id={class_id}")


def replace_annotations(image_id: int, boxes: list[dict]) -> dict:
    """
    整图覆盖式保存：前端编辑器的"保存"语义最直观，且天然幂等。
    校验：类别归属、坐标范围、框退化；保存后重写标签文件并刷新图片状态。
    """
    img = db.query_one("SELECT * FROM images WHERE id = ?", (image_id,))
    if not img:
        raise KeyError("图片不存在")
    ds_id = img["dataset_id"]
    if len(boxes) > 1000:
        raise ValueError("单张图片标注框过多（>1000）")

    prepared = []
    for b in boxes:
        cid = int(b["class_id"])
        _validate_class(ds_id, cid)
        xc, yc, w, h = clamp_box(float(b["xc"]), float(b["yc"]), float(b["w"]), float(b["h"]))
        prepared.append((cid, xc, yc, w, h))

    now = db.now_iso()
    with db.tx() as conn:
        conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
        conn.executemany(
            """INSERT INTO annotations(image_id, class_id, xc, yc, w, h, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            [(image_id, cid, xc, yc, w, h, now, now) for cid, xc, yc, w, h in prepared],
        )

    sync_label_file(image_id)
    dataset_service.refresh_image_status(image_id)
    return get_image(image_id)


def delete_annotation(annotation_id: int) -> dict:
    row = db.query_one("SELECT * FROM annotations WHERE id = ?", (annotation_id,))
    if not row:
        raise KeyError("标注不存在")
    db.update("DELETE FROM annotations WHERE id = ?", (annotation_id,))
    sync_label_file(row["image_id"])
    dataset_service.refresh_image_status(row["image_id"])
    return {"deleted": True, "image_id": row["image_id"]}


def sync_label_file(image_id: int) -> None:
    """把 DB 中的标注写成 YOLO txt（类别索引用数据集内顺序）。"""
    img = db.query_one("SELECT * FROM images WHERE id = ?", (image_id,))
    if not img:
        return
    ds_id = img["dataset_id"]
    idx_map = class_index_map(ds_id)

    rows = db.query_all(
        """SELECT class_id, xc, yc, w, h FROM annotations
           WHERE image_id = ? ORDER BY id""",
        (image_id,),
    )
    lines = [
        f"{idx_map.get(r['class_id'], 0)} {r['xc']:.6f} {r['yc']:.6f} {r['w']:.6f} {r['h']:.6f}"
        for r in rows
    ]
    labels_dir(ds_id).mkdir(parents=True, exist_ok=True)
    write_label_file(labels_dir(ds_id) / f"{Path(img['filename']).stem}.txt", lines)
