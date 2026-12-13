"""
数据集健康检查：把"能不能训好"这件事在训练之前量化出来。

做的是 CV 项目里最容易被跳过、又最影响最终指标的事：
  * 类别不均衡、少数类样本不足
  * 小目标占比（决定 imgsz）
  * 未标注图、空类别、验证集缺失（直接决定 mAP 是否可信）
  * 极小框 / 极端长宽比 / 贴边截断（标注质量问题）
并在最后给出一组**可直接应用的训练参数**，避免"照抄默认参数训完发现指标不行"。
"""
from __future__ import annotations

from statistics import median

from app import db
from app.services import dataset_service

# COCO 面积阈值（像素²）：small < 32², medium < 96², large >= 96²
SMALL_AREA = 32 * 32
MEDIUM_AREA = 96 * 96
TINY_SIDE_PX = 8.0        # 短边 < 8px：人眼也难标，训练几乎学不到
EXTREME_ASPECT = 5.0      # 长宽比 > 5:1
EDGE_EPS = 0.002          # 框边贴到图像边界（2‰）视为截断目标


def _issue(severity: str, key: str, title: str, detail: str, action: dict | None = None) -> dict:
    return {"id": key, "severity": severity, "title": title, "detail": detail, "action": action}


def dataset_health(dataset_id: int) -> dict:
    stats = dataset_service.dataset_stats(dataset_id)  # 不存在会抛 KeyError
    images = db.query_all(
        "SELECT id, width, height, split, status FROM images WHERE dataset_id = ?", (dataset_id,)
    )
    boxes = db.query_all(
        """SELECT a.id, a.class_id, a.xc, a.yc, a.w, a.h,
                  i.width AS img_w, i.height AS img_h,
                  i.split AS split
           FROM annotations a JOIN images i ON i.id = a.image_id
           WHERE i.dataset_id = ?""",
        (dataset_id,),
    )

    n_img = len(images)
    n_box = len(boxes)
    unlabeled = sum(1 for i in images if i["status"] != "labeled")
    splits = stats["splits"]
    classes = stats["classes"]
    class_by_id = {c["id"]: c for c in classes}

    # ---------------- 框尺寸 / 形状统计 ----------------
    small = medium = large = tiny = extreme = edge = 0
    side_list: list[float] = []
    per_class_share: dict[int, int] = {}
    for b in boxes:
        W, H = max(1, b["img_w"]), max(1, b["img_h"])
        bw, bh = b["w"] * W, b["h"] * H
        area = bw * bh
        side = min(bw, bh)
        side_list.append(side)
        per_class_share[b["class_id"]] = per_class_share.get(b["class_id"], 0) + 1

        if area < SMALL_AREA:
            small += 1
        elif area < MEDIUM_AREA:
            medium += 1
        else:
            large += 1
        if side < TINY_SIDE_PX:
            tiny += 1
        if min(bw, bh) > 0 and max(bw, bh) / min(bw, bh) > EXTREME_ASPECT:
            extreme += 1
        if (b["xc"] - b["w"] / 2 <= EDGE_EPS or b["yc"] - b["h"] / 2 <= EDGE_EPS
                or b["xc"] + b["w"] / 2 >= 1 - EDGE_EPS or b["yc"] + b["h"] / 2 >= 1 - EDGE_EPS):
            edge += 1

    def pct(n: int) -> float:
        return round(n / n_box, 4) if n_box else 0.0

    small_ratio = pct(small)
    median_side = round(median(side_list), 1) if side_list else 0.0

    # ---------------- 类别分布 ----------------
    counts = [(c["id"], c["name"], c["box_count"]) for c in classes]
    non_zero = [x for x in counts if x[2] > 0]
    if non_zero:
        major = max(non_zero, key=lambda x: x[2])
        minor = min(non_zero, key=lambda x: x[2])
        imbalance = round(major[2] / minor[2], 1) if minor[2] else None
        minority_names = [name for _cid, name, n in non_zero if n <= max(3, minor[2] * 1.2)]
    else:
        major = minor = None
        imbalance = None
        minority_names = []

    class_items = [
        {
            "id": c["id"], "name": c["name"], "color": c["color"],
            "box_count": c["box_count"], "image_count": c["image_count"],
            "share": pct(per_class_share.get(c["id"], 0)),
        }
        for c in classes
    ]

    # ---------------- 问题清单 ----------------
    issues: list[dict] = []
    if n_img == 0:
        issues.append(_issue("critical", "no-image", "没有任何图片", "先导入图片才能进行标注与训练。",
                             {"type": "view", "target": "import", "label": "去导入"}))
    if not classes:
        issues.append(_issue("critical", "no-class", "还没有类别", "至少需要 1 个类别才能标注；类别索引即训练时的 names 顺序。",
                             {"type": "view", "target": "overview", "label": "去添加"}))
    if n_img and splits["train"] == 0:
        issues.append(_issue("critical", "no-train", "训练集为空", "执行数据集划分后才能训练。",
                             {"type": "view", "target": "split", "label": "去划分"}))
    if n_img and splits["val"] == 0:
        issues.append(_issue("critical", "no-val", "验证集为空", "没有验证集时 mAP 无法评估，训练指标不可信。",
                             {"type": "view", "target": "split", "label": "去划分"}))
    if splits["train"] and splits["val"] and splits["val"] / splits["train"] < 0.1:
        issues.append(_issue("warning", "small-val", "验证集偏小",
                             f"val/train = {splits['val']}/{splits['train']}，建议验证集不少于训练集的 15%，否则指标抖动大。",
                             {"type": "view", "target": "split", "label": "调整比例"}))
    if unlabeled:
        ratio = unlabeled / n_img
        issues.append(_issue(
            "critical" if ratio > 0.5 else "warning", "unlabeled",
            f"{unlabeled} 张图片未标注",
            f"占 {ratio:.0%}。未标注图会被训练集剔除（避免当负样本），等于白占数据量。",
            {"type": "view", "target": "annotate", "label": "去标注"},
        ))
    if stats["empty_classes"]:
        issues.append(_issue("warning", "empty-class", f"{stats['empty_classes']} 个类别没有标注框",
                             "空类别的索引会占用 names，但没有任何样本可学，训练后该类别恒为 0。",
                             {"type": "view", "target": "overview", "label": "检查类别"}))
    if imbalance and imbalance >= 5 and minor:
        issues.append(_issue("warning", "imbalance", f"类别不均衡 {imbalance}:1",
                             f"最多「{major[1]}」{major[2]} 框，最少「{minor[1]}」{minor[2]} 框。"
                             f"少数类召回率通常明显偏低，建议补拍/补标少数类，或对少数类做翻转等轻量增强。",
                             {"type": "view", "target": "annotate", "label": "补标少数类"}))
    if non_zero and min(x[2] for x in non_zero) < 10:
        few = min(non_zero, key=lambda x: x[2])
        issues.append(_issue("warning", "few-samples", f"「{few[1]}」仅 {few[2]} 个框",
                             "每类建议至少 20~50 个实例，10 个以下很难稳定收敛。",
                             {"type": "view", "target": "annotate", "label": "补充样本"}))
    if small_ratio >= 0.3:
        issues.append(_issue("warning", "small-object", f"小目标占比 {small_ratio:.0%}",
                             f"短边中位数 {median_side}px。小目标需要更高分辨率：imgsz 建议 640 起，"
                             f"必要时切片推理（SAHI）或提高采集分辨率。",
                             {"type": "train", "label": "按建议训练"}))
    if tiny:
        issues.append(_issue("info", "tiny-box", f"{tiny} 个框短边 < {TINY_SIDE_PX:.0f}px",
                             "过小的框多为标注误差，训练中几乎学不到，建议放大原图重标或删除。",
                             {"type": "view", "target": "annotate", "label": "检查标注"}))
    if extreme:
        issues.append(_issue("info", "extreme-aspect", f"{extreme} 个框长宽比 > {EXTREME_ASPECT:.0f}:1",
                             "极端长宽比常见于长条目标（线缆、文字行），确认不是误框；必要时拆分标注。",
                             {"type": "view", "target": "annotate", "label": "检查标注"}))
    if edge:
        issues.append(_issue("info", "edge-box", f"{edge} 个框贴边（可能被截断）",
                             "截断目标会引入尺寸偏差，如果占比高建议补拍完整目标。"))
    if n_img and n_box / max(1, n_img) < 1:
        issues.append(_issue("info", "low-density", "平均每图目标不足 1 个",
                             f"{n_box} 框 / {n_img} 图。目标密度过低时，mosaic 能显著提升利用率。"))

    # ---------------- 训练参数建议 ----------------
    rec = {
        "imgsz": 640 if (small_ratio >= 0.3 or median_side < 96) else 512,
        "epochs": 100 if n_img < 100 else (80 if n_img < 500 else 50),
        "mosaic": 0.0 if n_img < 100 else (0.3 if small_ratio >= 0.3 else 1.0),
        "close_mosaic": 10,
        "lr0": 0.005 if n_img < 200 else 0.01,
        "patience": 0,
        "val_ratio": 0.15,
        "batch": 0,
    }
    rec["batch"] = 16 if rec["imgsz"] >= 640 else 32
    rec["patience"] = max(20, rec["epochs"] // 5)

    # ---------------- 评分 ----------------
    score = 100
    score -= 25 * sum(1 for i in issues if i["severity"] == "critical")
    score -= 8 * sum(1 for i in issues if i["severity"] == "warning")
    score -= 2 * sum(1 for i in issues if i["severity"] == "info")
    score = max(0, min(100, score))
    level = "good" if score >= 85 else ("fair" if score >= 65 else "poor")

    order = {"critical": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: order.get(i["severity"], 3))

    return {
        "dataset_id": dataset_id,
        "score": score,
        "level": level,
        "summary": {
            "image_count": n_img,
            "box_count": n_box,
            "labeled_count": n_img - unlabeled,
            "unlabeled_count": unlabeled,
            "class_count": len(classes),
            "splits": splits,
            "avg_boxes_per_image": round(n_box / n_img, 2) if n_img else 0,
            "empty_classes": stats["empty_classes"],
        },
        "classes": class_items,
        "box_stats": {
            "small": small, "medium": medium, "large": large,
            "small_ratio": small_ratio,
            "median_short_side_px": median_side,
            "tiny": tiny, "extreme_aspect": extreme, "edge": edge,
        },
        "imbalance": {
            "ratio": imbalance,
            "majority": {"name": major[1], "boxes": major[2]} if major else None,
            "minority": {"name": minor[1], "boxes": minor[2]} if minor else None,
            "minority_names": minority_names,
        },
        "issues": issues,
        "recommendations": rec,
        "rules_version": 1,
    }
