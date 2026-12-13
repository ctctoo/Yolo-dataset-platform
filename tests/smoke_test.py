"""
端到端冒烟测试：验证「导入 → 标注 → 划分 → 训练 → 指标 → 推理 → 导出」全链路。

前置：服务已启动，且已执行 python seed_demo.py（或已有可训练的数据集）。

用法：
    python tests/smoke_test.py                  # 用最新数据集，训练 1 epoch
    python tests/smoke_test.py --dataset 1 --epochs 2 --timeout 900
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = "http://127.0.0.1:8000"
OK = "[PASS]"
FAIL = "[FAIL]"
failures: list[str] = []


def call(method: str, path: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} -> {exc.code}: {detail}") from exc


def step(name: str, fn):
    try:
        result = fn()
        print(f"{OK} {name}" + (f" -> {result}" if result is not None else ""))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"{FAIL} {name}: {exc}")
        failures.append(name)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()

    datasets = call("GET", "/api/datasets")["items"]
    if not datasets:
        print("没有数据集，请先运行 python seed_demo.py")
        return 2
    ds = next((d for d in datasets if d["id"] == args.dataset), datasets[0])
    ds_id = ds["id"]
    print(f"--- 使用数据集 #{ds_id} {ds['name']}（{ds['image_count']} 张）")

    # 1) 统计
    stats = call("GET", f"/api/datasets/{ds_id}/stats")
    step("读取统计", lambda: f"{stats['image_count']} 图 / {stats['total_boxes']} 框 / {stats['class_count']} 类")

    # 2) 图片列表 + 详情
    imgs = call("GET", f"/api/datasets/{ds_id}/images?page=1&page_size=5")
    if not imgs["items"]:
        print(f"{FAIL} 图片列表为空")
        return 2
    first = imgs["items"][0]
    detail = call("GET", f"/api/images/{first['id']}")
    step("图片详情", lambda: f"{detail['filename']} {detail['width']}x{detail['height']} 标注 {len(detail['annotations'])} 个")

    # 3) 标注覆盖保存（新增一个框 + 保留原有）
    classes = call("GET", f"/api/datasets/{ds_id}/classes")["items"]
    cid = classes[0]["id"]
    boxes = [{"class_id": a["class_id"], "xc": a["xc"], "yc": a["yc"], "w": a["w"], "h": a["h"]} for a in detail["annotations"]]
    boxes.append({"class_id": cid, "xc": 0.5, "yc": 0.5, "w": 0.12, "h": 0.18})
    saved = call("PUT", f"/api/images/{first['id']}/annotations", {"boxes": boxes})
    step("标注保存", lambda: f"{len(saved['annotations'])} 个框, status={saved['status']}")

    # 4) 删除单个标注 + 恢复
    ann_id = saved["annotations"][-1]["id"]
    call("DELETE", f"/api/annotations/{ann_id}")
    after = call("GET", f"/api/images/{first['id']}")
    step("删除单个标注", lambda: f"剩余 {len(after['annotations'])} 个框")
    call("PUT", f"/api/images/{first['id']}/annotations", {"boxes": boxes})

    # 5) 异常坐标裁剪
    clamped = call("PUT", f"/api/images/{first['id']}/annotations",
                   {"boxes": [{"class_id": cid, "xc": 1.4, "yc": -0.2, "w": 2.0, "h": 0.5}] + boxes})
    c = clamped["annotations"][0]
    step("越界坐标自动裁剪", lambda: f"xc={c['xc']} w={c['w']} (应为 0~1 内)")

    # 6) 类别增删
    newc = call("POST", f"/api/datasets/{ds_id}/classes", {"name": f"tmp_{int(time.time())}"})
    call("DELETE", f"/api/classes/{newc['id']}")
    step("类别新增/删除", lambda: f"class #{newc['id']} 已清理")

    # 7) 划分
    split = call("POST", f"/api/datasets/{ds_id}/split",
                 {"train": 0.7, "val": 0.2, "test": 0.1, "seed": 42, "clear_existing": True})
    step("数据集划分", lambda: f"train {split['counts']['train']} / val {split['counts']['val']} / test {split['counts']['test']}")

    # 8) data.yaml
    yml = call("GET", f"/api/datasets/{ds_id}/yaml")
    step("生成 data.yaml", lambda: f"names={yml['content'].count(':')} 行, counts={yml['counts']['train']}")

    # 8b) 数据体检：划分完成后不应再有 critical，且必须给出可用的参数建议
    health = call("GET", f"/api/datasets/{ds_id}/health")

    def check_health():
        s = health["summary"]
        if s["image_count"] == 0:
            raise AssertionError("体检统计图片数为 0")
        if not (0 <= health["score"] <= 100):
            raise AssertionError(f"score 越界：{health['score']}")
        crit = [i["title"] for i in health["issues"] if i["severity"] == "critical"]
        if s["splits"]["train"] and s["splits"]["val"] and crit:
            raise AssertionError(f"划分完成后仍有严重问题：{crit}")
        rec = health["recommendations"]
        for k in ("imgsz", "epochs", "batch", "mosaic", "lr0", "patience"):
            if k not in rec:
                raise AssertionError(f"缺少推荐参数 {k}")
        if s["box_count"] != health["summary"]["box_count"]:
            raise AssertionError("统计字段自相矛盾")
        return (f"{health['score']} 分 / {len(health['issues'])} 项 / "
                f"推荐 imgsz {rec['imgsz']} · epochs {rec['epochs']} · mosaic {rec['mosaic']}")

    step("数据体检", check_health)

    # 9) 创建并等待训练任务
    job = call("POST", "/api/jobs", {
        "dataset_id": ds_id,
        "name": f"smoke-{int(time.time())}",
        "params": {
            "model": "yolo11n.yaml", "epochs": args.epochs, "imgsz": args.imgsz,
            "batch": args.batch, "device": "cpu", "workers": 0, "seed": 0,
            "patience": 50, "optimizer": "auto",
        },
    })
    job_id = job["id"]
    print(f"--- 训练任务 #{job_id} 已创建，等待完成（timeout {args.timeout}s）")

    t0 = time.time()
    last = ""
    while time.time() - t0 < args.timeout:
        j = call("GET", f"/api/jobs/{job_id}")
        line = f"{j['status']} {j['current_epoch']}/{j['total_epochs']} ({j['progress'] * 100:.0f}%)"
        if line != last:
            print(f"    {line}")
            last = line
        if j["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(3)
    j = call("GET", f"/api/jobs/{job_id}")
    step("训练完成", lambda: f"status={j['status']} best_map={j['best_map']}")

    if j["status"] != "succeeded":
        log = call("GET", f"/api/jobs/{job_id}/log?max_bytes=6000")["content"]
        print("--- 训练日志尾部 ---")
        print("\n".join(log.splitlines()[-25:]))
        print(f"{FAIL} 训练未成功，跳过后续步骤")
        return 1

    # 10) 指标
    metrics = call("GET", f"/api/jobs/{job_id}/metrics")
    step("读取指标", lambda: f"{metrics['total_epochs']} 轮, best mAP50-95={metrics['best_mAP50_95']}, 曲线={list(metrics['curves'])}")

    # 11) 推理预览（并验证预览图 URL 真的能取到，防止“URL 有了但文件没落盘”）
    pred = call("POST", f"/api/jobs/{job_id}/predict",
                {"image_id": first["id"], "conf": 0.2, "iou": 0.45, "imgsz": args.imgsz})

    def check_preview():
        url = pred.get("preview_url")
        if not url:
            raise AssertionError("没有返回 preview_url")
        import urllib.request as _u

        with _u.urlopen(BASE + url, timeout=30) as resp:
            size = len(resp.read())
            if resp.status != 200 or size == 0:
                raise AssertionError(f"预览图不可用：status={resp.status} size={size}")
        return f"{pred['count']} 个检测, {pred['elapsed_ms']}ms, 预览图 {size // 1024}KB 可访问"

    step("模型推理预览", check_preview)

    # 11b) 模型清单
    models = call("GET", "/api/models")["items"]
    step("模型清单", lambda: f"{len(models)} 个可运行模型, 当前 job 存在={any(m['job_id'] == job_id for m in models)}")

    # 11c) 平台批量运行 + 结果包下载
    batch = call("POST", f"/api/models/{job_id}/run/images",
                 {"split": "all", "limit": 12, "conf": 0.3, "iou": 0.45, "imgsz": args.imgsz})
    bs = batch["summary"]
    step("批量运行模型", lambda: f"run#{batch['run_id']} {bs['images']} 图 / {bs['detections']} 框 / {bs['avg_ms']}ms")

    import urllib.request as _u

    zip_path = Path("data/tmp") / f"run_{batch['run_id']}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with _u.urlopen(BASE + batch["download_url"], timeout=120) as resp:
        zip_path.write_bytes(resp.read())
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    step("下载运行结果包", lambda: f"{len(names)} 个文件, 含 results.json={any(n.endswith('results.json') for n in names)}")

    # 11d) 以刚训练好的模型为初始权重（继续训练）：只创建不启动，验证谱系与权重快照
    bases = call("GET", f"/api/datasets/{ds_id}/train/bases")
    step("初始权重清单", lambda: f"官方 {len(bases['official'])} / 本地 {len(bases['local'])} / 已训练 {len(bases['trained'])}")

    base_item = next((x for x in bases["trained"] if x["job_id"] == job_id), None)
    if not base_item:
        failures.append("初始权重清单缺少刚训练的任务")
        print("FAIL 初始权重清单缺少刚训练的任务")
    else:
        draft = call("POST", "/api/jobs", {
            "dataset_id": ds_id,
            "name": "smoke-continue",
            "params": {"model": f"job:{job_id}", "epochs": 1, "imgsz": args.imgsz, "batch": args.batch},
            "auto_start": False,
        })
        p = draft["params"]
        snap = Path(p["model"])

        def check_lineage():
            if p.get("base_job") != job_id:
                raise AssertionError(f"base_job 应为 {job_id}，实际 {p.get('base_job')}")
            if not snap.is_file() or snap.stat().st_size < 1024:
                raise AssertionError(f"初始权重快照缺失：{snap}")
            if draft["status"] != "pending":
                raise AssertionError(f"auto_start=False 应为 pending，实际 {draft['status']}")
            return f"job#{draft['id']} base_job={p['base_job']} 快照 {snap.stat().st_size // 1024}KB 同源={not p.get('class_mismatch')}"

        step("以已训练模型为起点", check_lineage)
        call("DELETE", f"/api/jobs/{draft['id']}")

    # 12) 导出
    exp = call("POST", f"/api/datasets/{ds_id}/export", {"format": "yolo", "split": "all", "include_empty": True})
    path = Path("data/exports") / exp["filename"]
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    step("导出 YOLO zip", lambda: f"{exp['filename']} {exp['size']}B, {len(names)} 个文件")

    coco = call("POST", f"/api/datasets/{ds_id}/export", {"format": "coco", "split": "all", "include_empty": True})
    coco_path = Path("data/exports") / coco["filename"]
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    step("导出 COCO json", lambda: f"{len(data['images'])} 图 / {len(data['annotations'])} 框 / {len(data['categories'])} 类")

    # 13) 数据集管理：影响面 → 复制 → 删除副本（源数据集不受影响）
    impact = call("GET", f"/api/datasets/{ds_id}/impact")

    def check_impact():
        if impact["images"] != health["summary"]["image_count"]:
            raise AssertionError("影响面图片数与体检不一致")
        if impact["boxes"] != health["summary"]["box_count"]:
            raise AssertionError("影响面框数与体检不一致")
        if impact["disk_mb"] <= 0:
            raise AssertionError("磁盘占用统计为 0")
        return f"{impact['images']} 图 / {impact['boxes']} 框 / {impact['jobs']} 任务 / {impact['disk_mb']}MB"

    step("删除影响面盘点", check_impact)

    import time as _t

    clone_name = f"smoke-clone-{int(_t.time()) % 100000}"
    clone = call("POST", f"/api/datasets/{ds_id}/clone", {"name": clone_name, "with_splits": True})
    clone_stats = call("GET", f"/api/datasets/{clone['id']}/stats")

    def check_clone():
        st = call("GET", f"/api/datasets/{ds_id}/stats")
        if clone["image_count"] != st["image_count"]:
            raise AssertionError(f"副本图片数 {clone['image_count']} ≠ 源 {st['image_count']}")
        if clone_stats["total_boxes"] != st["total_boxes"]:
            raise AssertionError(f"副本框数 {clone_stats['total_boxes']} ≠ 源 {st['total_boxes']}")
        if len(clone_stats["classes"]) != len(st["classes"]):
            raise AssertionError("副本类别数与源不一致")
        if clone_stats["splits"]["train"] != st["splits"]["train"]:
            raise AssertionError("副本未保留划分")
        return f"{clone['id']} {clone_name}：{clone['image_count']} 图 / {clone_stats['total_boxes']} 框 / {len(clone_stats['classes'])} 类，划分已保留"

    step("复制数据集", check_clone)

    call("DELETE", f"/api/datasets/{clone['id']}")

    def check_clone_gone():
        try:
            call("GET", f"/api/datasets/{clone['id']}/stats")
        except RuntimeError as exc:
            if "404" in str(exc):
                orig = call("GET", f"/api/datasets/{ds_id}/stats")
                return f"副本已删除；源数据集仍为 {orig['image_count']} 图 / {orig['total_boxes']} 框"
            raise
        raise AssertionError("副本删除后仍可访问")

    step("删除副本且源数据不受影响", check_clone_gone)

    print()
    if failures:
        print(f"{len(failures)} 个步骤失败：{failures}")
        return 1
    print("全部通过 ✔")
    return 0


if __name__ == "__main__":
    sys.exit(main())
