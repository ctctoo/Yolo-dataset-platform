"""
训练任务服务：创建 / 启动 / 监控 / 取消 / 指标解析。

架构选择：训练跑在**独立子进程**（app/workers/train_worker.py），而不是线程里。
理由：
  * ultralytics 训练会长时间占满 CPU/GPU，放在 API 进程里会阻塞接口；
  * 子进程可被单独 kill，实现"取消训练"；
  * 进程崩溃不会带走 Web 服务。
主进程用监控线程轮询：进程存活状态 + 日志尾部 + results.csv 增量。
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from app import db
from app.services import dataset_service, split_service, weights_service
from app.utils import is_pid_alive, job_dir
from config import settings

_lock = threading.Lock()
_processes: dict[int, subprocess.Popen] = {}
_monitor_started = False


# ------------------------------------------------------------------ 设备
def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def device_info() -> dict:
    info = {"device": "cpu", "gpu": None, "torch": None, "cuda_available": False}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device"] = "0"
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return info


# ------------------------------------------------------------------ 创建
def _run_dir(job_id: int) -> Path:
    return job_dir(job_id) / "run"


def _params_of(job: dict) -> dict:
    return db.loads(job.get("params"), {}) or {}


_JOB_REF = re.compile(r"^job:(\d+)(?:#(best|last))?$", re.IGNORECASE)


def is_job_ref(model: str | None) -> bool:
    return bool(_JOB_REF.match(str(model or "").strip()))


def job_ref_id(model: str | None) -> int | None:
    m = _JOB_REF.match(str(model or "").strip())
    return int(m.group(1)) if m else None


def job_weights(job_id: int, which: str = "best") -> Path:
    """取平台已训练任务的权重文件（best.pt / last.pt），不存在则给出可操作的报错。"""
    row = db.query_one("SELECT id, name, status, model_path FROM jobs WHERE id = ?", (job_id,))
    if not row:
        raise ValueError(f"任务 #{job_id} 不存在")
    which = (which or "best").lower()
    cands: list[Path] = []
    if which == "best" and row["model_path"]:
        cands.append(Path(row["model_path"]))
    cands.append(_run_dir(job_id) / "weights" / f"{which}.pt")
    for c in cands:
        if c.is_file() and c.stat().st_size > 1024:
            return c
    raise ValueError(
        f"任务 #{job_id}（{row['name']}）没有可用的 {which}.pt，当前状态：{row['status']}。"
        f"只有训练成功产出权重的任务才能作为初始模型。"
    )


def resolve_model(model: str) -> str:
    """
    解析模型标识：
      0) job:<id>[#last] → 平台某个已训练任务的权重（继续训练/微调）；
      1) 绝对/相对路径且文件存在 → 直接使用；
      2) weights/ 目录下有同名权重 → 用本地文件（规避 github 下载失败）；
      3) 官方模型名（.pt 首次会联网下载 / .yaml 完全离线）→ 原样返回。
    """
    raw = (model or "").strip()
    if not raw:
        raise ValueError("未指定模型")
    m = _JOB_REF.match(raw)
    if m:
        return str(job_weights(int(m.group(1)), m.group(2) or "best"))
    p = Path(raw)
    if p.is_file():
        return str(p)
    local = settings.WEIGHTS_DIR / p.name
    if local.is_file():
        return str(local)
    if raw in settings.ALLOWED_MODELS:
        return raw
    if p.suffix.lower() in (".pt", ".yaml", ".yml"):
        return raw
    raise ValueError(f"不支持的模型：{raw}。可选：{', '.join(settings.ALLOWED_MODELS)}")


def dataset_class_names(dataset_id: int) -> list[str]:
    return [
        c["name"]
        for c in db.query_all(
            "SELECT name FROM classes WHERE dataset_id = ? ORDER BY id", (dataset_id,)
        )
    ]


def base_job_meta(job_id: int) -> dict:
    """已训练任务的可复用信息（用于"以其为初始权重继续训练"）。"""
    row = db.query_one(
        """SELECT j.id, j.name, j.dataset_id, j.best_map, j.total_epochs, j.status,
                  j.model_path, d.name AS dataset_name
           FROM jobs j JOIN datasets d ON d.id = j.dataset_id
           WHERE j.id = ?""",
        (job_id,),
    )
    if not row:
        raise ValueError(f"任务 #{job_id} 不存在")
    names = dataset_class_names(row["dataset_id"])
    return {
        "job_id": row["id"],
        "name": row["name"],
        "status": row["status"],
        "dataset_id": row["dataset_id"],
        "dataset_name": row["dataset_name"],
        "best_map": row["best_map"],
        "total_epochs": row["total_epochs"],
        "classes": names,
        "nc": len(names),
        "ref": f"job:{row['id']}",
    }


def list_train_bases(dataset_id: int | None = None) -> dict:
    """
    可作为初始权重的模型清单：
      * official：官方预训练（.pt 自动下载 / .yaml 冷启动）
      * local   ：weights/ 下手工放置的权重
      * trained ：平台已训练成功、且权重仍在的模型（job:<id>）
    并针对目标数据集给出类别兼容性判断，避免"换了类别的数据集直接微调"踩坑。
    """
    target = dataset_class_names(dataset_id) if dataset_id else []
    target_lower = [n.lower() for n in target]

    official = [
        {"ref": m, "label": m, "kind": "official", "nc": None, "classes": None}
        for m in settings.ALLOWED_MODELS
    ]
    local = [
        {"ref": str(p), "label": p.name, "kind": "local", "nc": None, "classes": None,
         "size_mb": round(p.stat().st_size / 1024 / 1024, 2)}
        for p in sorted(settings.WEIGHTS_DIR.glob("*.pt"))
        if p.is_file()
    ]

    trained: list[dict] = []
    rows = db.query_all(
        """SELECT id FROM jobs
           WHERE status = 'succeeded' AND model_path IS NOT NULL
           ORDER BY id DESC"""
    )
    for r in rows:
        try:
            meta = base_job_meta(r["id"])
            weights = job_weights(r["id"], "best")
        except ValueError:
            continue
        if dataset_id and meta["dataset_id"] == dataset_id:
            # 同数据集的自身产物没有"换类别"风险，标注为同源
            compat = "same-dataset"
        elif not target:
            compat = "unknown"
        elif meta["nc"] == len(target) and [c.lower() for c in meta["classes"]] == target_lower:
            compat = "identical"          # 类别完全一致：最稳的微调起点
        elif meta["nc"] == len(target):
            compat = "same-count"         # 数量相同但名字不同：需确认索引含义
        else:
            compat = "different"          # 类别数不同：分类头会重建，只剩主干可迁移
        meta.update(
            {
                "kind": "trained",
                "ref": f"job:{r['id']}",
                "label": f"#{r['id']} {meta['name']}",
                "size_mb": round(weights.stat().st_size / 1024 / 1024, 2),
                "compat": compat,
                "exists": True,
            }
        )
        trained.append(meta)

    return {"target_classes": target, "official": official, "local": local, "trained": trained}


def create_job(dataset_id: int, name: str | None, params: dict, auto_start: bool = True) -> dict:
    ds = dataset_service.get_dataset(dataset_id)
    if not ds:
        raise KeyError("数据集不存在")

    raw_model = str(params.get("model", settings.DEFAULT_TRAIN_PARAMS["model"])).strip()
    base_job = job_ref_id(raw_model)
    model = resolve_model(raw_model)
    # 提交时就把权重准备好：本地 → 官方源 → 镜像；拿不到立刻报错，
    # 避免"任务已启动、30 秒后子进程死在下载"的糟糕体验。
    model = weights_service.ensure(model)

    params = {**settings.DEFAULT_TRAIN_PARAMS, **params}
    params["model"] = model
    params["model_ref"] = raw_model
    params["device"] = resolve_device(params["device"])

    job_name = (name or f"{Path(model).stem}-{db.now_iso().replace(':', '').replace(' ', '_')}").strip()
    jid = db.insert(
        """INSERT INTO jobs(dataset_id, name, model, status, params, total_epochs, created_at)
           VALUES (?,?,?, 'pending', ?, ?, ?)""",
        (dataset_id, job_name, model, db.dumps(params), int(params.get("epochs", 50)), db.now_iso()),
    )

    folder = job_dir(jid)
    (folder / "run").mkdir(parents=True, exist_ok=True)

    # 以已训练模型为初始权重时：把权重**复制**进本任务目录，形成自包含的快照。
    # 否则源任务被删除/重新训练（launch_job 会清空 run/）时，本任务的初始权重就消失了。
    if base_job:
        meta = base_job_meta(base_job)
        base_dir = folder / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        dest = base_dir / f"job{base_job}_{Path(model).name}"
        if Path(model).resolve() != dest.resolve():
            shutil.copy2(model, dest)
        ds_names = dataset_class_names(dataset_id)
        mismatch = (
            len(ds_names) != meta["nc"]
            or [n.lower() for n in ds_names] != [n.lower() for n in meta["classes"]]
        )
        params.update(
            {
                "model": str(dest),
                "base_job": base_job,
                "base_job_name": meta["name"],
                "base_map": meta["best_map"],
                "base_nc": meta["nc"],
                "base_classes": meta["classes"],
                "base_dataset": meta["dataset_name"],
                "class_mismatch": mismatch,
            }
        )
        db.update(
            "UPDATE jobs SET model = ?, params = ? WHERE id = ?",
            (str(dest), db.dumps(params), jid),
        )

    (folder / "params.json").write_text(db.dumps(params), encoding="utf-8")

    if auto_start:
        try:
            launch_job(jid)
        except Exception as exc:
            # 启动前置条件不满足（如未划分数据集）时，任务直接标记失败，避免卡在 pending
            db.update(
                "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
                (str(exc), db.now_iso(), jid),
            )
            raise
    return get_job(jid)  # type: ignore[return-value]


def launch_job(job_id: int) -> dict:
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise KeyError("任务不存在")
    if job["status"] == "running":
        raise ValueError("任务已在运行中")

    params = _params_of(job)
    ds_id = job["dataset_id"]

    # 重试时也重新确认权重（工程目录可能被搬走，weights/ 可能被清空）
    try:
        params["model"] = weights_service.ensure(params.get("model", ""))
    except ValueError as exc:
        db.update(
            "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
            (str(exc), db.now_iso(), job_id),
        )
        raise
    (job_dir(job_id) / "params.json").write_text(db.dumps(params), encoding="utf-8")

    # 1) 物化 YOLO 目录（标注可能已变更，训练前重建一次，保证数据最新）
    layout = split_service.build_yolo_layout(ds_id, require_val=True)
    folder = job_dir(job_id)
    (folder / "data.yaml").write_bytes(Path(layout["yaml_path"]).read_bytes())

    # 2) 清掉上一轮残留，保证指标从零开始
    run_dir = _run_dir(job_id)
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = folder / "job.log"
    log_path.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(settings.BASE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    log_fh = open(log_path, "ab", buffering=0)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "app.workers.train_worker", "--job-id", str(job_id)],
            cwd=str(settings.BASE_DIR),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
    finally:
        log_fh.close()

    with _lock:
        _processes[job_id] = proc

    db.update(
        """UPDATE jobs SET status='running', pid=?, started_at=?, progress=0,
                current_epoch=0, error=NULL, log_path=?, output_dir=?
           WHERE id = ?""",
        (
            proc.pid,
            db.now_iso(),
            str(log_path),
            str(run_dir),
            job_id,
        ),
    )
    _append_log(job_id, f"[platform] 训练进程已启动 pid={proc.pid} device={params.get('device')}")
    return get_job(job_id)  # type: ignore[return-value]


def _append_log(job_id: int, text: str) -> None:
    """平台自身事件也写进同一份日志，用户看到的是一条完整时间线。"""
    try:
        with open(job_dir(job_id) / "job.log", "a", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ 查询
def get_job(job_id: int) -> dict | None:
    row = db.query_one(
        """SELECT j.*, d.name AS dataset_name FROM jobs j
           JOIN datasets d ON d.id = j.dataset_id WHERE j.id = ?""",
        (job_id,),
    )
    if not row:
        return None
    row["params"] = db.loads(row["params"], {})
    row["metrics"] = db.loads(row["metrics"], None)
    row["has_model"] = bool(row["model_path"] and Path(row["model_path"]).exists())
    row["download_url"] = f"/api/jobs/{job_id}/model" if row["has_model"] else None
    return row


def list_jobs(dataset_id: int | None = None) -> list[dict]:
    sql = """SELECT j.*, d.name AS dataset_name FROM jobs j
             JOIN datasets d ON d.id = j.dataset_id"""
    params: list = []
    if dataset_id:
        sql += " WHERE j.dataset_id = ?"
        params.append(dataset_id)
    sql += " ORDER BY j.id DESC LIMIT 200"
    rows = db.query_all(sql, params)
    for r in rows:
        r["params"] = db.loads(r["params"], {})
        r["metrics"] = db.loads(r["metrics"], None)
        r["has_model"] = bool(r["model_path"] and Path(r["model_path"]).exists())
    return rows


def tail_log(job_id: int, max_bytes: int = settings.JOB_LOG_TAIL_BYTES) -> str:
    path = job_dir(job_id) / "job.log"
    if not path.exists():
        return ""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            fh.readline()  # 丢掉被截断的半行
        return fh.read().decode("utf-8", errors="replace")


def read_log(
    job_id: int,
    offset: int | None = None,
    max_bytes: int = 65536,
) -> dict:
    """
    增量读日志：
      * offset=None → 返回尾部 max_bytes（首屏/切回标签页时用）；
      * offset=N    → 只返回 N 之后的新内容（轮询用，避免反复拉整份日志）。
    同时返回新的 offset，前端可以只 append 新增文本、不重建 DOM
    —— 这样滚动位置、文本选中都不会被打断。
    """
    path = job_dir(job_id) / "job.log"
    if not path.exists():
        return {"content": "", "offset": 0, "size": 0, "truncated": False, "has_more": False}

    size = path.stat().st_size
    truncated = False

    with open(path, "rb") as fh:
        if offset is None or offset < 0 or offset > size:
            # 首屏：只取尾部，并从整行开始，避免半个汉字被截断
            start = max(0, size - max_bytes)
            fh.seek(start)
            data = fh.read()
            truncated = start > 0
            if truncated:
                nl = data.find(b"\n")
                if nl >= 0:
                    data = data[nl + 1:]
            new_offset = size
        else:
            fh.seek(offset)
            data = fh.read(max_bytes)
            new_offset = offset + len(data)

    return {
        "content": data.decode("utf-8", errors="replace"),
        "offset": new_offset,
        "size": size,
        "truncated": truncated,
        "has_more": new_offset < size,
    }


# ------------------------------------------------------------------ 指标
def read_metrics(job_id: int) -> dict:
    """
    解析 ultralytics 的 results.csv。
    返回原始表格 + 前端直接可用的曲线（losses / mAP / precision / recall）。
    """
    csv_path = _run_dir(job_id) / "results.csv"
    if not csv_path.exists():
        return {"available": False, "reason": "训练尚未产生 results.csv"}

    try:
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = list(csv.reader(fh))
    except OSError as exc:
        return {"available": False, "reason": f"读取指标失败：{exc}"}

    if len(reader) < 2:
        return {"available": False, "reason": "指标文件尚无数据行"}

    header = [h.strip() for h in reader[0]]
    rows: list[list[float]] = []
    for raw in reader[1:]:
        if not raw or len(raw) != len(header):
            continue
        try:
            rows.append([float(x) for x in raw])
        except ValueError:
            continue
    if not rows:
        return {"available": False, "reason": "指标文件解析为空"}

    def col(keyword: str) -> int | None:
        for i, h in enumerate(header):
            if keyword in h:
                return i
        return None

    def series(keyword: str) -> list[float | None]:
        i = col(keyword)
        return [round(r[i], 6) for r in rows] if i is not None else []

    idx_map = {
        "train_box_loss": col("train/box_loss"),
        "train_cls_loss": col("train/cls_loss"),
        "train_dfl_loss": col("train/dfl_loss"),
        "val_box_loss": col("val/box_loss"),
        "val_cls_loss": col("val/cls_loss"),
        "precision": col("metrics/precision"),
        "recall": col("metrics/recall"),
        "mAP50": col("metrics/mAP50(") or col("mAP50"),
        "mAP50_95": col("metrics/mAP50-95"),
        "lr": col("lr/pg0"),
    }
    epochs = [int(r[0]) if r else i + 1 for i, r in enumerate(rows)]
    curves = {
        name: ([round(r[i], 6) if i is not None else None for r in rows])
        for name, i in idx_map.items()
        if i is not None
    }

    last = {h: round(rows[-1][i], 6) for i, h in enumerate(header)}
    best_map50_95 = max((r[idx_map["mAP50_95"]] for r in rows) if idx_map["mAP50_95"] is not None else [0.0])

    return {
        "available": True,
        "columns": header,
        "rows": [[round(v, 6) for v in r] for r in rows],
        "epochs": epochs,
        "curves": curves,
        "last": last,
        "best_mAP50_95": round(float(best_map50_95), 6),
        "total_epochs": len(rows),
    }


# ------------------------------------------------------------------ 监控
def _progress_from_log(job_id: int, total: int) -> tuple[int, float]:
    """日志里 '  3/50  ...' 这种行能拿到当前 epoch，比只读 csv 更实时。"""
    text = tail_log(job_id, 32768)
    current = 0
    for line in text.splitlines()[-60:]:
        head = line.strip().split()[0] if line.strip() else ""
        if "/" in head:
            a, _, b = head.partition("/")
            if a.isdigit() and b.isdigit() and int(b) > 0:
                current = max(current, int(a))
    if total <= 0:
        total = 1
    return current, min(1.0, current / total)


def refresh_job(job_id: int) -> None:
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job or job["status"] != "running":
        return

    metrics = read_metrics(job_id)
    total = int(job["total_epochs"] or 1)
    cur_epoch, progress = _progress_from_log(job_id, total)
    if metrics.get("available"):
        cur_epoch = max(cur_epoch, int(metrics["total_epochs"]))
        progress = max(progress, min(1.0, cur_epoch / total))

    proc = _processes.get(job_id)
    alive = (proc.poll() is None) if proc else is_pid_alive(job["pid"])

    fields = {
        "progress": round(progress, 4),
        "current_epoch": cur_epoch,
    }
    if metrics.get("available"):
        fields["metrics"] = db.dumps(metrics.get("last"))
        fields["best_map"] = metrics.get("best_mAP50_95")

    if alive:
        db.update(
            "UPDATE jobs SET progress=?, current_epoch=?, metrics=COALESCE(?,metrics), best_map=COALESCE(?,best_map) WHERE id=?",
            (fields["progress"], fields["current_epoch"], fields.get("metrics"), fields.get("best_map"), job_id),
        )
        return

    # 进程已退出 → 判定最终状态
    code = proc.returncode if proc else None
    best = _run_dir(job_id) / "weights" / "best.pt"
    last = _run_dir(job_id) / "weights" / "last.pt"
    model_path = best if best.exists() else (last if last.exists() else None)

    if model_path and (code in (None, 0)):
        status, error = "succeeded", None
    else:
        status = "failed"
        tail = tail_log(job_id, 4000).strip().splitlines()[-12:]
        error = "\n".join(tail) or f"训练进程异常退出(code={code})"

    db.update(
        """UPDATE jobs SET status=?, progress=?, current_epoch=?, metrics=COALESCE(?,metrics),
               best_map=COALESCE(?,best_map), model_path=?, error=?, finished_at=?, pid=NULL
           WHERE id=?""",
        (
            status,
            1.0 if status == "succeeded" else fields["progress"],
            cur_epoch,
            fields.get("metrics"),
            fields.get("best_map"),
            str(model_path) if model_path else None,
            error,
            db.now_iso(),
            job_id,
        ),
    )
    with _lock:
        _processes.pop(job_id, None)
    _append_log(job_id, f"[platform] 任务结束：{status}" + (f"（{error}）" if error else ""))


def monitor_loop() -> None:
    while True:
        try:
            running = db.query_all("SELECT id FROM jobs WHERE status = 'running'")
            for r in running:
                refresh_job(int(r["id"]))
            # pending 任务没人认领（例如服务重启），直接判失败，避免永久卡住
            stale = db.query_all(
                "SELECT id FROM jobs WHERE status='pending' AND created_at < datetime('now','localtime','-10 minutes')"
            )
            for r in stale:
                db.update(
                    "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
                    ("任务未成功启动（可能是服务重启导致）", db.now_iso(), r["id"]),
                )
        except Exception as exc:  # noqa: BLE001  监控线程不能死
            print(f"[monitor] {exc}", file=sys.stderr, flush=True)
        time.sleep(settings.MONITOR_INTERVAL)


def start_monitor() -> None:
    global _monitor_started
    if _monitor_started:
        return
    _monitor_started = True
    # 服务重启后内存里的 Popen 句柄会丢失。此时：
    #   * 训练进程还活着 → 继续按 pid 监控（用户重启 Web 不会中断训练）；
    #   * 进程已不存在 → 标记失败，避免任务永久卡在 running。
    running = db.query_all("SELECT id, pid FROM jobs WHERE status = 'running'")
    orphaned = [r for r in running if not is_pid_alive(r["pid"])]
    for r in orphaned:
        db.update(
            "UPDATE jobs SET status='failed', error=?, finished_at=?, pid=NULL WHERE id=?",
            ("服务重启且训练进程已不存在，请重新提交任务", db.now_iso(), r["id"]),
        )
    pending = db.query_all("SELECT id FROM jobs WHERE status = 'pending'")
    for r in pending:
        db.update(
            "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
            ("任务未成功启动（服务重启导致）", db.now_iso(), r["id"]),
        )
    if orphaned or pending:
        print(
            f"[platform] 启动清理：{len(orphaned)} 个中断任务标记失败，"
            f"{len(pending)} 个未启动任务标记失败，{len(running) - len(orphaned)} 个任务继续监控",
            flush=True,
        )

    t = threading.Thread(target=monitor_loop, name="job-monitor", daemon=True)
    t.start()


# ------------------------------------------------------------------ 取消 / 删除
def cancel_job(job_id: int) -> dict:
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise KeyError("任务不存在")
    if job["status"] not in ("running", "pending"):
        raise ValueError(f"任务当前状态为 {job['status']}，无需取消")

    proc = _processes.get(job_id)
    pid = job["pid"] or (proc.pid if proc else None)
    if sys.platform == "win32" and pid:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True, check=False,
        )
    elif pid:
        try:
            os.kill(int(pid), 15)
        except OSError:
            pass

    db.update(
        "UPDATE jobs SET status='cancelled', error=?, finished_at=?, pid=NULL WHERE id=?",
        ("用户取消", db.now_iso(), job_id),
    )
    _append_log(job_id, "[platform] 用户取消了训练任务")
    with _lock:
        _processes.pop(job_id, None)
    return get_job(job_id)  # type: ignore[return-value]


def delete_job(job_id: int) -> None:
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise KeyError("任务不存在")
    if job["status"] == "running":
        cancel_job(job_id)
    db.update("DELETE FROM jobs WHERE id = ?", (job_id,))
    shutil.rmtree(job_dir(job_id), ignore_errors=True)


def rebuild_dataset_yaml(job_id: int) -> dict:
    """重新生成 data.yaml（用户改了类别/划分后可手动刷新）。"""
    job = db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if not job:
        raise KeyError("任务不存在")
    layout = split_service.build_yolo_layout(job["dataset_id"])
    (job_dir(job_id) / "data.yaml").write_bytes(Path(layout["yaml_path"]).read_bytes())
    return layout
