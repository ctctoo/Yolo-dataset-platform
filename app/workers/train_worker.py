"""
独立训练进程（由 train_service 以子进程方式拉起）。

隔离原因：ultralytics 会占用大量 CPU/GPU 与内存、会写环境、可能崩溃；
放进独立进程后，API 服务始终可用，且可以精确 kill 实现取消。

用法：
    python -u -m app.workers.train_worker --job-id 12
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from config import settings


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO 训练工作进程")
    parser.add_argument("--job-id", type=int, required=True)
    args = parser.parse_args()

    folder = settings.JOBS_DIR / str(args.job_id)
    params_path = folder / "params.json"
    yaml_path = folder / "data.yaml"
    if not params_path.exists() or not yaml_path.exists():
        print(f"[worker] 缺少 params.json 或 data.yaml：{folder}", flush=True)
        return 2

    params = json.loads(params_path.read_text(encoding="utf-8"))

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        print(f"[worker] 依赖导入失败：{exc}", flush=True)
        traceback.print_exc()
        return 3

    print(
        f"[worker] ultralytics={ultralytics.__version__} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} device={params.get('device')}",
        flush=True,
    )
    print(f"[worker] model={params['model']}", flush=True)
    if params.get("base_job"):
        print(
            f"[worker] 初始权重来自已训练任务 #{params['base_job']} {params.get('base_job_name', '')}"
            f"（mAP50-95={params.get('base_map')}, nc={params.get('base_nc')}）",
            flush=True,
        )
    if params.get("class_mismatch"):
        print(
            "[worker] 注意：本数据集类别与初始模型不一致，分类头会被重建（骨干权重仍会迁移）；"
            "若想最大程度复用，请让数据集的类别名与顺序与源模型一致",
            flush=True,
        )
    print(f"[worker] data={yaml_path}", flush=True)

    kwargs = {k: params[k] for k in settings.TRAIN_PARAM_KEYS if k in params}
    if sys.platform == "win32":
        # Windows 下多进程 DataLoader 容易卡死，强制单进程读取
        kwargs["workers"] = 0

    kwargs.update(
        {
            "data": str(yaml_path),
            "project": str(folder),
            "name": "run",
            "exist_ok": True,
            "plots": True,
            "verbose": True,
            "device": params.get("device", "cpu"),
        }
    )

    try:
        model = YOLO(params["model"])
        model.train(**kwargs)
    except KeyboardInterrupt:
        print("[worker] 收到中断信号，训练中止", flush=True)
        return 130
    except Exception:  # noqa: BLE001
        print("[worker] 训练异常：", flush=True)
        traceback.print_exc()
        return 1

    best = folder / "run" / "weights" / "best.pt"
    print(f"[worker] 训练完成，best={best} exists={best.exists()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
