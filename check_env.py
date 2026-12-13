"""
环境自检：一眼看出 GPU 是否真的可用，以及不可用时该装什么。

    python check_env.py
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys

OK = "[ ok ]"
WARN = "[warn]"
BAD = "[fail]"


def main() -> int:
    print("=" * 64)
    print(" YOLO 平台环境自检")
    print("=" * 64)
    print(f"Python      : {sys.version.split()[0]}  ({platform.platform()})")

    try:
        import torch

        print(f"torch       : {torch.__version__}   (编译 CUDA: {torch.version.cuda})")
    except Exception as exc:  # noqa: BLE001
        print(f"{BAD} torch 未安装：{exc}")
        print("       pip install -r requirements.txt")
        return 1

    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"{OK} CUDA 可用 : {name}  sm_{cap[0]}{cap[1]}  {mem:.1f} GB")
    else:
        print(f"{WARN} CUDA 不可用：当前 torch 是 CPU 构建（{torch.__version__}）")
        if torch.version.cuda is None:
            print("       原因：安装的是 +cpu 版本。装 CUDA 版（任选其一）：")
            print("         pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision")
            print("         pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision")
            print("       国内网络可加：--extra-index-url https://mirrors.aliyun.com/pypi/simple/")
        else:
            print("       原因：torch 带 CUDA 但驱动/库不匹配，检查显卡驱动版本是否 ≥ 对应 CUDA")

    # 驱动信息（有 nvidia-smi 才查）
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            print(f"{OK} 驱动      : {out}")
        except Exception as exc:  # noqa: BLE001
            print(f"{WARN} nvidia-smi 调用失败：{exc}")
    else:
        print(f"{WARN} 未找到 nvidia-smi（可能没有 NVIDIA 显卡或驱动未装）")

    for mod in ("ultralytics", "cv2", "numpy", "PIL"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"{OK} {mod:<11}: {ver}")
        except Exception as exc:  # noqa: BLE001
            print(f"{BAD} {mod} 未安装：{exc}")

    # 实测：CPU vs GPU 纯前向（batch 16 @ 640）
    try:
        import time

        from ultralytics import YOLO

        from app.services import weights_service

        wp = weights_service.find_local("yolo11n.pt")
        if not wp:
            print(f"{WARN} 本地没有 yolo11n.pt，跳过量测（python fetch_weights.py yolo11n.pt）")
            return 0

        model = YOLO(str(wp))
        print("\n实测（yolo11n, batch=16, imgsz=640, 15 次取均值）")
        for dev in (["cpu"] + (["0"] if cuda_ok else [])):
            import torch as _t

            tgt = _t.device("cuda" if dev == "0" else "cpu")
            net = model.model.to(tgt).eval()
            x = _t.zeros(16, 3, 640, 640, device=tgt)
            with _t.no_grad():
                for _ in range(3):
                    net(x)
                if tgt.type == "cuda":
                    _t.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(15):
                    net(x)
                if tgt.type == "cuda":
                    _t.cuda.synchronize()
                ms = (time.perf_counter() - t0) / 15
            print(f"  {dev:<4} {ms*1000/16:6.2f} ms/张   {16/ms:6.1f} FPS")
    except Exception as exc:  # noqa: BLE001
        print(f"{WARN} 基准测试跳过：{exc}")

    print("=" * 64)
    return 0 if cuda_ok else 0


if __name__ == "__main__":
    sys.exit(main())
