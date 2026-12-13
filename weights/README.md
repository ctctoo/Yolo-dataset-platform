# weights/ — 预训练权重目录

把 `*.pt` 权重放在这里，平台会**优先使用本地文件**，完全跳过联网下载。
（`.pt` 已被 `.gitignore` 排除，不会进入版本库，避免仓库膨胀。）

## 三种获取方式

1. **自动下载（推荐，有网时）**
   ```bash
   python fetch_weights.py yolo11n.pt            # 官方源
   python fetch_weights.py yolo11n.pt --mirror   # 国内优先走镜像
   ```
   平台在提交训练时也会自动尝试下载（官方源 → 镜像），失败会立刻返回可操作的错误。

2. **手动拷贝（无外网）**
   在有网的机器上下载后拷入本目录即可：
   `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt`

3. **不用权重（纯离线冷启动）**
   训练时把模型选为 `yolo11n.yaml` / `yolov8n.yaml`，从随机初始化开始训练。

## 校验

```bash
python fetch_weights.py --list      # ✓ 表示本地已有
```

合法权重应满足：体积 ≥ 1MB、文件头为 `PK`（torch.save 的 zip 容器）。
平台下载后会做这两项检查，半截文件不会被当成有效权重。

## 常见文件名

| 文件 | 体积 | 适用 |
|------|------|------|
| `yolo11n.pt` | ≈5.4 MB | 边缘/CPU 首选 |
| `yolo11s.pt` | ≈19 MB | 精度↑，速度中等 |
| `yolo11m.pt` | ≈39 MB | 精度更高，需要 GPU |
| `yolov8n.pt` | ≈6 MB | 兼容旧工程 |
