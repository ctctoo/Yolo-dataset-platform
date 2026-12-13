<div align="center">

# YOLO 数据集与训练平台

**一个跑在本机的 YOLO 数据闭环工作台**：导入 → 标注 → 体检 → 训练 → 评估 → 推理 → 导出，不需要 Docker、不需要前端构建、不需要云服务。

[![CI](https://github.com/ctctoo/Yolo-dataset-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ctctoo/Yolo-dataset-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.1xx-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-ee4c2c?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv5%20%7C%20v8%20%7C%20v11-0b23bf)

[快速开始](#2-快速开始) · [操作手册](docs/USER_MANUAL.md) · [接口文档](#6-接口约定) · [界面预览](#14-界面预览)

</div>

---

## 为什么做这个

标注工具只管标注，训练脚本只管训练，中间靠人搬文件——数据格式错、类别对不上、训练集里有未标注图、
小数据集用默认参数训出来 mAP 是 0，这些坑每次都要重踩一遍。

这个平台把整条链路收进一个进程：**标注即训练数据**（归一化坐标存库并双写 YOLO 标签），
训练前自动物化 `data.yaml`，训练跑在独立子进程（可取消、不拖死接口），
并在训练前用「数据体检」把注定训不好的数据拦下来。

| 你会省掉的事 | 平台做法 |
|--------------|----------|
| 手动整理 `images/` `labels/` `data.yaml` | 库里改标注，训练前自动重建标准目录（硬链接，不复制图片） |
| 训完才知道 val 是空的 / 有 30% 图没标 | 训练前体检，红线问题直接拦截，并给可执行动作 |
| 换个划分比例就得重来一遍 | 复制数据集（硬链接零拷贝）做对照实验 |
| 每次都要手敲训练命令和参数 | 参数表单 + 任务存档 + 指标曲线 + 一键重训 |
| 训好的模型只会"预览一张图" | 批量跑数据集 / 上传图片 / 视频逐帧 / 结果打包；`predict.py` 可脱离 Web 部署 |

## 界面一览

<table>
<tr>
<td width="50%"><img src="docs/screenshots/overview.png" alt="概览"><br><sub><b>概览</b>：上手流程按状态点亮，数据体检一屏看完</sub></td>
<td width="50%"><img src="docs/screenshots/annotate.png" alt="在线标注"><br><sub><b>在线标注</b>：Canvas 画框 / 8 点缩放 / 快捷键 / 自动保存</sub></td>
</tr>
<tr>
<td><img src="docs/screenshots/train.png" alt="训练"><br><sub><b>训练</b>：参数分三段，可从已训练模型继续</sub></td>
<td><img src="docs/screenshots/metrics.png" alt="指标"><br><sub><b>指标</b>：loss / mAP / P / R 曲线实时解析</sub></td>
</tr>
</table>

> 完整图集见 [界面预览](#14-界面预览)，逐步操作见 **[操作手册](docs/USER_MANUAL.md)**。

## 目录

| 章节 | 内容 |
|------|------|
| [1. 能力矩阵](#1-能力矩阵) | 每个阶段做了什么、实现要点 |
| [2. 快速开始](#2-快速开始) | 装依赖、开 GPU、取权重、启动、体验数据 |
| [3. 项目结构](#3-项目结构) | 目录树与模块职责 |
| [4. 数据存储设计](#4-数据存储设计) | 磁盘布局、数据库表 |
| [5. 核心模块实现要点](#5-核心模块实现要点) | 导入校验 / 标注坐标 / 划分物化 / 训练监控 / 体检 / 数据集管理 |
| [6. 接口约定](#6-接口约定) | REST API 与参数说明 |
| [7. 前端交互](#7-前端交互) | 各页面交互与快捷键 |
| [8. 运行训练好的模型](#8-运行训练好的模型) | CLI + 平台内推理 |
| [9. 性能参考](#9-性能参考本机实测) | CPU vs GPU 实测数据 |
| [10. 避坑指南](#10-避坑指南) | 真实踩过的坑 |
| [11. 已知边界](#11-已知边界) | 不支持什么、为什么 |
| [12. 持续集成](#12-持续集成github-actions) | CI 流水线 |
| [13. License](#13-license) | MIT |
| [14. 界面预览](#14-界面预览) | 全部截图 |

> 只想用、不想看实现？直接读 **[操作手册](docs/USER_MANUAL.md)**（14 节，含快捷键、报错对照表、效率技巧）。

---


## 1. 能力矩阵

| 阶段 | 功能 | 实现要点 |
|------|------|----------|
| 数据导入 | 多图上传 / zip 压缩包 / 服务器本地目录 | 安全解压（防 Zip Slip / Zip Bomb）、MD5 去重、逐张校验 |
| 格式校验 | 解码检测、分辨率区间、EXIF 方向纠正、统一 RGB | 校验失败逐条返回原因，不中断整批 |
| 已有标注迁移 | zip/目录内的 `labels/*.txt` + `data.yaml`/`classes.txt` | 自动建类别、支持分割标签转外接框 |
| 类别管理 | 增删改、配色、每类框数/图片数统计 | 类别 id 顺序即训练时的 `names` 索引 |
| **数据集管理** | 新建 / 重命名 / 复制 / 删除（影响面盘点 + 输入名称确认） | 复制走硬链接零拷贝；删除级联清理任务产物与磁盘目录 |
| 在线标注 | 画框、选中、拖动、8 点缩放、删除、切换类别 | 归一化坐标入库，与 YOLO 标签 1:1 |
| 数据划分 | train/val/test 比例、seed 复现、未分配保护 | 比例非零则至少 1 张，避免空 val 导致训练失败 |
| **数据体检** | 类别不均衡、小目标占比、标注质量、划分完整性 + 参数推荐 | 训练前拦截"注定训不好"的数据，规则可解释、分数可量化 |
| 训练配置 | 模型/epochs/imgsz/batch/device/优化器/增强 | 参数白名单 + Pydantic 范围校验并存档 |
| 任务管理 | 创建/取消/重试/删除、实时日志、进度 | 独立子进程训练，监控线程解析日志与 `results.csv` |
| 指标可视化 | loss / mAP50 / mAP50-95 / P / R 曲线 | 直接解析 `results.csv`，Canvas 折线图零依赖 |
| 结果预览 | best.pt 推理，预测框叠图 + TP/FP/FN 对比 | 模型按路径缓存，与人工标注做 IoU 贪心匹配 |
| **运行模型** | 批量跑数据集、上传图片、视频逐帧推理、结果打包下载 | `run_service` + `runs` 表；输出带框图/视频 + JSON/CSV |
| **命令行部署** | 单图/文件夹/视频/摄像头/RTSP，测速 | `predict.py`，不依赖 Web 服务即可在现场运行 |
| 导出 | YOLO zip / COCO json | 以数据库标注为准，导出前重建标签 |

---

## 2. 快速开始

```bash
# 1) 依赖（已有 venv 可跳过）
python -m pip install -r requirements.txt

# 2) 可选：GPU 加速（有 NVIDIA 显卡时，约 2GB 下载；CPU 训练可跳过）
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
#    国内网络可加：--extra-index-url https://mirrors.aliyun.com/pypi/simple/
python check_env.py            # 自检：CUDA 是否可用 + CPU/GPU 实测 FPS

# 3) 预训练权重（有网时平台会自动下载；受限网络建议先手动取一次）
python fetch_weights.py yolo11n.pt

# 4) 启动（默认 http://127.0.0.1:8000 ）
python run.py
#    Windows 也可直接双击 start.bat（自动开浏览器）

# 5) 可选：生成 24 张合成图片并导入，用于体验完整链路
python seed_demo.py --count 24

# 6) 可选：端到端冒烟测试（含 1 epoch 训练）
python tests/smoke_test.py --epochs 1 --imgsz 320
```

环境变量：

| 变量 | 默认 | 说明 |
|------|------|------|
| `YOLO_PLATFORM_HOST` | `127.0.0.1` | 设 `0.0.0.0` 允许局域网访问 |
| `YOLO_PLATFORM_PORT` | `8000` | 端口 |
| `YOLO_PLATFORM_DATA_DIR` | `./data` | 数据目录（可指向大容量盘） |

> **预训练权重（重要）**：`yolo11n.pt` 首次使用需要从 GitHub Releases 下载。若网络受限
> （典型报错 `Download failure ... SSLCertVerificationError: unable to get local issuer certificate`），
> 有三个办法：① `python fetch_weights.py yolo11n.pt`（自动试官方源与镜像）；
> ② 在有网机器下好 `.pt` 拷进 `weights/` 目录（平台优先使用本地文件）；
> ③ 训练时选 `yolo11n.yaml` 从零训练，完全离线。
> 平台在**提交训练时**就会校验/尝试下载权重，失败立刻返回可操作的错误，不会跑到一半才挂。
> 详见 [`weights/README.md`](weights/README.md)。

---

## 3. 项目结构

```
yolo训练工作台/
├── run.py                        # 启动入口（uvicorn）
├── predict.py                    # 推理 CLI：图片/文件夹/视频/摄像头/RTSP + 测速
├── fetch_weights.py              # 预训练权重下载（官方源 + 镜像回退，--list 查看本地）
├── check_env.py                  # 环境自检：CUDA/驱动/依赖 + CPU vs GPU 实测 FPS
├── seed_demo.py                  # 合成数据生成 + 一键导入
├── requirements.txt
├── config/
│   └── settings.py               # 路径 / 限额 / 模型白名单 / 默认训练参数
├── app/
│   ├── main.py                   # FastAPI 实例、静态挂载、异常映射
│   ├── db.py                     # SQLite 连接池(线程局部) + schema + 事务
│   ├── schemas.py                # Pydantic 出入参（含范围校验）
│   ├── utils.py                  # 图片校验/落盘、YOLO 标签读写、进程探活
│   ├── routers/
│   │   ├── datasets.py           # 数据集/类别/导入/划分/导出
│   │   ├── annotations.py        # 图片列表、标注 CRUD
│   │   ├── jobs.py               # 训练任务、日志、指标、推理、下载
│   │   └── system.py             # 健康检查、环境能力探测
│   ├── services/
│   │   ├── dataset_service.py    # 数据集与类别领域逻辑、统计
│   │   ├── import_service.py     # 三条导入入口 + 校验 + 标签解析
│   │   ├── annotation_service.py # 标注写入 + 标签文件双写
│   │   ├── split_service.py      # 划分 + YOLO 目录物化
│   │   ├── train_service.py      # 任务生命周期 + 监控线程
│   │   ├── inference_service.py  # best.pt 推理 + 与 GT 对比
│   │   ├── run_service.py        # 模型运行：批量图片/上传/视频 + 结果落盘
│   │   ├── weights_service.py    # 权重获取与预检（本地 → 官方源 → 镜像，404 快速失败）
│   │   ├── health_service.py     # 数据体检：均衡性/尺寸/标注质量/划分 + 训练参数建议
│   │   └── export_service.py     # YOLO / COCO 导出
│   └── workers/
│       └── train_worker.py       # 独立训练子进程
├── web/
│   ├── index.html
│   └── static/{style.css, api.js, charts.js, annotate.js, app.js}
├── tests/
│   └── smoke_test.py             # 全链路冒烟测试
├── tools/
│   └── cleanup.py                # 清理孤儿任务/数据集目录与过期预览图（默认预览模式）
├── weights/                      # 预训练权重目录（*.pt 不入库，见 weights/README.md）
├── docs/
│   ├── USER_MANUAL.md            # 操作手册（面向使用者：流程 / 快捷键 / 报错对照）
│   └── screenshots/              # README 与手册引用的界面截图
└── data/                         # 运行期数据（可整体备份/迁移）
```

---

## 4. 数据存储设计

### 4.1 磁盘布局

```
data/
├── app.db                        # SQLite（WAL 模式）
├── datasets/{dataset_id}/
│   ├── images/xxx.jpg            # 原图（已 RGB 化、EXIF 已纠正）
│   ├── labels/xxx.txt            # 与图片同名的 YOLO 标签（DB 标注的双写副本）
│   ├── thumbs/{image_id}.jpg     # 缩略图（标注页九宫格）
│   ├── splits/{train,val,test}.txt   # 划分清单（便于核对）
│   └── yolo/                     # 训练用标准目录（训练前重建）
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       ├── data.yaml             # path/train/val/nc/names
│       └── classes.txt
├── jobs/{job_id}/
│   ├── params.json               # 训练参数快照（可复用/复查）
│   ├── data.yaml                 # 训练时的配置副本
│   ├── job.log                   # 完整日志（含平台事件）
│   ├── predictions/              # 推理预览图
│   └── run/                      # ultralytics 输出：weights/best.pt、results.csv、混淆矩阵
└── exports/                      # 导出产物
```

**为什么用硬链接**：`yolo/images/*` 与 `datasets/images/*` 指向同一 inode，切分/重训不会复制图片，
GB 级数据集也能秒级完成；跨盘时自动降级为 `shutil.copy2`。

### 4.2 数据库表

| 表 | 关键字段 | 说明 |
|----|----------|------|
| `datasets` | `name`(唯一), `description` | 一级隔离单元 |
| `classes` | `dataset_id`, `name`, `color` | `UNIQUE(dataset_id,name)`；id 顺序 = YOLO 类别索引 |
| `images` | `filename`, `width/height`, `md5`, `split`, `status`, `sort_index` | `UNIQUE(dataset_id,md5)` 天然去重 |
| `annotations` | `image_id`, `class_id`, `xc/yc/w/h` | 归一化坐标，级联删除 |
| `jobs` | `status`, `params`(json), `progress`, `metrics`(json), `model_path`, `pid` | 任务状态机 |

状态约定：`images.status ∈ {unlabeled, labeled}`、`images.split ∈ {unassigned, train, val, test}`、
`jobs.status ∈ {pending, running, succeeded, failed, cancelled}`。

---

## 5. 核心模块实现要点

### 5.1 导入校验（`import_service.py`）

- **安全解压**：拒绝绝对路径与 `..`（Zip Slip）、限制条目数与解压体积（Zip Bomb）、
  修复 Windows GBK 打包的中文文件名。
- **图片规范化**：`Image.open → load` 真解码（截断文件会被发现）、`ImageOps.exif_transpose` 纠正方向、
  统一转 RGB（带 alpha 转 PNG），分辨率越界直接拒绝。
- **去重**：对规范化后的字节算 MD5，批内 + 库内双重去重。
- **标签迁移**：按 `images/ → labels/` 约定找标签；支持检测格式（5 列）与分割格式（>6 列取外接框）；
  类别名从 `data.yaml(names)` / `classes.txt` / `obj.names` 解析，缺名则补 `class_N`。

### 5.2 标注坐标（`annotation_service.py`）

统一使用 YOLO 的归一化中心点坐标 `(xc, yc, w, h)`：

- 前端画框 → 像素坐标 → 除以宽高入库；后端再 `clamp` 到 `[0,1]` 并保证最小边长（防退化框）。
- 换分辨率、换显示尺寸都不需要换算；导出标签零转换。
- 每次变更同步重写 `labels/*.txt`，磁盘数据随时可被 labelImg / ultralytics 直接复用。
- 保存语义是「整图覆盖」（`PUT /api/images/{id}/annotations`），天然幂等，避免增量同步的脏状态。

### 5.3 划分与物化（`split_service.py`）

```python
_split(rows, ratios, seed) → 写回 images.split
build_yolo_layout(dataset) → 硬链接图片 + 由 DB 生成标签 + 写 data.yaml
```

- 未勾选「重新划分」时只处理 `unassigned` 的图片，保护人工调整结果。
- 比例非零但算出 0 张时强制给 1 张，避免 `val` 为空导致 ultralytics 直接报错。
- 训练前必重建（标注可能已改），保证「标注即训练数据」。

### 5.4 训练与监控（`train_service.py` + `train_worker.py`）

```text
API 进程                         训练子进程
  create_job ──► pending
  launch_job ──► Popen(python -u -m app.workers.train_worker --job-id N)
  monitor_loop(每 2s)
     ├─ 解析日志尾部 "3/50" → current_epoch / progress（实时）
     ├─ 解析 run/results.csv  → metrics / best_map
     └─ 进程退出 → succeeded(有 best.pt) / failed(附日志尾部 12 行)
```

- 子进程隔离：训练占满 CPU/GPU 不阻塞接口；可以精确 `taskkill /T` 取消。
- `workers` 在 Windows 下强制为 0（多进程 DataLoader 易卡死）。
- 服务重启后残留的 `pending` 任务会被判失败，不会永久卡住。

### 5.5 推理与导出

- `POST /api/jobs/{id}/predict`：加载 `best.pt`（按路径缓存），返回归一化检测框 + 叠框预览图 URL，
  并对同一张图的 GT 做 IoU(0.5) 贪心匹配，输出 `TP/FP/FN` 供抽样验收。
- 导出以 DB 为唯一事实来源：YOLO zip（images + labels + data.yaml + classes.txt + README）、
  COCO json（`bbox` 为绝对像素 xywh）。

### 5.6 继续训练（以已训练模型为起点）

任何**训练成功且有权重**的任务，都可以直接作为下一次训练的初始权重，不必再从 COCO 预训练或冷启动开始。

```text
POST /api/jobs   {"dataset_id": 2,
                  "params": {"model": "job:4", "epochs": 5, "lr0": 0.002}}
                  ↑ job:<id> 取该任务的 best.pt；job:<id>#last 取 last.pt
```

处理链路（`train_service.create_job`）：

```text
job:4 ─► resolve_model ─► 校验 jobs.model_path / run/weights/best.pt 存在
      ─► 复制快照到 data/jobs/{新任务}/base/job4_best.pt   ← 关键
      ─► params 记录谱系：base_job / base_job_name / base_map / base_nc / base_classes / class_mismatch
      ─► 类别一致性判断（与目标数据集比对名称与顺序）
```

- **为什么要复制快照**：`launch_job` 每次都会清空本任务 `run/`。若不复制，源任务被删除或被「重新训练」后，
  这个任务就再也无法复现。复制后每个任务自包含，5 MB 级权重成本可忽略。
- **类别一致性**（UI 与日志都会提示）：

| 情况 | 分类头 | 建议 |
|------|--------|------|
| 同数据集 / 类别名与顺序完全一致 | 全部迁移 | `lr0` 降到 0.001–0.005，`epochs` 20–50，`patience` 调小 |
| 类别数相同但名称不同 | 结构可迁移，语义按索引对齐 | 先确认索引含义，否则会把 A 类学成 B 类 |
| 类别数不同 | **重建分类头**，仅骨干迁移 | 等效于在自定义数据上微调预训练权重，别期待 1 epoch 收敛 |

实测（`demo-shapes` 40 图 / 2 类 / RTX 4070 / 320px）：

| 起点 | 达到 mAP50-95 0.879 所需 |
|------|--------------------------|
| `yolo11n.yaml` 冷启动 | **100 epoch**（≈7 min） |
| `yolo11n.pt` 预训练 | 3 epoch 到 0.650，需数十轮 |
| `job:4`（本数据集已训练模型） | **1 epoch**（3.0 s/epoch） |

前端：训练页「基础模型（初始权重）」下拉按 官方预训练 / 冷启动结构 / 本地 `weights/` / 平台已训练模型 分组，
选中已训练模型会显示来源任务、数据集、mAP 与类别兼容性提示；任务详情里的「以此继续训练」可一键带入；
任务卡与详情会标注 `← #4` 谱系。

### 5.7 数据体检（`health_service.py`）

训练前把"这份数据能不能训好"量化为分数与可执行动作，避免"照抄参数训完才发现问题"。

```text
GET /api/datasets/{id}/health
→ {score, level, summary, classes, box_stats, imbalance, issues[], recommendations, rules_version}
```

**检查项与判定**（阈值集中在 `health_service.py` 顶部，可调）：

| 维度 | 规则 | 严重度 |
|------|------|--------|
| 数据存在性 | 无图片 / 无类别 / train 为空 / val 为空 | critical |
| 标注覆盖 | 未标注图 > 50% 为 critical，否则 warning | critical / warning |
| 类别完整性 | 有类别但 0 个框 | warning |
| 类别不均衡 | 最多/最少 ≥ 5:1；单类 < 10 框 | warning |
| 目标尺寸 | 小目标（面积 < 32²）占比 ≥ 30%；短边 < 8px | warning / info |
| 标注质量 | 长宽比 > 5:1；框边贴图像边界（2‰ 内） | info |
| 划分比例 | val/train < 10% | warning |
| 目标密度 | 平均每图 < 1 个目标 | info |

评分：`100 − 25×critical − 8×warning − 2×info`，截断到 0–100；`≥85 good / ≥65 fair / <65 poor`。

**参数推荐**（随数据规模与目标尺寸变化，前端「应用推荐参数」一键写入表单）：

| 参数 | 规则 |
|------|------|
| `imgsz` | 小目标 ≥30% 或短边中位 <96px → 640，否则 512 |
| `epochs` | 图 <100 → 100；<500 → 80；否则 50 |
| `mosaic` | 图 <100 → 0；小目标多 → 0.3；否则 1.0 |
| `lr0` | 图 <200 → 0.005，否则 0.01 |
| `batch` | imgsz ≥640 → 16，否则 32 |
| `patience` | max(20, epochs/5) |

实测（临时构造的问题数据集，10 图 / 22 框 / 3 类）：

```
score 4 (poor)
critical  训练集为空 / 验证集为空
warning   3 张未标注 / 1 个空类别 / 不均衡 21:1 / square 仅 1 框 / 小目标 32%
info      7 个极小框 / 7 个极端长宽比 / 7 个贴边
推荐      imgsz 640 · epochs 100 · mosaic 0 · lr0 0.005
```

干净数据集（40 图 / 78 框 / 2 类 / 4:1 划分）评 100 分且无 issue，
说明规则不会把正常数据误判（该断言已进入 smoke 回归）。

### 5.8 数据集管理闭环

数据集是平台一级隔离单元，四类操作都在侧栏与概览页可达：

| 操作 | 行为 | 注意点 |
|------|------|--------|
| 新建 | 建 DB 行 + `data/datasets/{id}/{images,labels,thumbs,splits,yolo}` | 名称唯一（`sanitize_filename` 过滤非法字符） |
| 重命名 | 只改 `datasets.name` | 磁盘目录按 id 命名，改名不动任何文件 |
| 复制 | `POST /datasets/{id}/clone` | 图片/标签/缩略图**硬链接**（同盘零拷贝），类别与标注重建新 id，划分可保留；**不复制训练任务** |
| 删除 | `DELETE /datasets/{id}` | 先取消运行中的任务，再级联删子表 + `rmtree` 数据集目录与各 `jobs/{id}`；要求输入名称二次确认 |

`GET /datasets/{id}/impact` 是删除确认框的数据源（实测 4998 图数据集 0.28s）：

```json
{"images":4998,"labeled":0,"boxes":0,"classes":0,"jobs":0,"disk_mb":180.21}
```

去重口径：`UNIQUE(dataset_id, md5)` 只在数据集内去重，因此复制数据集不会触发"重复图片"冲突；
副本删掉后源数据与硬链接目标都完好（smoke 有此断言）。

---

## 6. 接口约定

统一前缀 `/api`，请求/响应均为 JSON；错误返回 `{"detail": "中文说明"}`，状态码 `400/404/422`。
交互式文档：`http://127.0.0.1:8000/docs`。

### 数据集与类别

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/datasets` | 数据集列表（含图片/类别/标注数） |
| POST | `/api/datasets` | 创建，body `{name, description}` |
| GET | `/api/datasets/{id}` | 详情 |
| PATCH | `/api/datasets/{id}` | 改名/改描述 |
| DELETE | `/api/datasets/{id}` | 删除（级联 + 清磁盘） |
| GET | `/api/datasets/{id}/stats` | 聚合统计（分布、每类框数、空类数） |
| GET | `/api/datasets/{id}/classes` | 类别列表 |
| POST | `/api/datasets/{id}/classes` | 新增类别 `{name, color?}` |
| PATCH | `/api/classes/{cid}` | 改名/改色 |
| DELETE | `/api/classes/{cid}?force=` | 删除；有框时需 `force=true` 连带删框 |

### 导入 / 划分 / 导出

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/datasets/{id}/import/images` | multipart `files[]` 多图上传 |
| POST | `/api/datasets/{id}/import/zip` | multipart `file` 压缩包（含标签则自动导入） |
| POST | `/api/datasets/{id}/import/directory?path=&recursive=` | 服务器本地目录导入 |
| GET | `/api/datasets/{id}/split` | 当前分布 |
| POST | `/api/datasets/{id}/split` | `{train,val,test,seed,clear_existing}` |
| GET | `/api/datasets/{id}/yaml` | 生成并返回 `data.yaml` 预览 |
| POST | `/api/datasets/{id}/export` | `{format:"yolo"|"coco", split, include_empty}` |
| GET | `/api/exports/{filename}` | 下载导出文件 |
| GET | `/api/datasets/{id}/storage` | 磁盘目录与分布（便于迁移核对） |

导入报告结构：

```json
{"imported":24,"skipped":2,"failed":1,"with_labels":24,"boxes":49,
 "classes_created":["circle","square"],
 "skipped_items":[{"file":"a.jpg","reason":"与已有图片重复(id=3)"}],
 "failed_items":[{"file":"b.png","reason":"分辨率过小 8x8，最小 16px"}]}
```

### 标注

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/datasets/{id}/images?split=&status=&keyword=&page=&page_size=` | 分页列表（含缩略图/框数） |
| GET | `/api/images/{id}` | 图片 + 标注 + 前后张 id |
| PUT | `/api/images/{id}/annotations` | 整图覆盖保存 `{boxes:[{class_id,xc,yc,w,h}]}` |
| DELETE | `/api/annotations/{aid}` | 删除单个框 |
| DELETE | `/api/images/{id}` | 删除图片（含标签/缩略图） |
| GET | `/media/...` | 静态图片直出（浏览器缓存） |

### 训练任务

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/jobs` | `{dataset_id, name?, params, auto_start?}` 创建并启动（`auto_start=false` 只建任务不跑） |
| GET | `/api/datasets/{id}/train/bases` | 可作为初始权重的模型（官方 / 本地 / 已训练，含 mAP、类别、兼容性） |
| GET | `/api/datasets/{id}/health` | 数据体检：评分、问题清单、目标尺寸分布、类别占比、推荐参数 |
| POST | `/api/datasets/{id}/clone` | `{name?, with_splits?}` 复制数据集（硬链接图片、重建类别与标注，不含任务） |
| GET | `/api/datasets/{id}/impact` | 删除前影响面：图片/标注/类别/任务/磁盘占用 |
| GET | `/api/jobs?dataset_id=` | 任务列表 |
| GET | `/api/jobs/{jid}` | 详情（状态/进度/指标/模型路径） |
| GET | `/api/jobs/{jid}/log?offset=&max_bytes=` | 日志读取。`offset` 为字节游标：不带则返回尾部（首屏），带上则只返回增量（轮询用），配合 `size/has_more` 可做流式追加 |
| GET | `/api/jobs/{jid}/metrics` | 原始表格 + 曲线 + best mAP |
| POST | `/api/jobs/{jid}/cancel` | 取消（kill 进程树） |
| POST | `/api/jobs/{jid}/launch` | 重新训练/重试 |
| DELETE | `/api/jobs/{jid}` | 删除任务与产物 |
| GET | `/api/jobs/{jid}/model` | 下载 `best.pt` |
| POST | `/api/jobs/{jid}/predict` | `{image_id, conf, iou, imgsz}` 推理 + GT 对比 |
| POST | `/api/jobs/{jid}/predict/upload` | multipart 任意图片推理 |

`GET /api/jobs/{jid}/metrics` 返回：

```json
{"available":true,"epochs":[1,2,3],"total_epochs":3,
 "curves":{"train_box_loss":[...],"mAP50":[...],"mAP50_95":[...],"precision":[...],"recall":[...],"lr":[...]},
 "last":{"epoch":3,"metrics/mAP50(B)":0.91},"best_mAP50_95":0.62}
```

### 模型运行（推理）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/models?dataset_id=` | 可运行模型清单（训练成功且权重存在） |
| POST | `/api/models/{jid}/run/images` | `{image_ids?\\|split, limit, conf, iou, imgsz}` 批量跑数据集 |
| POST | `/api/models/{jid}/run/upload` | multipart `files[]` + `?conf=&iou=&imgsz=` |
| POST | `/api/models/{jid}/run/video` | multipart `file` + `?conf=&iou=&imgsz=&stride=&max_frames=` |
| GET | `/api/runs?job_id=&dataset_id=&limit=` | 运行记录列表 |
| GET | `/api/runs/{rid}` | 单次运行详情（含逐图明细、视频地址） |
| GET | `/api/runs/{rid}/download` | 打包下载（zip：图片/视频/JSON/CSV） |

运行结果结构：

```json
{"run_id":2,"kind":"images","summary":{"images":20,"detections":37,"avg_ms":20.0,"fps":50.1,
 "class_counts":{"circle":19,"square":18},
 "compare":{"tp":37,"fp":0,"fn":1,"precision":1.0,"recall":0.9737}},
 "items":[{"filename":"demo_000.jpg","count":2,"preview_url":"/media/jobs/4/runs/.../x.jpg"}],
 "download_url":"/api/runs/2/download"}
```

视频返回 `summary.frames_processed / stride / fps` 与 `video_url`。

### 训练参数（`params`）

| 参数 | 默认 | 范围/可选 |
|------|------|-----------|
| `model` | `yolo11n.pt` | 白名单 / `weights/` 本地权重 / 绝对路径 / **`job:<id>`**（已训练任务，可加 `#last`） |
| `epochs` | 50 | 1–1000 |
| `imgsz` | 640 | 64–2048 |
| `batch` | 16 | 1–512 |
| `device` | `auto` | `auto` / `cpu` / `0` / `0,1` |
| `optimizer` | `auto` | `auto/SGD/AdamW` |
| `lr0` / `lrf` | 0.01 / 0.01 | >0 |
| `patience` | 50 | 早停轮数 |
| `workers` | 2 | Windows 下强制 0 |
| `mosaic/degrees/translate/scale/fliplr/flipud/hsv_*` | 见 settings | 数据增强 |
| `amp` / `cache` / `cos_lr` | true/false/false | 布尔 |

其它字段（`extra`）会被拒绝（`422`），避免误传参数导致训练行为不可控。

---

## 7. 前端交互

| 区域 | 说明 |
|------|------|
| 左侧栏 | 数据集切换、新建；悬停即出现重命名 / 复制 / 删除（删除需输入名称确认） |
| 概览 | 统计卡、**数据体检卡**（评分 / 4 项指标 / 问题清单 / 完整报告）、上手流程、类别表、`data.yaml` 结构 |
| 数据导入 | 三种入口 + 拖拽 + 导入报告（失败原因逐条列出） |
| 在线标注 | 左：缩略图九宫格 + **状态分段（全部 / 未标注 / 已标注，带计数）** + 划分筛选 + 搜索；中：Canvas；右：类别 & 本图框列表；未标注图虚线边框，「未标注」里保存后自动跳下一张 |
| 数据划分 | 比例输入 + 常用预设 + seed + 重新划分 + 分布条 |
| 训练 | 体检横幅（分数 + 待处理项 + 一键应用推荐参数）+ 参数表单（基础/优化/增强三段，初始权重分组选择）+ 任务列表 + 详情（日志 / 指标曲线 / 结果预览） |
| 训练日志 | 按字节游标**增量追加**，不重建 DOM：不闪、不跳滚动、不打断选中；支持「跟随最新 / 清屏 / 复制 / 下载」，向上滚动自动暂停跟随 |
| 模型推理 | 选模型 → 选来源（数据集 / 上传图片 / 视频）→ 看带框结果、类别分布、逐图明细、下载结果包；带运行历史 |
| 导出 | 格式与范围选择、产物下载、格式说明 |

标注快捷键：

| 操作 | 快捷键 |
|------|--------|
| 画框 | 在空白处拖动 |
| 选中/移动 | 点击框 / 拖动框内 |
| 缩放框 | 拖动 8 个手柄 |
| 切换类别（并改选中框的类别） | `1`–`9` |
| 删除选中框 | `Delete` / `Backspace` |
| 撤销 | `Ctrl+Z` |
| 保存 | `Ctrl+S` |
| 上一张 / 下一张 | `←` / `→` |
| 跳到下一张未标注 | `U` |
| 画布缩放 | 滚轮（以光标为锚点） |
| 平移 | 空格 + 拖动 / 中键拖动 |

---

## 8. 运行训练好的模型

训练产出是 `data/jobs/{job_id}/run/weights/best.pt`，两种方式运行它：

### 8.1 命令行（部署到现场用这个）

```bash
# 用平台上第 4 号任务的模型（自动去 DB 找 best.pt）
python predict.py --model job:4 --source demo.jpg

# 文件夹批量 + 保存标注图/JSON/CSV，并指定阈值
python predict.py --model weights/best.pt --source D:/imgs --conf 0.4 \
    --save-json out.json --csv out.csv

# 视频：每 2 帧处理一次，输出带框 mp4
python predict.py --model weights/best.pt --source demo.mp4 --stride 2

# 摄像头实时演示（按 q 退出；无桌面加 --no-show）
python predict.py --model weights/best.pt --source 0

# 纯测速（不弹窗、不存图）
python predict.py --model weights/best.pt --source D:/imgs --benchmark 50 --no-show
```

| 参数 | 说明 |
|------|------|
| `--model/-m` | 权重路径，或 `job:<id>` 复用平台训练结果 || `--source/-s` | 图片 / 文件夹 / 视频 / `0`(摄像头) / `rtsp://…` |
| `--conf` `--iou` `--imgsz` `--device` | 推理参数（device: auto/cpu/0） |
| `--classes person,helmet` | 只保留指定类别 |
| `--stride` `--max-frames` | 视频跳帧与帧数上限 |
| `--save-txt` `--save-json` `--csv` | 输出 YOLO 标签 / JSON / CSV |
| `--no-show` `--no-save-img` | 无桌面环境、只出数据 |

输出目录（默认 `runs/predict/`）：带框图、可选 `labels/*.txt`、视频 `*_pred.mp4`。

### 8.2 平台内运行（Web「模型推理」页）

选模型 → 选来源 → 运行，结果直接看图看数：

| 来源 | 行为 | 产物 |
|------|------|------|
| 数据集图片 | 按 `split` + 数量取样，自动与人工标注对比 | 带框图、TP/FP/FN、P/R |
| 上传图片 | 拖入新图，无需入库 | 带框图 + 逐图明细 |
| 视频 | 逐帧推理（可跳帧/限帧） | `annotated.mp4` + 帧级统计 |

运行结果统一落在 `data/jobs/{job_id}/runs/{时间戳}_{类型}/`，含 `results.json`、`results.csv`，
并生成一条 `runs` 记录，可回看、可「下载结果包」（zip，含图片/视频/CSV/JSON）。

> 单次上限：图片 200 张、视频 300MB / 1200 帧。更大规模或需要摄像头流，请用 `predict.py`。

### 8.3 实测运行性能（imgsz=320）

| 场景 | CPU | GPU（RTX 4070） |
|------|-----|------------------|
| 平台批量 20 张 | 20–43 ms/张（23–50 FPS，随负载波动） | **10.8 ms/张，93 FPS** |
| 平台批量 40 张 @640 | — | **6.2 ms/张，161 FPS** |
| 上传 2 张 | 23 ms/张 | ≈9 ms/张 |
| 视频 90 帧（解码+推理+编码） | ≈18 ms/帧，49 FPS | 受编码器限制，提升有限 |
| CLI 30 张（含首次加载 1.5s） | 总 2.13 s，稳态 ≈22 ms/张 | 首次加载更久（CUDA 初始化），稳态由 batch 决定 |

> 批量推理走**一次 submit 整批**（`predict_many`），这是 GPU 能吃满的前提；逐张调用会被每帧提交开销吃掉 90% 算力。
> 模型加载（CPU 1.5–2.7 s / GPU 含 CUDA 初始化 7 s）单独计入 `model_load_ms`，不计入单张耗时。

---

## 9. 性能参考（本机实测）

测试机：i7-12800HX / RTX 4070 Laptop 8GB（sm_89）/ torch 2.14.1+cu130 / ultralytics 8.4.236。

### 9.1 CPU vs GPU（yolo11n 纯网络前向，15 次均值）

| 场景 | CPU | GPU | 加速比 |
|------|-----|-----|--------|
| batch 16 @320 | 17.15 ms/张（58 FPS） | **1.49 ms/张（673 FPS）** | **11.5×** |
| batch 16 @640 | 66.71 ms/张（15 FPS） | **2.25 ms/张（445 FPS）** | **29.6×** |
| batch 1 @320（单张实时） | 57.6 ms | 21.6 ms | 2.7× |
| 训练 demo 集 32 图 @320 bs16 | ≈3.9 s/epoch | **≈1.4 s/epoch** | 2.8× |
| FP16 GEMM 4096³ | — | 7.9 TFLOPS | — |
| 推理显存峰值 | — | 48 MB / 8188 MB | — |

> **单张为什么只快 2.7 倍**：Windows WDDM 每次 kernel 提交都有固定开销，小模型单帧算力只有几十微秒，
> 其余全是提交/同步成本。吃满 GPU 要靠**批处理**（平台的批量推理已改成一次 submit 整批）或 TensorRT / CUDA Graph。

### 9.2 平台端到端

| 操作 | 实测 |
|------|------|
| 批量推理 20 张 @320（含画框与落盘） | 10.8 ms/张，93 FPS |
| 批量推理 40 张 @640（含画框与落盘） | 6.2 ms/张，161 FPS |
| 导入 40 张（校验 + 去重 + 缩略图 + 78 框标签解析） | ≈ 1.5 s |
| 划分 + 物化 `yolo/`（硬链接 40 图） | < 1 s |
| 训练 100 epoch @320px，batch 8（32 train / 6 val，CPU 版 torch） | ≈ 14 min（≈ 8.5 s/epoch） |
| 冷启动（`yolo11n.yaml`，mosaic=0）100 epoch 收敛 | **mAP50 = 1.000，mAP50-95 = 0.879** |
| 预训练微调 3 epoch @320 | mAP50-95 = 0.650 |
| 视频 90 帧（解码+推理+编码，CPU 版 torch） | ≈ 18 ms/帧，49 FPS |
| 导出 YOLO zip（40 图 80 框） | < 1 s，153 KB |

> 说明：上表是「合成图形」这种极易分的数据，真实业务数据 mAP 会明显更低；
> 关键是同一套流程能跑通并给出可量化的评估结果。

**小数据集训练建议**（< 100 张时最影响收敛的几项）：

```jsonc
{"epochs": 100, "imgsz": 320, "batch": 8, "mosaic": 0.0,
 "scale": 0.4, "translate": 0.05, "cos_lr": true, "patience": 100}
```

- `mosaic=0`：只有十几张图时，mosaic 把目标拼得更小，冷启动很难学起来（实测 40 epoch + mosaic=1 的 mAP50-95 只有 0.045，改 mosaic=0 后 100 epoch 到 0.879）。
- 有预训练权重时把 `epochs` 降到 30–50 通常就够，且比冷启动稳定得多。

容量与选型建议：

| 数据规模 | 建议 |
|----------|------|
| < 5k 图 | 默认配置即可；`workers=2`（Windows 0），`cache=False` |
| 5k–50k 图 | `cache=true`（内存/磁盘缓存）；`batch` 按显存调；标注页靠分页 + 缩略图 |
| > 50k 图 | 用「本地目录导入」避免 HTTP 上传；建议 SSD + `cache=true` |
| GPU 训练 | 装 CUDA 版 torch 后 `device=auto` 自动用 GPU；`python check_env.py` 可自检是否真的可用 |

> 若检测到 GPU 但 `torch.cuda.is_available()` 为 False，平台会显示「CPU 训练」：
> 说明装的是 `+cpu` 构建，按 §2 第 2 步换 CUDA 版，然后 `python check_env.py` 复核。

---

## 10. 避坑指南

| 现象 | 原因 | 处理 |
|------|------|------|
| 训练报 `val 为空` | 只划分了 train 或 val 比例为 0 | 重新划分，val ≥ 0.1 |
| 训练 500 / 无 best.pt | `*.pt` 权重下载失败（网络） | 权重放 `weights/`，或用 `.yaml` 冷启动 |
| 报 `Download failure for .../yolo11n.pt` | 本机连不上 GitHub Releases（证书拦截/墙） | `python fetch_weights.py yolo11n.pt`；或把 `.pt` 拷进 `weights/`；或改用 `yolo11n.yaml` |
| mAP 恒为 0 | 1 epoch 冷启动 / 类别无标注样本 | 增加 epoch；确认每类都有标注（概览页「空类别」提示） |
| 标签未生效 | 改了标注但没重新训练 | 每次 `launch_job` 都会重建 `yolo/`，确认任务已重启 |
| 标注框错位 | 图片被 EXIF 旋转过 | 导入时已 `exif_transpose` 纠正，勿用未经平台的图片替换源文件 |
| Windows 训练卡住 | DataLoader 多进程 | 平台已强制 `workers=0`（实测 `workers=4` 反而更慢：34.5s → 41.4s） |
| 装了 CUDA torch 仍显示 CPU | 驱动版本低于 wheel 的 CUDA 要求，或装的是 `+cpu` | `python check_env.py` 看 `编译 CUDA` 与驱动版本；降级到 `cu126` |
| GPU 单张推理不比 CPU 快多少 | Windows WDDM 每帧提交开销，小模型被通信主导 | 用批量推理（平台已批处理）/ 增大 batch / TensorRT |
| 中文文件名乱码 | zip 由 Windows 打包（GBK） | 导入时已尝试 `cp437→gbk` 还原 |
| 磁盘占用翻倍 | 跨盘导致硬链接降级为复制 | 把 `data/` 放到与数据集同盘 |

---

## 11. 已知边界

- 单人/小团队工具定位：无账号体系与权限隔离，默认只监听 `127.0.0.1`；
  要多人用请在前面加 Nginx Basic Auth，或自行接入鉴权中间件。
- 训练监控依赖 `results.csv` 与日志格式；ultralytics 大版本升级后若改列名，
  `read_metrics()` 的关键字匹配（`metrics/mAP50`、`train/box_loss` 等）可能需要微调。
- 服务重启不会恢复运行中的训练进程（进程已脱离父进程），会把任务判为失败，需重新提交。
- 标注仅支持检测框（BBox）；分割多边形导入时会转成外接框。
- 平台内推理是同步接口：单次图片 ≤200 张、视频 ≤300MB/≤1200 帧；超长视频或实时流请用 `predict.py`（支持摄像头与 RTSP，边跑边出结果）。
- 「继续训练」不是 `resume`：不会恢复优化器/学习率调度状态，epoch 从 0 重新计数（平台按微调语义实现，跨数据集也成立）。
  要严格断点续训需用 ultralytics 原生的 `resume=True`，它对数据/参数一致性要求更苛刻，当前未开放。

---

## 11.1 磁盘维护

运行久了会积累两类垃圾：删除数据集时遗留的孤儿任务目录、以及每次「运行推理」产生的临时预览图。

```bash
python tools/cleanup.py               # 预览：能清出多少、清哪些
python tools/cleanup.py --apply       # 执行
python tools/cleanup.py --keep 20 --apply   # 每个任务保留最近 20 张预览图
```

只清理 `data/jobs/{id}`、`data/datasets/{id}`（DB 中已不存在的）与 `jobs/*/predictions/`，
不会碰任何仍在使用的图片、标注与权重。

## 12. 持续集成（GitHub Actions）

`.github/workflows/ci.yml`：push / PR 到 `main` 或手动触发时执行两个 Job。

| Job | 内容 | 耗时（参考） |
|-----|------|--------------|
| `static-check` | `compileall` + `import app.main`（路由注册）+ `node --check` 前端 JS（不装 torch，秒级） | ≈ 30 s |
| `smoke` | 装 torch CPU 版 + ultralytics → 起服务 → `seed_demo.py --count 12` → 训练 1 epoch @160px → 标注/划分/指标/推理/导出全链路 | ≈ 3–6 min |

失败时自动上传 `server.log` 与任务日志（artifact 保留 7 天）。

本地等价自检：

```bash
python -m compileall -q app config tests && python -c "import app.main"
for f in web/static/*.js; do node --check "$f"; done
python run.py &            # 另开终端
python seed_demo.py --count 12
python tests/smoke_test.py --epochs 1 --imgsz 160 --batch 4
```

## 13. License

[MIT](LICENSE) © 2026 Dajak Chan (ctctoo)

## 14. 界面预览

**概览**：上手流程按状态自动点亮，统计/类别分布/存储路径一屏看完

![概览](docs/screenshots/overview.png)

**在线标注**：左缩略图 + 中 Canvas + 右类别与框列表，快捷键全覆盖

![在线标注](docs/screenshots/annotate.png)

**训练**：参数分「基础 / 优化 / 增强」三段，右侧任务卡带状态色条

![训练](docs/screenshots/train.png)

**指标**：loss 与 mAP/P/R 曲线由 `results.csv` 直接渲染

![指标](docs/screenshots/metrics.png)

**模型推理**：批量跑完直接看带框图、类别分布与逐图明细

![模型推理](docs/screenshots/run.png)

**数据体检**：评分 + 问题清单 + 推荐训练参数，训练前就能发现问题

<table>
<tr>
<td width="50%"><img src="docs/screenshots/health-bad.png" alt="数据体检"><br><sub>问题数据：8 分，2 项严重 + 2 项建议，逐条可跳转</sub></td>
<td width="50%"><img src="docs/screenshots/health-report.png" alt="体检报告"><br><sub>完整报告：推荐参数、尺寸分布、标注质量、类别占比</sub></td>
</tr>
</table>

**数据集管理**：删除前先看影响面并输入名称确认，避免误删

![删除确认](docs/screenshots/delete-dialog.png)

---

更多逐步操作（含快捷键表、报错对照表）见 **[操作手册](docs/USER_MANUAL.md)**。
