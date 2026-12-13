"""
FastAPI 应用入口。

挂载关系：
    /               → 前端单页（web/index.html）
    /static/*       → 前端 JS/CSS
    /media/*        → data/ 下的图片与预测预览图（静态直出，浏览器可缓存）
    /api/*          → REST 接口（见 README 接口约定）
    /docs           → 自动生成的 OpenAPI 文档
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import db
from app.routers import annotations, datasets, jobs, run, system
from app.services import train_service
from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    train_service.start_monitor()   # 训练任务监控线程
    print(f"[platform] 数据目录: {settings.DATA_DIR}", flush=True)
    print(f"[platform] 服务地址: http://{settings.HOST}:{settings.PORT}", flush=True)
    yield


app = FastAPI(
    title="YOLO 数据集与训练平台",
    description="数据导入 → 校验 → 标注 → 划分 → 训练 → 评估 → 导出 的一体化工作台",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ 异常 → 统一 JSON
@app.exception_handler(KeyError)
async def key_error_handler(request: Request, exc: KeyError):
    msg = exc.args[0] if exc.args else "资源不存在"
    return JSONResponse({"detail": str(msg)}, status_code=404)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


# ------------------------------------------------------------------ 路由
app.include_router(system.router)
app.include_router(datasets.router)
app.include_router(annotations.router)
app.include_router(jobs.router)
app.include_router(run.router)

# ------------------------------------------------------------------ 静态资源
settings.WEB_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(settings.WEB_DIR / "static")), name="static")
# 只暴露数据集与任务目录，避免 data/app.db 等内部文件被直接下载
app.mount(
    "/media/datasets", StaticFiles(directory=str(settings.DATASETS_DIR)), name="media-datasets"
)
app.mount("/media/jobs", StaticFiles(directory=str(settings.JOBS_DIR)), name="media-jobs")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(settings.WEB_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    ico = settings.WEB_DIR / "favicon.ico"
    if ico.exists():
        return FileResponse(ico)
    return JSONResponse({"detail": "no favicon"}, status_code=404)
