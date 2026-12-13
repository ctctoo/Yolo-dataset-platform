"""
启动脚本：python run.py
可选环境变量：
    YOLO_PLATFORM_HOST=0.0.0.0     允许局域网访问
    YOLO_PLATFORM_PORT=8000
    YOLO_PLATFORM_DATA_DIR=D:/data  自定义数据目录（大容量磁盘）
"""
from __future__ import annotations

import sys

import uvicorn

from config import settings


def main() -> None:
    print("=" * 62)
    print(" YOLO 数据集与训练平台")
    print(f"   Python : {sys.version.split()[0]}")
    print(f"   数据目录: {settings.DATA_DIR}")
    print(f"   访问地址: http://{settings.HOST}:{settings.PORT}")
    print("=" * 62)
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
