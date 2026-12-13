"""
权重获取服务。

背景：ultralytics 在 `YOLO("yolo11n.pt")` 时会去 GitHub Releases 下载权重。
受限网络（证书拦截 / 无外网 / 内网隔离）下这一步会失败，而且**发生在训练子进程里**，
用户看到的是"训练跑起来了又失败"，排查成本高。

本模块解决三件事：
  1. `ensure()`：提交训练前就把权重准备好（本地 → 官方源 → 镜像），失败则立刻抛出可操作的错误；
  2. `download()`：支持镜像回退，可被 CLI（fetch_weights.py）单独调用；
  3. 下载后做基本校验（体积 + zip 头），避免半截文件被当成有效权重。
"""
from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

from config import settings

# ultralytics 的权重发布地址；tag 随版本变化，按新→旧依次尝试
RELEASE_TAGS = ("v8.4.0", "v8.3.0", "v8.2.0", "v8.1.0", "v8.0.0")
OFFICIAL = "https://github.com/ultralytics/assets/releases/download/{tag}/{name}"
# 镜像：域名可用时优先（国内网络常被墙，镜像反而更快）
MIRRORS = (
    "https://gh-proxy.com/https://github.com/ultralytics/assets/releases/download/{tag}/{name}",
    "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/{tag}/{name}",
    "https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/{tag}/{name}",
)
MIN_BYTES = 1_000_000          # 最小的合法 .pt 也在数 MB 级


def local_path(name: str) -> Path:
    return settings.WEIGHTS_DIR / Path(name).name


def find_local(name: str) -> Path | None:
    """weights/ 下同名文件即视为可用（也支持直接传绝对路径）。"""
    p = Path(name)
    if p.is_file():
        return p
    cand = local_path(name)
    return cand if cand.is_file() else None


def _valid(path: Path) -> bool:
    try:
        if path.stat().st_size < MIN_BYTES:
            return False
        with open(path, "rb") as fh:
            head = fh.read(4)
        return head[:2] == b"PK"      # torch.save 产物是 zip 容器
    except OSError:
        return False


def _try_url(url: str, dest: Path, timeout: float) -> Path:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "yolo-platform/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    if not _valid(tmp):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"下载内容非法（体积过小或非 zip）：{url}")
    tmp.replace(dest)
    return dest


def download(name: str, timeout: float = 20.0, mirrors_first: bool = False) -> Path:
    """下载权重到 weights/。依次尝试 镜像 / 官方源 × 各 tag。失败抛 RuntimeError。"""
    name = Path(name).name
    dest = local_path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)

    sources = []
    for tag in RELEASE_TAGS:
        for tpl in (MIRRORS if mirrors_first else ()) + (OFFICIAL,):
            sources.append((tpl, tag))
        for tpl in (() if mirrors_first else MIRRORS):
            sources.append((tpl, tag))

    errors: list[str] = []
    # 最多尝试 4 个组合：网络/证书错误时避免提交请求被拖到几分钟
    for tpl, tag in sources[:4]:
        url = tpl.format(tag=tag, name=name)
        try:
            return _try_url(url, dest, timeout)
        except urllib.error.HTTPError as exc:
            # 404 说明该资源确实不存在，换镜像也一样，立即失败
            errors.append(f"HTTPError: HTTP {exc.code}")
            if exc.code == 404:
                break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}")
    raise RuntimeError(
        f"无法下载权重 {name}。已尝试 {min(len(sources), 4)} 个地址，错误示例：{errors[0] if errors else '未知'}"
    )


def ensure(model: str, auto_download: bool = True, timeout: float = 20.0) -> str:
    """
    确保模型可用，返回可直接交给 YOLO() 的字符串：
      * 本地已有（绝对路径 / weights/ 同名）→ 直接返回本地路径；
      * 结构文件 .yaml → 原样返回（无需权重）；
      * 官方 .pt 名称 → 尝试下载并返回 weights/ 下的路径；
      * 其它（自定义路径但不存在）→ 报错。
    """
    name = (model or "").strip()
    if not name:
        raise ValueError("未指定模型")

    local = find_local(name)
    if local:
        return str(local)

    suffix = Path(name).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return name

    if suffix != ".pt":
        raise ValueError(f"不支持的模型文件：{name}")

    if not auto_download:
        raise ValueError(
            f"本地没有权重 {name}。请放到 {settings.WEIGHTS_DIR} 下，"
            f"或运行 python fetch_weights.py {name}"
        )

    try:
        path = download(Path(name).name, timeout=timeout)
    except RuntimeError as exc:
        raise ValueError(
            f"{exc}\n"
            f"可选方案：① 手动下载 {Path(name).name} 放进 {settings.WEIGHTS_DIR}（有网机器下好再拷过来即可）；"
            f"② 在本机运行 python fetch_weights.py {Path(name).name}；"
            f"③ 改用结构文件从零训练（如 yolo11n.yaml），完全离线。"
        ) from exc
    return str(path)
