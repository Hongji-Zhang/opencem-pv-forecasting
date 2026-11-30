"""项目路径配置：所有代码都从这里取路径，不要在别处写死。

数据库默认在 <项目根>/data/raw/...。
如果在 git worktree 或别的目录里运行（那里没有 data/），
设置环境变量 OPENCEM_DB 指向数据库的绝对路径即可，例如：
    export OPENCEM_DB=<主项目目录>/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = Path(
    os.environ.get(
        "OPENCEM_DB",
        ROOT / "data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite",
    )
)
PROCESSED_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"

TIMEZONE = "Asia/Shanghai"  # 数据库时间戳是 UTC，画图/特征一律转成当地时间

# 站点位置（来自发布包 code/context/generate_solar_calendar_context.py），用于计算太阳高度角
SITE_LATITUDE = 22.693001
SITE_LONGITUDE = 114.211386

# 运行模式断点：此刻（当地时间）之前并网，之后离网。见 PROGRESS.md「限发量化」
GRID_OFF_TIME = "2026-05-12 18:23:26"
