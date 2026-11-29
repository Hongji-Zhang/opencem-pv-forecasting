# 项目进度

## 当前阶段：第 1 步 数据探索（进行中）

### 已完成
- [2026-11-29] 从 Zenodo（DOI 10.5281/zenodo.21436223，v1.0.0）下载：
  - `opencem-v1.0.0.sqlite.zst`（302 MB）→ 解压后 `data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite`（**4.4 GB**）
  - `opencem-v1.0.0-support.zip`（10 MB）→ 文档在 `data/raw/opencem-v1.0.0/documentation/`
  - 全部通过 SHA-256 校验。天空图像（约 12.3 GB）**未下载**。
- 创建了项目目录结构和 `.gitignore`（排除 `data/`、`.venv/`）。

### 数据库初步概览
| 表 | 行数 | 列数 | 推测用途 |
|---|---|---|---|
| analog_measurements | 2,989,759 | 44 | **核心**：光伏/电池/负载/电网的实时电气量 |
| statistics | 2,285,904 | 31 | 统计量（待查） |
| settings | 2,284,775 | 176 | 逆变器设置 |
| totals | 2,279,918 | 21 | 累计电量 |
| status | 2,240,052 | 20 | 运行状态 |
| fault_history | 2,129,517 | 66 | 故障记录 |
| specs | 1,333,174 | 16 | 设备参数 |
| context | 25,178 | 5 | 上下文事件（节假日、考试周、天气/新闻等），JSON |

- 两台逆变器：
  - 1 号：2025-07-12 → 2026-07-13（当地时间），约 161 万行
  - 2 号：2025-07-14 → 2026-06-22，约 138 万行
- 粗算采样间隔约 20 秒（待精确统计）。
- 光伏相关列：`pv1volt`、`pv1curr`、`pv1power`；电池：`battvolt`、`battcurr`、`battsoc`；负载：`outsumw`、`loadpercenta` 等。

### 采样间隔与断档（1 号逆变器，`src/explore_sampling.py`）
- 环境：`.venv`（Python 3.13），pandas 3.1.1 / numpy 2.5.5 / matplotlib 3.11.2，已写入 `requirements.txt`。
- `pv1power` 单位是 W（来自 `column_dictionary.csv`），最大 3902 W；NULL 只有 1,233 行。
- **采样不均匀**：中位数间隔 12.6 秒，平均 19.6 秒，5% 的间隔超过 60 秒。→ 建模前要**重采样到固定间隔**（比如 1 分钟或 5 分钟取平均）。
- **断档**：间隔超过 5 分钟的有 4,527 次，合计 58 天（占总时长 16%）。最长的一次是 2025-08-03 到 08-29，共 26 天。
- **每月覆盖率**：2025 年 7–11 月只有 8%–79%；**2025-12 到 2026-07 基本 93%–100%**，大约 7.5 个月的完整数据。
- 约 60% 的记录功率为 0（夜间）。

### 踩过的坑 / 注意点
- 数据库解压后有 4.4 GB，比预期大很多（压缩比约 15 倍）。`.zst` 压缩包可保留作备份，也可删掉省空间。
- 时间戳是 **UTC Unix 秒**，当地时间要 +8 小时（Asia/Shanghai）。
- context 表有 `recorded` / `start` / `end` 三个时间：做特征时必须用 `recorded <= 预测时刻`，防止泄漏。
- 不要运行解压出来的 `code/` 里的脚本（来自下载，先当数据看待）。

### 协作方式（2026-11-30 起）
- Claude 担任总 agent，负责派任务和审查；Codex（ChatGPT 应用的本地模式）负责执行；负责人传话并合并 PR（第 1 档）。
- 共享规则写在 `AGENTS.md`；任务用 GitHub Issue，模板是 `.github/ISSUE_TEMPLATE/task.md`；交付用 PR，模板是 `.github/pull_request_template.md`。
- 路径统一从 `src/config.py` 读取，可以用环境变量 `OPENCEM_DB` 覆盖。

### 下一步
1. ~~建 `.venv`~~、~~统计采样频率和断档~~（已完成）
2. 定重采样粒度（1 分钟 / 5 分钟）和处理断档的规则。
3. 画 `pv1power` 的日曲线和季节曲线。
4. 确定预测任务（候选：提前 15 分钟预测 1 号逆变器光伏功率）。
