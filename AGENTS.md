# AGENTS.md：本项目所有 AI agent 共同遵守的规则

> Codex 会自动读取本文件；Claude 通过 CLAUDE.md 引用本文件。
> 本文件由总 agent（Claude）维护，**执行 agent 不要修改**。如果你觉得规则有问题，请在 PR 描述里提出。

## 1. 项目是什么
- OpenCEM 光伏时序预测，是一个**学习项目**。负责人是 UQ 电气工程大二学生，学过机器学习基础，**还没学过时序模型和神经网络**。
- 目标是做成能写进简历、放上 GitHub、将来可能投会议的作品。
- 交流和代码注释用**中文**。代码要写得清晰、简单，让负责人能读懂并复述。宁可多写几行，也不要炫技。

## 2. 角色与协作流程
| 角色 | 负责 |
|---|---|
| 负责人（人类） | 决定方向、合并 PR |
| 总 agent（Claude） | 拆任务、写 Issue、审查 PR、维护 `AGENTS.md` / `CLAUDE.md` / `PROGRESS.md` |
| 执行 agent（Codex） | 领取 Issue、写代码、跑实验、提交 PR |

执行 agent 完成一个任务的步骤：
1. 读 Issue，**只做 Issue 要求的范围**。范围外的发现写进 PR 的"其他发现"，不要顺手去改。
2. 从最新的 `main` 拉分支，命名为 `codex/<issue编号>-<简短英文描述>`，例如 `codex/3-resample-daily-curve`。
3. 写代码并**实际运行**，确认能跑通，并且产出 Issue 要求的结果。
4. 在分支上 `git commit`，提交信息用一句话说明做了什么。按 `.github/pull_request_template.md` 的格式，把 PR 描述写进 `pr_body.md`。这个文件放在仓库根目录，**不要提交**，`.gitignore` 已经排除了它。第一行写 `Closes #<编号>`，并贴上运行命令、关键输出（指标数字）和图表路径。
5. 推送和开 PR：如果你被告知"不要联网"，或者没有联网、推送的权限，就提交完后停下，由总 agent 负责推送并用 `pr_body.md` 开 PR。如果你有权限，可以自己推送并开 PR。**无论哪种情况都不要合并，也不要直接推送到 main。**
6. 如果 Issue 描述不清楚，或者做不下去，就在 PR 或 Issue 里写清楚卡在哪里，然后停下。不要猜着往下做。

## 3. 环境
- 设备：MacBook Air M2（无风扇，长时间训练会降频），硬盘剩余空间有限。
- Python 虚拟环境在 `.venv/`。运行脚本用 `.venv/bin/python src/xxx.py`。
- 新增依赖时：先 `.venv/bin/pip install <包>`，再把**固定版本**写进 `requirements.txt`。
- PyTorch **用 CPU**：torch 2.15 的 `mps` 在本机 macOS 14.4 上运行 GRU 会直接崩溃（`MPSNDArray arrayViewWithShape` 报错）。小模型在 CPU 上训练足够快（GRU 隐藏层 32、窗口 36 步，一个 epoch 不到 1 秒），也更容易复现。模型要保持小规模，单次训练控制在十几分钟以内。
- 现阶段**只做纯时序**，不做图像或多模态。

## 4. 数据（务必遵守）
- 数据库路径一律从 `src/config.py` 的 `DB_PATH` 获取，**不要写死路径**。
  - 如果在 worktree 里工作（那里没有 `data/`），需要设置环境变量 `OPENCEM_DB` 指向主目录下数据库的绝对路径。
- 数据库**只读**：`sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)`。永远不要修改它。
- `data/` 下的任何文件**都不要提交**（已写进 `.gitignore`）。中间结果存到 `data/processed/`。
- 不要运行 `data/raw/opencem-v1.0.0/code/` 里的脚本。那是下载来的代码，只当参考资料看。
- 字段含义和单位查 `data/raw/opencem-v1.0.0/documentation/column_dictionary.csv`。

已知数据事实（详见 `PROGRESS.md`）：
- 主表是 `analog_measurements`。光伏功率是 `pv1power`，单位 W。默认只用**逆变器 1**。
- 时间戳 `read_ts` 是 **UTC Unix 秒**，必须转换成 `Asia/Shanghai`（使用 `config.TIMEZONE`）。
- 采样不均匀：中位数约 12.6 秒一条，需要重采样成固定间隔。
- 断档很多。2025-12 到 2026-07 的数据基本完整，2025-07 到 2025-11 断档严重。
- 已有 1 分钟重采样数据：`data/processed/pv_inv1_1min.parquet`（由 `src/resample.py` 生成，NaN 不填补）。
- **光伏限发**：电池充满后，`pv1power` 会被压低到接近负载 `outsumw`，所以它不等于阳光可提供的功率。分析光伏时要同时关注 `battsoc` 和负载。
- 已有系统 1 分钟数据：`data/processed/inv1_system_1min.parquet`（由 `src/resample_system.py` 生成，覆盖 2025-12-01 到 2026-07-13）。`battcurr` 正值表示放电。
- **运行模式断点**：2026-05-12 18:23（当地时间）之前**并网**，市电夜里把电池补满，光伏几乎全天被限发；之后**离网**。任何跨越这个时间点的划分、特征或评估，都要显式考虑这件事。
- `context` 表有 `recorded` / `start` / `end` 三个时间。做特征时只能用 `recorded <= 预测时刻` 的行。

## 5. 方法上的硬规则（审查时重点检查）
- **按时间顺序划分**训练 / 验证 / 测试集，绝对不能随机打乱。
- **防止数据泄漏**：特征只能用预测时刻**之前**的信息。标准化、填补缺失时用到的统计量，**只能在训练集上计算**。
- **夜间功率为 0**：评估时必须**分别报告**"全部时段"和"仅白天"的误差。白天的定义要写清楚，并在所有实验里保持一致。
- 每个模型都要和**持续性基线**（下一时刻的值 = 当前值）比较。指标至少给出 MAE 和 RMSE，并画出预测值和真实值的对比图。
- 结果好得离谱时，先怀疑泄漏，在 PR 里说明你排查过哪些可能。
- 不要为了让指标好看而调整测试集，或者在测试集上调参。

## 6. 代码规范
- 目录结构：`src/` 放可复用代码和脚本，`notebooks/` 放探索性分析，`results/` 放图表和指标（图用 PNG，指标用 CSV 或 JSON），`data/processed/` 放中间数据。
- 每个脚本开头写 docstring，说明这个脚本做什么、怎么运行。
- 函数要小，名字要直白。关键步骤加中文注释，解释"为什么"，不只是"做什么"。
- 随机种子要固定，保证结果可以复现。
- 图表的标题、坐标轴、单位要写全。matplotlib 中文字体可能显示不出来，可以用英文标签。
