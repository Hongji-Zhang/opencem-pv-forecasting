# 第二阶段研究方向调研（2026-12-08）

> 目的：根据师兄的建议（"除了提高精度，去解决一些有特色的问题；冷门赛道好出文章；或者预测 + 下游应用"），筛选**在 MacBook Air M2 上能做**、并且**要么有创新、要么有前沿文献支撑**的方向。
> 说明：文献是通过网络检索 + 阅读论文 HTML 得到的，每条都标了阅读程度。"没人做过"只代表"本次检索没找到"，需要师兄把关。

## 0. 一个关键的数据事实（本次顺手统计）

用 `data/processed/inv1_system_1min.parquet` 统计当地时间 8–17 点：

| 运行模式 | 天数 | SOC ≥ 95% 的时间占比 | 限发时平均光伏功率 | 未限发时平均光伏功率 | 平均负载 |
|---|---|---|---|---|---|
| 并网（2026-05-12 前） | 163 | 74% | 269 W | 353 W | 302 W |
| 离网（2026-05-12 后） | 63 | **39%** | **126 W** | **824 W** | 174 W |

离网期白天大约 4 成时间电池是满的，这时光伏只发出约 126 W（≈ 负载），而没限发时平均能发 824 W。
**大量光伏能量被浪费了，而且测到的功率不等于阳光能发的功率。** 这就是我们能写的"特色问题"。

## 1. 按算力筛选

| 方向 | M2 能做吗 | 结论 |
|---|---|---|
| ① 考虑限发的预测 | ✅ LightGBM / 线性模型 / 小网络，几分钟 | **主线** |
| ② 预测 + 离网下游调度 | ✅ 一天 288 步的线性规划很小；可微优化层（cvxpylayers）在 CPU 上也能跑 | **主线（和 ① 合成一篇）** |
| ③ 并网→离网切换（分布漂移） | ✅ 但离网只有约 2 个月，单独成文太薄 | 作为论文里的一节 |
| ④ 用 context 文本（LLM） | ⚠️ 要调 LLM API 或本地大模型，而且 **OpenCEM 原作者团队已经在做**（见 4.4） | 不做主线 |
| （天空图像） | ⚠️ 约 12.3 GB，SKIPP'D 等数据集上已经是红海 | 不做 |

## 2. 方向 ①：考虑限发的预测（censored / curtailment-aware forecasting）

### 2.1 文献脉络（"大文章 → 小文章"）
- **源头：把限发当成"截断（censored）数据"。** 风电领域用得最早：Messner 等（Innsbruck 工作论文 2013 / 2014 年发表）用"逆功率曲线 + censored 回归 / censored 分位数回归"做风电概率预测，发现带截断的简单线性模型不比非线性模型差。[uibk 2013-01](https://www2.uibk.ac.at/downloads/c4041030/wpaper/2013-01.pdf)、[DTU Orbit](https://orbit.dtu.dk/en/publications/probabilistic-wind-power-forecasts-with-an-inverse-power-curve-tr/)（*仅看了检索摘要*）
  - 分支：Croonenbroeck & Dahl，两端截断的风电模型。[PDF](https://www.europa-uni.de/site-wiwi/de/forschung/publikationen-projekte/dp/_dokumente/351_Croonenbroeck_Dahl.pdf)（*仅看了检索摘要*）
  - **最新：** Wang & Wang，"Censored Available-Power Data Bias Dispatch Decisions in Curtailed Wind Farms"（SSRN）。把限发时的 SCADA 记录当成"潜在可发功率"的截断观测，用时空分位数模型重建分布，并指出**不处理截断会让下游调度决策产生偏差**。[SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7025858)（*仅看了检索摘要*）
- **光伏上的做法：先"还原"可发功率，再训练。**
  - [arXiv 1705.04132](https://arxiv.org/pdf/1705.04132)：用光伏物理模型反推辐照度，重建限发时的最大可发功率，再拿去训练预测模型。结论是"只要有限发，重建总是有益的"。（*仅看了检索摘要*）
  - Kohút & Kvasnica，"Power Output Reconstruction of Photovoltaic Curtailment"（IEEE 会议，2023，DOI 10.1109/PC58330.2023.10217449）。（*全文需要登录，未读到*）
  - [arXiv 2508.15508](https://arxiv.org/pdf/2508.15508)：光伏概率预测里用 censored normal（在 0 和上限处有概率质量）。（*仅看了检索摘要*）

### 2.2 空白在哪里
1. 现有工作大多是**电站级、上限固定**（逆变器削峰或调度指令）。离网户用系统的上限是**随时间变化**的：上限 = 负载 + 电池还能吸收的功率，而且我们**知道**什么时候在限发（SOC、负载都测了）。
2. OpenCEM 原作者的两篇论文都**没有处理限发**（见 4.4）。
3. 我们第一阶段已经有一个经验证据：限发时段误差降低约 47%，天气时段只降低约 7%。

### 2.3 我们做什么
- **模型 A（结构化）**：预测 = min(可发功率预测, 可吸收功率预测)。
  - 可发功率：只用**未限发**的样本训练，并结合晴空模型；限发样本作为"真实值 ≥ 观测值"的截断信息（Tobit / censored 损失）。
  - 可吸收功率：用 SOC、负载、充电功率上限估计。
- **对比**：第一阶段的黑盒 LightGBM、持续性 / 智能持续性基线。按"全部 / 白天 / 限发 / 未限发"分别报告，并给出 bootstrap 置信区间（沿用第一阶段的评估框架）。
- **附带产出**：估算离网期**被浪费的光伏能量**（kWh/天）。这个数字本身就是一个有意思的结果，也为方向 ② 提供动机。
- **验证可发功率估计的办法**：在未限发时段人为"假装限发"（用一个虚拟上限截断），看模型能不能把被截掉的部分还原出来。这是有真值的。

## 3. 方向 ②：预测 + 离网下游调度（value-oriented / decision-focused）

### 3.1 文献脉络
- **源头（经典，本次未打开，凭已有知识列出，引用前需核对）：**
  - Donti, Amos, Kolter，"Task-based End-to-end Model Learning in Stochastic Optimization"，NeurIPS 2017。提出按下游任务的损失来训练预测模型。
  - Elmachtoub & Grigas，"Smart 'Predict, then Optimize'"，Management Science 2022（SPO+ 损失）。
  - 综述：JAIR 2024，"Decision-focused learning: Foundations, state of the art, benchmark and future opportunities"（被多篇论文引用，*未打开*）。
- **电力系统分支：** Zhang 等，"Toward Value-oriented Renewable Energy Forecasting: An Iterative Learning Approach"，IEEE Trans. Smart Grid 2024。把预测模型的参数估计写成双层优化，按运行成本训练。[arXiv 2309.00803](https://arxiv.org/abs/2309.00803)（*看了摘要*）
  - 同一组的后续：[推导损失函数 2310.00571](https://arxiv.org/pdf/2310.00571)、[市场协调 2405.09004](https://arxiv.org/pdf/2405.09004)、[综述 2401.03680](https://arxiv.org/pdf/2401.03680)
- **最新、和我们最接近的两篇（已读 HTML 正文前半部分）：**
  - **KU Leuven**，Depoortere, Kazmi, Driesen，"Decision-focused learning for optimal PV-Battery scheduling"，Journal of Energy Storage，[arXiv 2605.28340](https://arxiv.org/html/2605.28340)。
    - 设置：荷兰 20 户并网住宅，电池是仿真的，LSTM 预测光伏，每天做一个线性规划调度。
    - 方法：用 cvxpylayers 对 KKT 条件做隐式求导，按当天的实际电费训练。
    - 结果：电费比"先预测、再优化"降低 3.6%；用 MSE 模型热启动后约降低 8%。但 RMSE 从 8.2% 升到了 19.9%，也就是**精度变差、决策变好**。
    - 算力：一台带 RTX 4070 的台式机，LSTM 训练 23 秒，DFL 约 16–36 倍于此。我们的模型更小，CPU 可以承受。
  - **Politecnico di Milano**，Saleptsis 等，"Decision-Focused Learning for Optimal Battery Scheduling Under Load and Photovoltaic Power Uncertainty in Microgrids"，投稿 SEGAN，[arXiv 2610.14782](https://arxiv.org/abs/2610.14782)。
    - 设置：并网微电网实验平台，两个 GRU 分别预测负载和光伏，两阶段线性规划（日前 + 实时），同样用 cvxpylayers。
    - 结果：正常电网条件下成本降低 3.78%；电网受限时降低 30.6%，切负荷几乎消失。**约束越紧，按决策训练的价值越大。**
- **OpenCEM 原作者团队（同一个数据集）：** Wu 等，"Context-Aware MPC for Microgrid Energy Management via LLMs"（InstructMPC），[arXiv 2512.05876](https://arxiv.org/abs/2512.05876)，已投 IEEE。
  - 做法：LLM 读 context 文本，预测"光伏 − 负载"的净扰动，再交给 MPC；只在线训练一个仿射输出层。
  - **没有**数值预测模型（持续性、ML）作为基线，**没有**预测误差指标，**没有**处理限发，代价结果只展示了单日的例子。

### 3.2 空白在哪里
1. 上面这些论文都是**并网 + 电价**目标。离网系统没有电价，目标是"**少弃光、不断电**"，下游问题的结构不一样。
2. 米兰那篇已经说明"约束越紧，DFL 价值越大"。离网就是最紧的约束（没有电网兜底），这正是一个合理的延伸。
3. 没有工作把"限发结构化预测（方向 ①）"接到离网调度上。

### 3.3 我们做什么（分三层，做到哪层算哪层）
1. **离网仿真器**：用数据拟合一个简单的电池模型（SOC 随 `battcurr` 的变化），白天用一个线性规划安排**可推迟负载**。OpenCEM 的负载是服务器，context 里本来就有"24 小时 CPU 密集测试"这类可推迟任务。目标是最小化"弃光 + 缺电"。
2. **比较不同预测的下游价值**：持续性、LightGBM、方向 ① 的结构化模型、完美预测（上界）。看 MAE 的排序和"少浪费多少 kWh"的排序是否一致。**如果不一致，这本身就是一个发现。**
3. **（可选）DFL 微调**：照 KU Leuven 的做法，先用 MSE 训练好，再用 cvxpylayers 按下游代价微调，在 CPU 上做。

## 4. 其他方向的简要结论

### 4.1 方向 ③ 并网→离网切换
同一站点、同一套设备，运行模式变了，相当于一个"自然实验"。我们已经知道两种模式下限发比例差别很大（74% vs 39%）。建议作为论文里的一节："在并网期训练的模型，迁移到离网后掉了多少精度，用少量离网数据微调能恢复多少"。

### 4.2 方向 ④ context 文本
- [arXiv 2604.05429](https://arxiv.org/html/2604.05429v2)（OpenCEM Simulator & Dataset，CUHK-深圳，2026-04）：数据是 2025-07 到 2026-01、并网、约 2 分钟采样；用 GPT 把 context 转成负载强度特征做负载预测，再加上 MPC 控制。文中**没有离网、没有限发分析**。
- [arXiv 2512.05876](https://arxiv.org/abs/2512.05876)：见 3.1。
- 结论：这个方向的原作者团队有先发优势，而且需要 LLM，我们不作为主线。**反过来，这也说明我们的差异化正好在"离网 + 限发"上**：他们论文用的数据截止到 2026-01，那时还是并网；我们手里有 2026-05 之后的离网数据。

## 5. 推荐方案：一篇论文

**暂定题目**：*Curtailment-Aware PV Forecasting for Off-Grid Microgrids: From Censored Observations to Operational Value*

**三个贡献：**
1. 指出离网系统里"测量功率 ≠ 可发功率"，量化限发比例和浪费的能量（39% 的白天时间、每天 X kWh）。
2. 提出结构化的考虑限发的预测（可发 × 可吸收 + censored 训练），和黑盒模型、物理基线做对比，并给出置信区间。
3. 在离网调度仿真里评估不同预测的下游价值（少弃光、少缺电），说明"更准 ≠ 更有用"。

**可以投的会议：**
- AUPEC 2027：5 页，IEEE Xplore。2026 届 10 月截稿、11 月开会，2027 届的日期需要到时候查 [AUPEC 官网](https://attend.ieee.org/aupec-2026/)。
- IEEE PES ISGT Asia / ISGT Europe。
- 再往上：ACM e-Energy（OpenCEM 平台论文就发在 e-Energy '25）。

**拆成小任务（每个一个 Issue）：**
1. 限发统计和浪费能量估计（含"假装限发"的验证方法设计）。
2. 可发功率模型：只用未限发数据 vs 加 censored 损失。
3. 结构化预测 min(可发, 可吸收) vs LightGBM，沿用第一阶段的评估和 bootstrap。
4. 离网电池模型拟合 + 线性规划调度仿真。
5. 不同预测的下游价值对比。
6. （可选）DFL 微调。
7. 写论文。

## 6. 风险

- 离网数据只有约 63 天，测试集更短。审稿人一定会问，只能用置信区间老实报告，并说明是单站点的案例研究。
- "可发功率"在限发时没有真值，只能用"假装限发"的办法间接验证。
- 可推迟负载是假设的场景，要在论文里说清楚。
- 本文档里标注"仅看了检索摘要""未打开"的文献，引用前必须读原文核对。
