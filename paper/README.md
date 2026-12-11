# 论文初稿

- `main.tex`：IEEE 会议格式，5 页（含参考文献）。编译命令：`cd paper && tectonic main.tex`，生成 `main.pdf`。
- `refs.bib`：14 篇参考文献。
- `make_figures.py`：从 `results/` 和 1 分钟数据生成 4 张图，不重新训练任何模型。运行：`.venv/bin/python paper/make_figures.py`。
- `figures/`：图（PDF）。

## 数字出处
论文中的每个数字都可以在下列文件中找到：

| 论文位置 | 数字 | 来源文件 |
|---|---|---|
| 摘要、第 III 节 | 限发占比 36.9% / 71.3%，平均功率 122 / 153 / 626 W，a = 2.98，浪费 4.10 kWh/天（43.5%），上界 7.86 kWh/天（60.1%） | `results/offgrid_curtailment/summary.json` |
| 第 III 节 | 假装限发验证：−85% / −52% / −15%，日均绝对误差 1.6 kWh，20 天，11:18 | `results/offgrid_curtailment/fake_curtailment_eval.csv`、`summary.json` |
| 表 I、第 V-A 节 | 持续性、LightGBM、GRU 的 MAE 和技能分数及 CI；限发 47.0%、不限发 6.9% | `results/bootstrap/skill_ci.csv`、`key_claims.csv` |
| 表 I、第 V-B 节 | 结构化模型的 MAE、与 LightGBM 的差值及 CI；AUC、Brier；v1 +11.5 W；δ = −54 W | `results/curtailment_aware/metrics.csv`、`ci.csv`、`classifier.csv`、`success_criteria.json`、`selection.csv` |
| 第 V-B 节 | 测试期偏移 −29 W | 总 agent 在 PR #27 审查中计算（按月统计"光伏 − 负载"的中位数） |
| 第 V-A 节、图 2 | 2 号子系统：限发占比 29% / 77% / 14%，技能分数 7.1%、22.9%、−0.3%、27% | `results/inverter2/` |
| 第 V-C 节、图 3 | 截断输入 MAE：637 / 532 / 478 / 328 W；中位数 329 / 1056 / 430 / 420 W | `results/curtailment_aware/censored_input_eval.csv`、`results/surplus_scheduling/available_power_check.csv` |
| 第 V-D 节、图 4 | 调度：4.46 / 3.54 / 2.39 / 2.27 kWh/天，电池 1.20 / 0.15，差值 −0.12（−0.55 到 0.36），敏感性分析 | `results/surplus_scheduling/summary.csv`、`ci.csv` |

## 投稿前还需要负责人决定或核对的事
1. **署名和单位**：现在只写了负责人一个人。导师和师兄是否署名、顺序怎么排，需要和导师组商量。
2. **投哪个会**：AUPEC 2027（5 页上限，当前正好 5 页）或 ISGT Asia。确定后换成对应的模板，并核对页数。
3. **AI 使用声明**：致谢里已经写了一句。要按会议的具体要求和组里的习惯修改。
4. **参考文献核对**：
   - [1] Messner 等 2014：卷、期、页码来自总 agent 的记忆，出版社网页无法打开，**需要核对**。
   - [7] Bartels 等：作者列表只写了第一作者加 "et al."，需要补全。
   - [5] Depoortere 等：期刊信息来自 arXiv 页面，需要确认是否已正式发表。
   - 其余文献是经典文献，或者已经读过 arXiv 页面。
5. **需要承认的局限**（论文中已写明）：
   - 单个站点、离网期 63 天、只有夏季；
   - 浪费能量是回顾性估计，不是实测；
   - 调度没有模拟电池状态的反馈；
   - S1 的 v2、S2 的第 2 和第 3 轮是看过测试集结果之后才做的改动，属于探索性结果。
6. **请师兄通读一遍**，重点看摘要和第 V 节的论证是否站得住。
