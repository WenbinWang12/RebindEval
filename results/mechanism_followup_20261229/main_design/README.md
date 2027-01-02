# K 主设计等位移 — 最终报告

冻结提交：`731af9b`（`experiment/mechanism-followup-20261229`）。
四个基座全部完成，80/80 任务结束，0 发散、0 未匹配搜索。

## 四个基座的判词与原生差距

| 基座 | 判词 | native: muon − adamw（Rebind，step 682） | 主表差距 |
|---|---|---:|---:|
| 300m-adamw | flattening | −9.86 [−16.18, −4.56] | −8.7 |
| 300m-muon | distance and flattening | −19.08 [−28.19, −9.90] | −14.1 |
| 1.2b-adamw | not separated | −10.09 [−18.52, −1.92] | −12.9 |
| 1.2b-muon | distance and flattening | −23.67 [−29.82, −17.32] | −32.6 |

## 四基座合并（登记读数）

判词：**distance and flattening**。

- K1（near: muon\* − adamw）：supported；−21.64 [−27.16, −16.82]。
- K2（distance: adamw\* − adamw）：supported；−9.59 [−13.24, −6.05]。
- K3（flattening: muon\* − p1\*）：supported；−16.63 [−21.31, −12.70]。
- native: muon − adamw：Rebind −15.67 [−19.33, −11.94]。
- 经 Muon 拆分：distance: muon − muon\* +5.97（−38%）；flattening −16.63（106%）；rest −5.01（32%）。
- 经 AdamW 拆分：distance: adamw\* − adamw −9.59（61%）；far: muon − adamw\* −6.09（39%）。
- 等拟合处三个预测均 hold。

## 文件

- `readout.json`：判词与各对比数值。
- `stdout.txt`：报告打印的完整摘要。
- `contrasts.csv`：四基座合并对比。
- `<基座>/`：`curves.csv`、`families.csv`、`matching.csv`、`runs.csv`。
- `plan.json`：注册计划。

本目录不含权重、逐题原始输出、节点名和运行根绝对路径。
