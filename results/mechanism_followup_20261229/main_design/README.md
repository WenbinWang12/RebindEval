# K 主设计等位移 — 第一次回传（部分完成）

冻结提交：`731af9b`（`experiment/mechanism-followup-20261229`）。
回传时间：2027-01-01（UTC）。这是进度回传，**不是最终报告**。

## 完成情况

| 基座 | 状态 |
|---|---|
| 300m-adamw | 20/20 完成，已读 |
| 300m-muon | 20/20 完成，已读 |
| 1.2b-adamw | 18/20，缺 `k2-o22-adamw_at_muon`、`k2-o22-p1_at_adamw`，未读 |
| 1.2b-muon | 17/20，缺 `k2-o22-adamw_at_muon`、`k2-o22-muon_at_adamw`、`k2-o22-p1_at_adamw`，未读 |

发散的运行：0。没有匹配上的搜索：0。四个基座全部完成后会重新生成最终报告并回传。

## 300m-adamw 读数

判词：**flattening**。

- K1（near: muon* − adamw）：supported；step 682 Rebind −11.88 [−19.11, −5.40]，等拟合处 hold。
- K2（distance: adamw* − adamw）：方向相同但区间含零；step 682 −5.18 [−10.25, +0.29]。
- K3（flattening: muon* − p1*）：supported；step 682 −6.93 [−13.05, −0.68]，等拟合处 hold。
- native: muon − adamw：Rebind −9.86 [−16.18, −4.56]。主表差距 −8.7。
- 位移：adamw_ref 24.70，muon_ref 51.18（比约 2.07）。

## 300m-muon 读数

判词：**distance and flattening**。

- K1：supported；−22.43 [−30.44, −15.10]。
- K2：supported；−21.32 [−29.98, −11.88]。
- K3：supported；−19.76 [−26.95, −13.15]。
- native: muon − adamw：Rebind −19.08 [−28.19, −9.90]。主表差距 −14.1。
- 位移：adamw_ref 2.85，muon_ref 14.57（比约 5.11）。
- `fit_differs`（Seen 差 >5 点）：`near: muon* − adamw`（Seen −11.13）。

## 文件

- `readout.json`：判词与各对比数值。
- `stdout.txt`：报告打印的完整摘要。
- `300m-adamw/`、`300m-muon/`：`curves.csv`、`families.csv`、`matching.csv`、`runs.csv`。
- `plan.json`：注册计划。

本目录不含权重、逐题原始输出、节点名和运行根绝对路径。
