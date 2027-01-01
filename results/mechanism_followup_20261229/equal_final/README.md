# Part J 等位移训练 — 最终报告（含扩展块）

冻结提交：`3265611`（`experiment/mechanism-followup-20261229`）。
根目录：`/gemini/user/private/RebindEval-equal/runs/equal_20261231`。

本目录是补跑完缺失任务后重新生成的最终报告，目录为 `equal_final/`，**不覆盖**
先前的 `equal/`（默认块报告）。

## 与 equal/ 的区别

`equal/` 是只覆盖默认块的早期报告；`equal_final/` 在所有扩展块也完成后生成：

- 300m：`ladder`（`adamw_lr2e-4` / `adamw_lr3e-4`）8/8 完成。
- 130m：`extra`（顺序 2026122803/2026122804）20/20 完成。
- 520m：`extra` 20/20 完成。
- 1.2b：`extra` 20/20 完成（此前缺失的 `k2-s2026122804-m1-muon_at_adamw` 已补跑，
  第 4 次运行命中，位移比 0.9948）。

## 完成状态（readout.json）

| 宽度 | complete | pending | pending_in_other_blocks |
|---|---|---|---|
| 130m | True | [] | [] |
| 1.2b | True | [] | [] |
| 300m | False | [] | []（1 个未匹配搜索：`k0-s2026122801-m0-adamw_at_muon`） |
| 520m | False | [] | []（1 个未匹配搜索：`k2-s2026122804-m0-p1_at_adamw`） |

300m 与 520m 的 `complete=False` 只来自各 1 个“规则给出已跑过的学习率”的未匹配搜索
（设计内终态，不重跑），不是仍有待跑任务。

## 文件

- `readout.json`：判词、预测和每宽度完成情况。
- `<宽度>/cells.csv`、`contrasts.csv`、`matching.csv`、`runs.csv`、`plan.json`。
- `new_widths/contrasts.csv`：130M/520M/1.2B 合并对比。
- `stdout.txt`：报告打印摘要；合并判词为 `replicated`。

本目录不含权重和逐题原始输出。
