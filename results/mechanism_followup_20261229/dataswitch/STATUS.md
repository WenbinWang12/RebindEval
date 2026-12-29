# B — 第二半程数据切换（ch_dataswitch）进度

检查时间：2026-12-29T18:30:21Z（UTC）

状态：**未启动**。

## 目标

- 16 个完整前段（prefix）。
- 64 个后段（16 前段 × 4 后缀：adamw_orig / adamw_div / muon_orig / muon_div）。
- 144 次评测（fork + 每个后缀在 step 405 与 682）。

## 当前

- 完成前段：0 / 16
- 完成后段：0 / 64
- 完成评测：0 / 144

## 说明

`B` 根目录（默认 `runs/dataswitch_20261229`）不存在，`prepare` 未执行，因此没有
`plan.json`、`runs/` 或任何报告。待输入根（Q/T/S）就绪后按
`tools/order_followup/FOLLOWUP_20261229.md` 的 B 部分执行 prepare → smoke → worker。
