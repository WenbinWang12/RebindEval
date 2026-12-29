# B — 第二半程数据切换（ch_dataswitch）进度

检查时间：2026-12-29T18:30:21Z（UTC）

状态：**运行中**（2026-12-29T18:43Z 启动，8 卡）。

## 目标

- 16 个完整前段（prefix）。
- 64 个后段（16 前段 × 4 后缀：adamw_orig / adamw_div / muon_orig / muon_div）。
- 144 次评测（fork + 每个后缀在 step 405 与 682）。

## 当前

- 完成前段：0 / 16（8 个 worker 正在训练首批前段）
- 完成后段：0 / 64
- 完成评测：0 / 144

## 说明

`prepare`、`smoke` 已通过。`B` 根目录
`/gemini/user/private/RebindEval-followup/runs/dataswitch_20261229`，`plan.json` 与
`audit.json` 已生成。完成后由 supervisor 执行
`ch_dataswitch_report` 并将报告写入本目录。
