# Mechanism follow-up 2026-12-29 — 集群进度回传（仅进度，尚无结果）

检查时间：2026-12-29T18:30:21Z（UTC）
节点：11ca62f0bf75b0ef75807b5910c69b75-taskrole1-0（8 × NVIDIA H100 80GB）
冻结提交：`b7a6148425147e9540bccd693ee9e31c157cc040`
实验设计：`tools/order_followup/FOLLOWUP_20261229.md`
计划文件：`tools/order_followup/registered_20261229/`

## 结论

本集群负责的 B（第二半程数据切换）与 C（谱指数 × 学习率）**尚未启动，没有运行产出**。
A（跨规模）由 OSU 负责，本集群不处理。

## 完成数量

| 实验 | 完成 | 应完成 | 评测完成 | 应完成 |
|---|---:|---:|---:|---:|
| B 数据切换（dataswitch） | 0 个前段 | 16 | 0 次 | 144 |
| C 谱指数×学习率（核心 core） | 0 个训练 | 40 | 0 次 | 280 |
| C 谱指数×学习率（扩展 extra） | 0 个训练 | 16 | 0 次 | 112 |

## 检查证据

- 共享盘与本地均未找到 `runs/dataswitch_20261229`、`runs/spectral_grid_20261229`、
  `runs/followup_inputs_20261229` 运行根目录。
- `nvidia-smi` 8 张卡全部空闲，无计算进程。
- 无 tmux/screen、无 Slurm 队列、无 RebindEval 相关训练进程。
- `python -m tools.order_followup.ch_dataswitch status` 与
  `python -m tools.order_followup.ch_spectral status` 均因 `plan.json` 缺失而退出
  （`FileNotFoundError`），与“尚未 prepare/尚未运行”一致。

## 预计算力（设计值）

- B：约 30 GPU-hours（16 前段，每段约 1.8 GPU-hours）。
- C 核心：约 60 GPU-hours；C 扩展：约 50 GPU-hours。

## 目录

- `dataswitch/STATUS.md`：B 的当前进度与剩余任务。
- `spectral/STATUS.md`：C 的当前进度与剩余任务。
- `scales/`：A 的结果目录，由 OSU 负责，本集群不创建、不覆盖。

本提交不包含权重、逐题原始输出、凭据或服务器隐私信息。
