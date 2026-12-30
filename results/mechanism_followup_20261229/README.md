# Mechanism follow-up 2026-12-29 — 集群进度回传（仅进度，尚无结果）

检查时间：2026-12-29T18:30:21Z（UTC）；启动时间：2026-12-29T18:43:28Z（UTC）
节点：11ca62f0bf75b0ef75807b5910c69b75-taskrole1-0（8 × NVIDIA H100 80GB）
冻结提交：`b7a6148425147e9540bccd693ee9e31c157cc040`
实验设计：`tools/order_followup/FOLLOWUP_20261229.md`
计划文件：`tools/order_followup/registered_20261229/`

## 结论

本集群负责的 B（第二半程数据切换）与 C（谱指数 × 学习率）已于 2026-12-29T18:43Z 在
8 × H100 上启动。输入重建（ch_bootstrap）、B/C 的 `prepare` 与 `smoke` 均已通过校验。
A（跨规模）由 OSU 负责，本集群不处理。

## 完成数量

| 实验 | 完成 | 应完成 | 评测完成 | 应完成 |
|---|---:|---:|---:|---:|
| B 数据切换（dataswitch） | 0 个前段 | 16 | 0 次 | 144 |
| C 谱指数×学习率（核心 core） | 0 个训练 | 40 | 0 次 | 280 |
| C 谱指数×学习率（扩展 extra） | 0 个训练 | 16 | 0 次 | 112 |

（上表为启动时的快照；实时进度见各子目录 STATUS 与服务器上的 `run_all.status`。）

## 检查证据

- 启动前共享盘与本地均未找到 B/C 的运行根目录，GPU 全空闲；启动后 8 卡利用率约
  94–100%，B 阶段 16 个前段由 8 个 worker（每卡一个，`CUDA_VISIBLE_DEVICES`）按文件锁领取。
- `ch_bootstrap` 输出 `BOOTSTRAP VERIFIED`；B `prepare` 输出 16 前段/64 后段/144 评测
  的校验通过；C `prepare` 输出 core 40 + extra 16 共 56 个训练、每训练 7 个 readout 校验通过。
- B/C 的 `smoke` 均 `SMOKE PASSED`。

## 预计算力（设计值）

- B：约 30 GPU-hours（16 前段，每段约 1.8 GPU-hours），8 卡约 4 小时。
- C 核心：约 60 GPU-hours，8 卡约 7–8 小时；C 扩展：约 50 GPU-hours，8 卡约 6 小时。
- 顺序执行（B → C core → C extra），从启动算起预计共 17–19 小时。

## 目录

- `dataswitch/STATUS.md`：B 的当前进度与剩余任务。
- `spectral/STATUS.md`：C 的当前进度与剩余任务。
- `scales/`：A（跨规模切换）的注册读法输出，训练不在本集群，见 [scales/README.md](scales/README.md)。
- `forms/scales/`：E 部分在 A 的运行上的读法。

## Part A、F、G

Part A（跨规模）不在本集群运行。它的训练已在另一台机器上完成，注册读法的输出在 `scales/`
和 `forms/scales/`，此前的阻断说明已删除。本集群当时缺的 `anchor_300m.json` 现在在代码分支的
`tools/order_followup/registered_20261229/`。Part F（`ch_rates`）与 Part G（`ch_edit`）
已在本集群启动，完成后会追加到本分支。

本提交不包含权重、逐题原始输出、凭据或服务器隐私信息。
