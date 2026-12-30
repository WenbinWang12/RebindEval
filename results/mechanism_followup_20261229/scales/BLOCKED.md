# Part A（跨规模）在本集群被阻断：需要 OSU 的 anchor_300m.json

更新时间：2026-12-30（UTC）
节点：11ca62f0bf75b0ef75807b5910c69b75-taskrole1-0（8 × H100）
冻结提交：`e0b2fae818622082e12a7ea7aba1b81549bf8e87`

## 状态

Part A（`ch_scales`：130M / 520M / 1.2B AdamW 预训练基座的 switch 复现）**未启动**。
本集群的输入、基座和环境均已就绪，但缺少一个 OSU 侧冻结的输入文件，`ch_scales.prepare`
在摘要校验处硬失败，因此无法继续。

## 缺失内容

1. **`anchor_300m.json`**，必须放在 Part A 的根目录 `X` 下，其摘要必须等于：
   `3e9c05c5c8049b771c4cdfda590a9cb8be848ca347c7836d1f9a000d3f210de0`
2. 如果本集群还要执行 `ch_scales_report --scale 300m="$S"`，还需要 300M switch 的
   完整 `S` 根目录（含其 `runs/`），因为当前重建的 `S` 只有 `input_plan.json`、
   `grid.json.gz` 和 `panels/`，没有 300M switch 的运行结果。

## 本集群已经完成的准备

- `X` 根目录已建，`input_plan.json`、`grid.json.gz`、`panels/` 已从冻结 `S` 就位。
- 130M / 300M / 520M / 1.2B 的 AdamW 基座已全部本地化并通过逐文件 SHA-256 校验
  （1.2B 基座通过 `ROLE_BASE_ROOT` 指向本地 `hf-models/adamw_1.2b_4`）。
- `sym.prepare`（300M switch 计划）已通过：当前代码 + 冻结数据生成的 plan 摘要为
  `142e2f345fb9b6ab548eb3b9f6121ee3a77b6a8018f60017cfdd1c6ac87563e2`。
- 这些准备没有修改任何冻结文件或计划。

## 阻断原因

`ch_scales.prepare` 要求：

```text
D(anchor_300m.json) == 3e9c05c5…
且 D({**当前 template, "code": anchor["code"]}) == 3e9c05c5…
```

`anchor_300m.json` 是原 300M switch 运行时注册的冻结计划，其中 `code` 哈希来自原
switch 代码版本；该值不在本机、也不在当前 GitHub 仓库中。已穷举仓库内 547 个 tracked
文件以及 `tools/order_followup`、`tools/e4f_code/vartrace`、`tools/role_followup`
的常见单文件/模块组合，均无法复现 `3e9c05c5…`。

按“不伪造校验、不修改冻结文件”的规则，本集群不会自行构造该 anchor。

## 请求

请从 OSU 提供 `anchor_300m.json`（并视需要提供 300M switch 的 `S` 根目录），放到
Part A 的 `X` 根下。拿到后本集群即可直接运行：

```bash
python -m tools.order_followup.ch_scales prepare
python -u -m tools.order_followup.ch_scales worker   # 每卡一个进程
python -m tools.order_followup.ch_scales_report --scale 130m="$X/130m" \
    --scale 520m="$X/520m" --scale 1.2b="$X/1.2b" --scale 300m="$S" \
    --out "$X/report_registered"
python -m tools.order_followup.ch_forms_report scales --scale 130m="$X/130m" \
    --scale 300m="$S" --scale 520m="$X/520m" --scale 1.2b="$X/1.2b" --out "$X/report_forms"
```

## 相关进度

Part F（`ch_rates`）与 Part G（`ch_edit`）正在本集群运行，完成后会单独推送到本结果分支。
Part E 的 `scales` 一路同样依赖 Part A 的 `X`，在 Part A 解除阻断前保持待办。
