# A — 跨规模切换（ch_scales）：注册读法输出

设计见代码分支 `experiment/mechanism-followup-20261229` 的
`tools/order_followup/FOLLOWUP_20261229.md` A 部分。E 部分在这批运行上的读法在
`../forms/scales/`，设计见 `FOLLOWUP_20261230.md`。

## 运行

训练在一台 4 × H100 的机器上完成，不在回传 B、C、D 的 8 × H100 集群上。每个规模 16 个运行
（4 个顺序 × 2 个镜像 × 前半程 AdamW 或 Muon），全部完成，报告的 `pending` 为空。

| 规模 | 完成 | 计划摘要 |
|---|---:|---|
| 130M | 16 / 16 | `a15640d25710537ab07351a8a83448730901718174aea19a83e6bd7b389cd22e` |
| 520M | 16 / 16 | `c353fc2a19283cca81ea1d6de41e571e2173f788de70678ec68b228335a63a94` |
| 1.2B | 16 / 16 | `6b4500436339a16008c3dcacfe1383296959bb7a86eeff877600fe927a200ed7` |
| 300M | 16 / 16 | `3e9c05c5c8049b771c4cdfda590a9cb8be848ca347c7836d1f9a000d3f210de0` |

300M 是提出这些预测时所用的规模，只作对照列出，不进入合并。

## 报告

    python -m tools.order_followup.ch_scales_report --scale 130m=PATH --scale 520m=PATH \
        --scale 1.2b=PATH --scale 300m=PATH --out DIR
    python -m tools.order_followup.ch_forms_report scales --scale 130m=PATH --scale 300m=PATH \
        --scale 520m=PATH --scale 1.2b=PATH --out DIR

用提交 `7bdf4ec` 和 `8483d7e` 的代码在同一批运行上各跑一次，两个目录共 24 个输出文件逐字节相同。

## A 的注册判词

总判词：**replicated**。规则是：三个新规模合并（`pooled_new_scales`）上的 P1 和 P2 都是
supported，并且没有哪个新规模在这两条上是 contradicted。合并上第 682 步的五条预测：

| 预测 | 对比 | 指标 | 预测方向 | 均值 [95% 区间] | 判词 |
|---|---|---|---|---|---|
| P1 | 前半程 Muon − AdamW | neutral C | 负 | −0.893 [−1.215, −0.588] | supported |
| P2 | 前半程 Muon − AdamW | Rebind | 负 | −3.003 [−5.558, −1.449] | supported |
| P3 | AM − MA | Rebind | 正 | +2.930 [+0.846, +6.267] | supported |
| P4 | AM − MA | neutral C | 正 | +0.758 [+0.420, +1.110] | supported |
| P5 | MA − AA | Rebind | 负 | −2.897 [−5.908, −0.944] | supported |

单个规模上并不都成立：

- 130M：P2、P5 为 supported；P1、P3 的区间含零；P4 方向相反且区间含零。
- 520M：P1 至 P4 为 supported；P5 的区间含零。
- 1.2B：五条都是 supported。

逐规模数值见 `stdout.txt` 和 `predictions.csv`。

## E 的 F1 在这批运行上的读法

指标是 `as_given` 类在前半程的 Muon − AdamW 差，预测为正。130M 和 300M 是定义这些类别时
所用的规模，新规模只有 520M 和 1.2B。

| 范围 | 均值 [95% 区间] | 判词 |
|---|---|---|
| 520M 与 1.2B 合并 | +4.529 [+0.024, +8.887] | supported |
| 1.2B | +8.301 [+2.563, +14.600] | supported |
| 520M | +0.757 [−9.375, +10.987] | 方向相同，区间含零 |

合并上的下界接近零，支持来自 1.2B。逐顺序为 +11.33、+12.79、−8.79、+2.78。

## 文件

- `readout.json`：判词和每条预测的数值。
- `predictions.csv`：每个规模和合并上的五条预测，含逐顺序数值。
- `fit.csv`：各规模各路径在第 341、405、682 步的 `train_M`、Seen、Rebind。
- `<规模>/contrasts.csv`、`<规模>/means.csv`、`pooled_new_scales/contrasts.csv`：全部对比和均值。
- `<规模>/plan.json`：注册的计划。300M 的那份与代码分支的
  `tools/order_followup/registered_20261229/anchor_300m.json` 相同。
- `stdout.txt`：报告打印的摘要。

`means.csv` 里的 `Rebind_early_false`、`unready_top`、`neutral_unready_top` 是早先的分类，
不能当作"下一行写错变量"的证据来读。首个错误行的形式以 `forms/` 下的读法为准。

本目录不含权重和逐题原始输出。
