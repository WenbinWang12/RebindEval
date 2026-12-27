# VarTrace Spectral 实际更新投影补充实验

设置为 VarTrace E4F、block `k0-o21`、rotation 0、order_seed 20261021、step 682，谱退火步数为 0。每个基座使用原顺序的 256 个 probe_M 训练锚点，每家族 16 题。方向是实际训练位移 `D_p = W_base - W_end,p`，使用 224 个 hidden matrices、FP32、eager attention，并关闭 TF32。三个梯度分别为原题与两次名字置换，随机种子为 `20261225 + 11*i + 1/2`。

主拟合使用 `D_p ≈ gS + hH`，报告 `κ = |h/g|`。噪声稳健性拟合增加 `nN`。Gram 与投影跨题汇总后用 FP64 求解。20,000 次 paired family bootstrap 以 16 个家族为重采样单位，seed 为 20261227，三谱指数共享抽样。置信区间为 percentile 95% CI。

300M 与 520M 四组列为正式分析。130M 两组的原始 EXPORT 未给出明确 base_revision，因此列为探索性结果。谱指数对应 checkpoint 使用各自归档学习率，结果是机制一致性证据。

## 正式结果

| 基座 | κ(p=0) | κ(p=0.5) | κ(p=1) | 严格递减 |
|---|---:|---:|---:|---|
| 300m-adamw | 0.398689 [0.373641, 0.423634] | 0.386051 [0.365299, 0.405520] | 0.378929 [0.359574, 0.396930] | 是 |
| 300m-muon | 0.407410 [0.380208, 0.435262] | 0.394124 [0.366803, 0.420327] | 0.385661 [0.359840, 0.410911] | 是 |
| 520m-adamw | 0.414407 [0.381560, 0.451644] | 0.398606 [0.371419, 0.427824] | 0.389091 [0.364418, 0.414776] | 是 |
| 520m-muon | 0.420687 [0.387952, 0.455849] | 0.400779 [0.374711, 0.428829] | 0.391242 [0.366620, 0.417693] | 是 |

## 探索性结果

| 基座 | κ(p=0) | κ(p=0.5) | κ(p=1) | 严格递减 |
|---|---:|---:|---:|---|
| 130m-adamw | 0.385159 [0.351523, 0.420442] | 0.367321 [0.336629, 0.398232] | 0.361641 [0.333289, 0.390187] | 是 |
| 130m-muon | 0.389622 [0.360386, 0.418786] | 0.377701 [0.351665, 0.402912] | 0.371636 [0.346808, 0.395464] | 是 |

双分量严格递减为 6/6 组，加入噪声分量后为 6/6 组。正式四组分别为 4/4 与 4/4。
两种拟合合计 36/36 项 κ 差的配对 95% CI 完全位于零以上。

G2 有效推理准确率使用已核验的 768 条分母和用户提供的六组计数。κ 与准确率的对应图为描述性对应关系。
G2 准确率严格递增为 6/6 组。各 arm 的 main_lr 与 aux_lr 记录在 `per_arm.csv`。不同的归档学习率将结论限定为机制一致性证据。

## 验收与复算

300m-adamw 双臂验收复现的 Muon−AdamW Δκ 为 +0.0058293883，加入噪声后为 +0.0058286650，两项均达到 0.0001 的误差要求。

若结果目录缺少 `vt/`，先从仓库根目录生成数据，再从已归档的逐题统计重算报告。最后一个命令使用固定 checkpoint 复验哈希并独立求解 pooled Gram。

```bash
OUT=results/spectral_delta_kappa_20261227
python3 tools/e4f_code/vartrace/vt_generate.py --out "$OUT/vt"
python3 -m tools.role_followup.spectral_report --root "$OUT"
HF_ENDPOINT=https://hf-mirror.com python3 -m tools.role_followup.spectral_verify --root "$OUT"
```

## 文件

- `summary.json` 保存每组拟合、配对对比、严格单调计数及独立复算检查。
- `per_arm.csv` 保存每个基座、谱指数、拟合方式的 κ、95% CI、g、h、h/g、噪声系数、更新范数和 Gram 条件数。
- `paired_contrasts.csv` 保存三个 κ 差及配对 95% CI。
- `per_question_gram_projection.csv` 保存逐题 Gram 和投影 sufficient statistics。
- `raw/` 保存 256 题结果记录、checkpoint receipt 与输入哈希。
- `verification.json` 保存独立 FP64 复算与 18 个 Spectral checkpoint 的复验哈希。
- `gradient_recheck/` 保存第二轮逐题梯度、Gram、投影与更新范数复算差值。
- `kappa_by_p.png`、`rebind_accuracy_by_p.png`、`kappa_vs_rebind_accuracy.png` 为结果图。

三个 CSV 与 summary 由逐题记录重新生成，并检查了记录数、家族计数、checkpoint receipt 与运行器内 pooled fit。
