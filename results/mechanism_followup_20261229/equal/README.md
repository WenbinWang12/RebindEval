# Part J 等位移训练 — 结果回传（中文摘要）

实验：tools/order_followup/FOLLOWUP_20261231_J.md；冻结提交 3265611。
smoke：13/13 通过（见 smoke.txt）。

## 完成情况

- 300m（base 300m-adamw，microbatch 16）：未完成
  - pending 0，failed 0，未匹配搜索 1。
  - 未匹配格子及原因：k0-s2026122801-m0-adamw_at_muon=the rule gives a rate that was already run
  - Muon 1e-3 / AdamW 1e-4 位移比：2.1103
  - 匹配格（units/of、runs、accepted rates、ratios）：
    - adamw_at_muon: 7/8，runs 16，rates [0.0002358, 0.0002367, 0.000233, 0.0002322, 0.000233, 0.000233, 0.000233]，ratios [1.0033, 1.0090, 0.9958, 0.9913, 0.9923, 0.9968, 1.0032]
    - muon_at_adamw: 8/8，runs 9，rates [0.0004555, 0.0004545, 0.0004581, 0.0004469, 0.0004541, 0.0004463, 0.0004511, 0.00045]，ratios [0.9992, 0.9959, 1.0004, 0.9976, 1.0019, 0.9985, 0.9986, 0.9958]
    - p025_at_adamw: 8/8，runs 11，rates [0.000327, 0.0003259, 0.0003284, 0.0003209, 0.000331, 0.0003259, 0.0003237, 0.0003278]，ratios [1.0003, 0.9978, 0.9944, 0.9952, 1.0026, 1.0003, 0.9912, 0.9984]
    - p05_at_adamw: 8/8，runs 11，rates [0.000347, 0.0003452, 0.0003478, 0.0003399, 0.0003505, 0.0003457, 0.0003472, 0.0003421]，ratios [1.0020, 0.9925, 0.9971, 0.9966, 0.9993, 0.9979, 0.9985, 0.9903]
    - p1_at_adamw: 8/8，runs 10，rates [0.00041, 0.0004103, 0.0004134, 0.000404, 0.0004101, 0.0004035, 0.0004096, 0.0004066]，ratios [0.9966, 1.0012, 1.0032, 0.9948, 1.0067, 1.0016, 1.0082, 0.9980]

- 130m（base 130m-adamw，microbatch 16）：完成
  - pending 0，failed 0，未匹配搜索 0。
  - Muon 1e-3 / AdamW 1e-4 位移比：2.4763
  - 匹配格（units/of、runs、accepted rates、ratios）：
    - adamw_at_muon: 8/4，runs 11，rates [0.0003109, 0.0003137, 0.0003042, 0.0003104, 0.0003114, 0.0003116, 0.0003105, 0.0003119]，ratios [0.9936, 1.0063, 0.9939, 1.0034, 0.9916, 0.9968, 1.0022, 0.9952]
    - muon_at_adamw: 8/4，runs 9，rates [0.0003644, 0.0003615, 0.0003656, 0.0003642, 0.0003551, 0.0003526, 0.0003586, 0.0003554]，ratios [0.9992, 0.9967, 1.0017, 0.9984, 1.0026, 1.0042, 1.0054, 1.0075]
    - p1_at_adamw: 8/4，runs 12，rates [0.0003732, 0.0003707, 0.0003747, 0.0003733, 0.0003645, 0.000368, 0.0003699, 0.0003648]，ratios [0.9984, 0.9989, 1.0078, 0.9965, 1.0054, 0.9989, 0.9941, 0.9956]

- 520m（base 520m-adamw，microbatch 8）：未完成
  - pending 0，failed 0，未匹配搜索 1。
  - 未匹配格子及原因：k2-s2026122804-m0-p1_at_adamw=the rule gives a rate that was already run
  - Muon 1e-3 / AdamW 1e-4 位移比：1.8604
  - 匹配格（units/of、runs、accepted rates、ratios）：
    - adamw_at_muon: 8/4，runs 16，rates [0.0001934, 0.0001932, 0.0001906, 0.0001946, 0.0001909, 0.000191, 0.0001929, 0.0001925]，ratios [0.9938, 1.0075, 0.9921, 1.0005, 0.9923, 0.9968, 1.0046, 0.9916]
    - muon_at_adamw: 8/4，runs 10，rates [0.00053, 0.0005229, 0.0005284, 0.0005242, 0.000515, 0.0005257, 0.0005309, 0.0005245]，ratios [0.9995, 0.9963, 0.9994, 0.9971, 0.9908, 0.9966, 0.9987, 0.9990]
    - p1_at_adamw: 7/4，runs 18，rates [0.0004448, 0.0004422, 0.0004437, 0.0004406, 0.0004441, 0.0004495, 0.0004426]，ratios [0.9992, 1.0080, 0.9952, 0.9942, 0.9992, 0.9951, 0.9958]

- 1.2b（base 1.2b-adamw，microbatch 4）：完成
  - pending 0，failed 0，未匹配搜索 0。
  - Muon 1e-3 / AdamW 1e-4 位移比：1.3239
  - 匹配格（units/of、runs、accepted rates、ratios）：
    - adamw_at_muon: 8/4，runs 13，rates [0.0001349, 0.0001335, 0.0001354, 0.0001345, 0.0001329, 0.0001333, 0.0001316, 0.0001311]，ratios [1.0044, 1.0042, 0.9993, 1.0061, 1.0005, 1.0022, 0.9985, 1.0023]
    - muon_at_adamw: 7/4，runs 11，rates [0.000748, 0.0007568, 0.0007547, 0.0007481, 0.000755, 0.0007638, 0.0007687]，ratios [1.0083, 0.9940, 0.9926, 1.0076, 0.9902, 1.0008, 1.0058]
    - p1_at_adamw: 8/4，runs 13，rates [0.0005545, 0.0005615, 0.0005609, 0.0005658, 0.0005595, 0.0005651, 0.0005675, 0.0005647]，ratios [0.9903, 0.9982, 0.9954, 1.0099, 1.0054, 1.0095, 1.0014, 1.0075]

## Rebind 判词与预测

### 300m
- reading=distance；gap=no deficit shown at equal displacement；distance=AdamW only；flattening=no effect of flattening shown
- 预测：
  - J1（near: muon* - adamw，predicted negative）→ same direction, interval includes zero  mean -3.223 [-6.836, +0.488]
  - J2（distance: adamw* - adamw，predicted negative）→ supported  mean -6.445 [-10.938, -2.539]
  - J3（near: p1* - adamw，predicted negative）→ same direction, interval includes zero  mean -0.293 [-1.953, +1.416]
  - J4（distance: muon - muon*，predicted negative）→ same direction, interval includes zero  mean -2.734 [-7.959, +0.830]
  - J5（slope: adamw on log displacement，predicted negative）→ supported  mean -8.297 [-13.543, -3.790]

### 130m
- reading=family；gap=deficit at AdamW's distance only；distance=not shown；flattening=flattening costs
- 预测：
  - J1（near: muon* - adamw，predicted negative）→ supported  mean -3.467 [-7.617, -0.977]
  - J2（distance: adamw* - adamw，predicted negative）→ same direction, interval includes zero  mean -1.367 [-4.834, +1.562]
  - J3（near: p1* - adamw，predicted negative）→ opposite direction, interval includes zero  mean +0.586 [-1.855, +3.174]
  - J4（distance: muon - muon*，predicted negative）→ opposite direction, interval includes zero  mean +0.781 [-0.684, +2.637]
  - J5（slope: adamw on log displacement，predicted negative）→ supported  mean -2.306 [-4.703, -0.428]

### 520m
- reading=neither shown；gap=no deficit shown at equal displacement；distance=not shown；flattening=flattening helps
- 预测：
  - J1（near: muon* - adamw，predicted negative）→ same direction, interval includes zero  mean -1.953 [-4.639, +0.537]
  - J2（distance: adamw* - adamw，predicted negative）→ same direction, interval includes zero  mean -3.125 [-6.445, +0.293]
  - J3（near: p1* - adamw，predicted negative）→ supported  mean -4.362 [-6.445, -2.409]
  - J4（distance: muon - muon*，predicted negative）→ same direction, interval includes zero  mean -2.539 [-5.420, +0.831]
  - J5（slope: adamw on log displacement，predicted negative）→ supported  mean -6.017 [-9.224, -3.027]

### 1.2b
- reading=neither shown；gap=no deficit shown at equal displacement；distance=Muon only；flattening=flattening helps
- 预测：
  - J1（near: muon* - adamw，predicted negative）→ opposite direction, interval includes zero  mean +1.432 [-0.195, +3.451]
  - J2（distance: adamw* - adamw，predicted negative）→ same direction, interval includes zero  mean -2.295 [-5.322, +0.146]
  - J3（near: p1* - adamw，predicted negative）→ supported  mean -2.979 [-5.957, -0.684]
  - J4（distance: muon - muon*，predicted negative）→ supported  mean -1.562 [-2.930, -0.391]
  - J5（slope: adamw on log displacement，predicted negative）→ supported  mean -4.672 [-8.483, -1.566]

## 三个新宽度合起来
- overall：replicated

## 文件
- stdout.txt：报告的完整打印输出。
- <宽度>/matching.csv：每次搜索的学习率、位移、目标、比值、是否接受与原因。
- <宽度>/runs.csv、cells.csv、contrasts.csv：逐运行、逐格与逐对比读数。
- new_widths/contrasts.csv：三个新宽度合起来的对比。
- 每个宽度的 plan.json 在该宽度的子目录内。
