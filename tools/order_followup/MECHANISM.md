# VarTrace 机制补充实验

沿用 2026-12-27 已完成的 order、mixed 与 lr 归档。三组推理均使用已有权重，单卡、FP32、eager、batch 32，不重训。旧归档只读。新任务需要原归档的 tools 目录和本次新增的分析与推理模块。

## CPU 统计

在指定 CPU 服务器使用 Python 3.10、NumPy、tokenizers 运行。order 目录包含原 plan、panel、flow、macro、16 份 ladder 输出，及 vt 下的 eval_plan 和 k0-o21 真实训练日程。tokenizer.json 使用原模型快照。运行前应确认日程存在，以便使用实际曝光次数。

```bash
test -s order/vt/schedules/schedule_k0_s20261021.jsonl &&
CUDA_VISIBLE_DEVICES='' python3 -m tools.order_followup.unknown_replay \
    --root order --tokenizer tokenizer.json --out results
```

每个条件按 8 个基座等权，16 个题族共同配对重采样 20,000 次。用每种错名在本题族的实际曝光和词元数匹配。均匀参照未控制全局频率。相近曝光为主分析，完全等曝光为敏感性检查。两种匹配的样本覆盖不同。

## GPU 推理

- rescue 覆盖 8 个基座的 16 个 E4F 微调端点。Seen、熟悉名全部错位、全新名三种条件各 256 道母题。对照原生贪心、无修改重放、题内名修正、就绪修正、联合修正和不依赖就绪信息的替换。就绪与替换对照对每次符合条件的提议最多改一次，后续路径和累计改动数可能不同。
- mirror 复用 8 个 mixed 端点，对同一批文本翻转名字在微调时的角色履历。672 个位置均做目标位置与较早位置的交叉测量，另报 208 个等长位置。较早位置的自由生成仍可能经过目标位置。
- spectral 复用 12 个训练终点和另外 12 个训练损失跨越阈值附近的权重。测相同的六种解码和 1,207 对竞争名字。按原训练损失曲线在相邻节点插值观测指标。p=0、1e−4 未到阈值，保留终点，缺失的等拟合结果不外推。谱指数对比方向为 p=1 减 p=0。

在 OSU 新目录内使用旧 env.sh 的解释器和离线缓存，令 Q 指向已完成的归档，N 指向新目录。令 PYTHONPATH 指向 N。按实验分别执行 prepare。worker 使用共享文件锁领取不同端点，可通过 gpuq 让卡，重新排上时从已完成的分块续跑。三个实验各有独立 manifest，修改协议后须换新目录。

```bash
"$PY" -m tools.order_followup.mechanism prepare --kind "$KIND" --archive "$Q" --root "$N" --batch 32
~/.local/bin/gpuq submit --gpus "$ID" -- bash "$N/worker.sh" "$KIND"
"$PY" -m tools.order_followup.mechanism status --kind "$KIND" --archive "$Q" --root "$N"
```

## 回收与汇总

每组完成后把该组 manifest.json 和 raw 目录顶层的完整端点 json.gz 文件复制到指定 CPU 服务器。无需拷贝 weights 或 raw/parts。保留原目录结构，GPU_ROOT 下有 rescue、mirror、spectral 子目录。汇总会拒绝不完整和跨协议的样本。传入原始 equal_fit.csv 的路径供 spectral 使用。

```bash
CUDA_VISIBLE_DEVICES='' python3 -m tools.order_followup.mechanism_report \
    --kind "$KIND" --root "$GPU_ROOT" --order order --fit "$FIT" --out "reports/$KIND"
```

解码的主比较为 D = (Muon − AdamW)错位 − (Muon − AdamW)Seen，计算各干预 D 减原生 D 以及就绪减替换对照。同时核对 Muon 自身的有效率、答案、受益和受损题数。只有 Muon 的错位表现自身提升、相对差距缩小且超过替换对照，才支持就绪环节可修复。不能把改善比例解释为自然中介效应。
