# H100X 缺失文件交接，2026-11-27

接续 `5ed9f89`。H100X 对缺项的判断正确：环境、HF 模型和私有数据集下载成功，
不等于冻结实验工程已经齐备。不要重新生成数据、手工拼一个 CAMPAIGN，或把
`tools/` 当成运行源码覆盖上去。

## 已经做完的部分：优先使用 OSU 完整包

OSU 已成功连接并读取。已生成 `osu-complete.tar.gz`：493 个文件，原始内容
950,855,195 字节，压缩后 100,778,580 字节。**两个原始模板的 93 条 code/data
记录全部匹配 SHA256；493 个归档文件全部回读校验通过。** 模板本身没有修改。

```text
OSU 目录：/research/nfs_liu_1736/wang.21020/Muon_reasoning/transfers/h100x_20261127_osu_v3/
文件：osu-complete.tar.gz、INPUT_MANIFEST.json、RECEIPT.json
整包 SHA256：653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf
```

完整包已覆盖下面 A100 补充包的用途，接收者只需要完整包。仍需在 H100X 连接现有
模型权重和 tokenizer cache，并通过本机检查/smoke；不包含 12.8 GB 的基础权重。

**源机器也有不完整的旧引用，已在独立 recovery 目录恢复：**

- OSU 缺少模板引用的 `scripts/rr_surface_v5_scale_20261024/`。从 A100 原目录取得
  byte copy，其中 13 个注册文件直接匹配；`eval_s_panel.py`、`prepare_scale_campaign.py`
  和 `gate_scale.py` 的匹配原件来自 OSU 实际运行的 `rr_e4f_igsm_20261121/`。
- VarTrace 模板中的 `_osu/manifest.json` 和 `_osu/DATA_AUDIT.json` 两条记录，
  对应的是 OSU `data/rr_vartrace_v1_E1/` 保存的原始字节。它们与当前 `_osu` 目录
  的 site-copy 元数据不同。已将同哈希原件放在**传输包**所要求的目标路径；
  没有覆盖 OSU live 数据，也没有修改 campaign 来迎合现有文件。
- 原 manifest 含 `/root/work/R/data/rr_vartrace_v1_E1/...` 的绝对路径，因此包中也保留
  原始 `data/rr_vartrace_v1_E1/`，H100X 还要建立 `/root/work/R -> $R` 别名。
  不要漏掉这个别名，也不要重写 manifest。
- 首次失败的导出报告仍保留在 OSU 的 `h100x_20261127_osu_v1` / `v2` 目录，
  recovery 位于 `transfers/h100x_20261127_recovery/`；只有 **v3** 是成功的完整包。

这些恢复是原件的字节复制，不是重新生成模板或数据。完整包的 manifest 为每个文件
记录了读取路径与是否来自 recovery overlay。所有工作发生在新增 transfer 目录，
没有改变源机器的冻结实验文件。

## A100 补充包（备份，不必重复下载）

从 A100 的实际运行工程导出了源码和数据补充包，未改动源文件。包含 417 个文件，
原始内容共 994,454,704 字节，压缩包 109,734,212 字节。导出时逐文件计算 SHA256，
随后重新读取压缩包内的每个文件，417/417 通过。

文件在 A100：

```text
/home/wenbin/Muon_reasoning/transfers/h100x_20261127_a100_v1/a100-support.tar.gz
/home/wenbin/Muon_reasoning/transfers/h100x_20261127_a100_v1/INPUT_MANIFEST.json
/home/wenbin/Muon_reasoning/transfers/h100x_20261127_a100_v1/RECEIPT.json
```

`a100-support.tar.gz` 的 SHA256：

```text
77b686d80960ca23c44c7c728d2cab0bd0b97ec3647772e39ef33c9e0e659972
```

这是私有传输包，含原始路径和实验数据，不是脱敏发布包；不要提交到公开 GitHub。
它补齐 A100 能提供的依赖，**不包含 OSU 的两个 1.2B 模板**，不能单独通过 bootstrap。
也不包含模型权重、凭据、live E4F component 注册目录或 worker 状态。

公开仓库新增四个独立工具，不改冻结 trainer/evaluator：

- `todo/bootstrap/export_inputs.py`：在源服务器导出白名单文件；OSU 模式额外沿两个
  原始模板收集依赖并核对注册哈希。源文件缺失或不匹配就失败。
- `todo/bootstrap/import_inputs.py`：校验整包与逐文件 SHA256，只允许导入全新目录，
  拒绝路径穿越、链接及重复成员；不会覆盖已有工程。
- `todo/bootstrap/check_inputs.py`：在目标机器检查两个模板的 code/data 清单、完整
  source manifest、data audit、额外运行依赖及可选的离线 tokenizer。
- `todo/bootstrap/audit_osu_queue.py`：在两个 OSU 节点上只读检查 workers、claims、
  node-local run directories、final COMPLETE、进程与失败标记。

## 取得 OSU 文件

已经有上面的 v3 完整包，无需重做。若需要复现导出，使用原始工程加独立 recovery
overlay；直接在 OSU 旧工程上导出会准确报告上述缺项。两边同名文件可以有不同字节，
必须以原始 1.2B 模板的哈希为准。

```bash
# 把仓库中的 export_inputs.py 复制到一个新的交接工具位置后，在 OSU 执行。
# --out 必须是一个尚不存在的目录。
python3 -I /path/to/export_inputs.py \
  --root /research/nfs_liu_1736/wang.21020/Muon_reasoning \
  --out /research/nfs_liu_1736/wang.21020/Muon_reasoning/transfers/h100x_osu_inputs \
  --profile osu-complete \
  --overlay /research/nfs_liu_1736/wang.21020/Muon_reasoning/transfers/h100x_20261127_recovery
```

导出器的输入是 `reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json`
和 `reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json`。
它还收集同级 scale 目录下的 `decision/`、`source_manifest_path`、data root、
冻结 code/data 文件、gate 的 audit/stop-equivalence 证据和原始模型小文件。
所有最终用到的绝对路径都应按实际模板再次核对。

先把成功的完整包和 `RECEIPT.json` 传到 H100X 的永久盘。可由有 VPN 的本机中转；
不要求 H100X 能直接 SSH 到 OSU。不要把 SSH 私钥或密码放进包。

## H100X 导入与离线检查

先 `git pull --ff-only`，并阅读本机永久保存的
`/gemini/user/private/RebindEval-session/START_HERE.md`。

完整包应导入全新目录，例如：

```bash
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
G=/gemini/user/private/RebindEval
$PY -I "$G/todo/bootstrap/import_inputs.py" /path/on/permanent/storage/osu-complete.tar.gz \
  --sha256 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf \
  --out /gemini/user/private/RebindEval-frozen
R=/gemini/user/private/RebindEval-frozen/project
```

如果只拿到了 A100 补充包，可用同一工具导入另一个全新 staging 目录并检查内容；
不要把它当成已经通过注册校验的完整工程。

然后完成这些工作：

1. 读取两个模板中的 `root`、`data_root`、`source_manifest_path`、`source_path` 和
   code/data 路径；为原始绝对项目根建立指向 `$R` 的本地别名。通常包括
   `/research/nfs_liu_1736/wang.21020/Muon_reasoning`、`/home/wenbin/Muon_reasoning`
   和 `/root/work/R`。
   若一个别名已存在且指向其他内容，停下来核对，不能用 `ln -sfn` 覆盖。
   别名本身不存放数据，真实内容仍全部在 `/gemini/user/private`。
2. 将已下载的两个 `model.safetensors` 接到 `$R/models/{adamw,muon}_1.2b_4/` 中。
   保留包内的原始小文件，逐一比较现有 HF 小文件。**不要用模型目录整体替换**，
   以免丢掉原始 `REVISION`、`SHA256SUMS`。完整 source manifest 必须再次相等。
3. 连接 tokenizer 缓存。两个 evaluator 会把 `HF_HOME` 改为
   `campaign.root/cache/huggingface`；仅在 shell 中 export 已验证的 assets cache 不够。
   将 `$R/cache/huggingface` 指向
   `/gemini/user/private/RebindEval-assets/cache/huggingface`，同样先检查目标是否已存在。
4. 检查 `iGSM_legacy_a1ed1d0` 的 `git rev-parse HEAD` 与 `git status --porcelain`。
   应为 `a1ed1d04600add811beb08b58d9912ed30999642` 且工作树干净。
   导出省略了源机器的 Git config/hooks/logs，不需要继承它们。
5. 执行只读检查：

```bash
$PY -I "$G/todo/bootstrap/check_inputs.py" --root "$R" --check-tokenizer \
  --receipt /gemini/user/private/RebindEval-assets/FROZEN_INPUT_CHECK_20261127.json
```

检查成功只说明输入通过，不代表 smoke 通过或 OSU 已释放实验块。
填 env 中的 `R=$R`，核对当前 `hostname`；保留 `HC=h100x` 和永久盘 `RUNS`。

## 开跑前必须纠正的队列交接

2026-11-27 11:32:59 UTC（19:32:59 新加坡）在 h200 实测，随后在 h100 复核：

| 块 | completed | worker STATUS | claims | h200 run dir |
|---|---:|---:|---:|---:|
| iGSM k0-o22 | 0 | 0 | 0 | 0 |
| iGSM k2-o22 | 0 | 0 | 0 | 0 |
| VarTrace k2-o22 | 0 | 0 | 0 | 0 |
| VarTrace k0-o22（留在 OSU） | 3 | 3 | 1 | 3 |

h200 的相关 launcher/driver/worker 进程列表为空；历史日志的最后一行不能当成
当前仍在运行。未启动或停止任何进程。快照位于 OSU
`transfers/h100x_20261127_osu_v1/QUEUE_h200.json` 和 `QUEUE_h100.json`。
这个快照是迁移可行性的证据，**不是已经持有排他调度权的保证**；H100X 开跑前
要再次核实，并记录 OSU 后续不会按旧 env 启动这三个块的安排。

**H100X 和 OSU 不共享磁盘。** 在 H100X 新注册 `hosts={h100x}`，不会使 OSU
本地的 `hosts={h200}` campaign 自动跳过。不要依赖原任务文件中这项隐含假设。

必须从 OSU 取得当时的记录，至少包括三块的原 campaign SHA256、每个 cell 的
STATUS/attempt、claims、已有 run directory、final COMPLETE 数、相关 launcher/driver
和 `.FAILED` 标记。**只有零 completed 不够**：正在训练、失败尝试和已创建的 run
directory 也需要检查。旧的 `STATE_20261127.md` 不是实时释放凭证。

- iGSM k0-o22、k2-o22：确认没有开始后，仅停止仍在等待的
  `h200_1p2b_igsm` wrapper；记下具体 PID、时间、原命令和后续队列安排。
  不停止 worker，不写伪造的 DONE/FAILED。
- VarTrace k2-o22：不干扰正在运行的 k0-o22。若旧 shell 已读入包含两块的 `ITEMS`，
  只修改磁盘上的 env 不会改变该 shell 的数组。应在明确的块边界完成交接，
  或由 OSU 操作者安排仅含 k0-o22 的后续 launcher，并记录如何保证不会启动 k2-o22。
  若 k2-o22 已经开始，撤回迁移，保持整块在原 host class。
- 不覆盖、删除或篡改 OSU 的冻结 CAMPAIGN。原注册作为历史证据保存；H100X 在新的
  report tree 下注册，并在 amendment 中关联旧、新 SHA256 与 OSU 停止记录。
- 不把 OSU 的 E4F component campaign/workers/claims 原样装到 H100X 的 live report
  路径。否则 `e4f_chain.sh` 会看到 h200 注册并跳过，还可能写 DONE，而实际上未跑任何 cell。
- 源机器已有的 520M spectral `.FAILED` 仍是未解决证据；新机器没有该文件不等于
  源队列检查干净。保留记录，沿用 task 04 的决策边界，不能通过清标记绕过。

先写 dated amendment，再跑 smoke，先 task 01 验收、打包，再 task 02。
运行目录仍使用用户指定的永久盘。此前 nvfile 的跨目录 hard-link 观测已经保留，
无需继续换盘或重复调查；实际保留权重/谱导出的结果仍必须检查，不能仅凭 daemon
启动成功就认为权重已保留。现有代码会删除已评估的权重及 completed checkpoint，
发现保留失败时不要继续让后续 cell 消耗 GPU。

## 打包时的两个细节

- VarTrace 复评分脚本在公开仓库的 `tools/packaging/vt_final_rescore.py`，原任务中
  `_e4f_readings/vt_final_rescore.py` 是本机未提交目录。使用服务端原副本，并与参考版比较。
- `pkg_profile_h100x.patch.md` 的 h100x profile 必须覆盖 `/gemini/user/private`、真实工程
  根、run root、两个旧路径别名及当前 hostname。不要把用户名 `root` 当成全局字符串
  替换；那会破坏 JSON 中的 `root`、`run_root` 等键。用完整路径前缀替换。
  修改派生的打包工具，不改冻结实验源码；原 `tools/SHA256SUMS.txt` 应继续通过。

最终仍按任务验收：36/36 cells、所有注册评估步、每个 cell 的 dW 两个文件、
`units not reproduced 0`、`scoring conflicts 0`、ZIP 校验通过以及传出机器的包哈希。
输入包的 PASS 不属于这些训练结果。
