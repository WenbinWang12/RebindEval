# Part J 等位移训练 — 运行中进度

更新时间：2026-12-31T05:42Z（UTC）
冻结提交：3265611（experiment/mechanism-followup-20261229）

单元测试 28/28 通过；四个宽度 prepare 校验通过；smoke 13/13 通过（含 1.2B 显存检查）。

## 当前完成（默认块内任务）

| 宽度 | 参考格 done | 匹配格 accepted/not | 固定格 done | 合计 |
|---|---:|---:|---:|---:|
| 300m | 9/16 | 0/40 | 不跑（ladder） | 9/56 |
| 130m | 4/8 | 0/12 | 0/8 | 4/28 |
| 520m | 4/8 | 0/12 | 0/8 | 4/28 |
| 1.2b | 2/8 | 0/12 | 0/8 | 2/28 |

发散：0。未匹配搜索：0（匹配格尚未进入搜索阶段）。

## 说明

8 卡全部在跑，四宽度同时开跑；300M 的 p05/p025 两个精确 SVD 臂较慢。本目录只含进度，
最终报告、每个宽度的 plan.json、matching.csv/runs.csv/cells.csv/contrasts.csv 与中文 README
将在全部任务完成后由 supervisor 自动回传，不 force-push。
