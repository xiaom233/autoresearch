# DS-1017 鲁棒性补跑（E6-A rep3 / E6-B setC）

按 `rebuttal_plan/AutoIR_DS1017_鲁棒性实验执行计划.md` 完成：E6-A 固定 support 集补第三次 run（rep3），E6-B 更换 support 集补第三组（setC）。沿用各自现有 DS-1017 流程；rep1/rep2、setA/setB 的既有结果直接复用。

## 执行

- **E6-A rep3**：24 个场景复用 rep1/rep2 的同一组 5 对 support（rep3 文件与 exp41 源逐字节一致，`support_manifest.json` 记录 hash）。每场景独立盲识别（worktree 隔离）→ `predicted_params.json` → Direct Swin+SG R0 训练（2 epoch，seed 42）。按既有规则触发 R1：23/24 触发（verdict UNCERTAIN 或 support PSNR <35），反思结果 21 NO_CHANGE、2 CHANGE（blind_0017 删 speckle、blind_0024 glass→gaussian），R1 训练 2 次；R2 无触发。
- **E6-B setC**：每场景从 DIV2K-train 池独立采样 5 图（`SEED_C=20261208`；与 setA 重叠 0 张，与 setB 总重叠 2 张），用该场景 GT 管线物化 support LQ。独立盲识别 + 策略选择 + 训练；23/24 触发 R1（3 CHANGE：blind_0001 删 quantization_hist、blind_0003 lens→glass、blind_0011 补 speckle），R2 反思 2 项均 NO_CHANGE。blind_0018_setC 的 GCM R0 训练 NaN（与 Exp2 的 GCM 不稳定一致），R1 为 NO_CHANGE，无可用 checkpoint，按失败标注、分母 23。
- setC 的 R1 训练策略沿用 R0 架构（DC 变更未改变 Tier S/A 架构门控）；与 setA/setB 的 R1 单独策略 Agent 流程不同，已在本说明中披露。

## 结果（fixed-LQ 选模，PSNR RGB）

| 组 | DIV2K | LSDIR | 场景数 |
|---|---:|---:|---:|
| E6-A rep1 | 28.030 | 25.553 | 24 |
| E6-A rep2 | 27.278 | 24.928 | 24 |
| E6-A rep3 | 27.773 | 25.243 | 24 |
| E6-B setA | 27.633 | 25.177 | 24 |
| E6-B setB | 27.540 | 25.178 | 24 |
| E6-B setC | 27.124 | 24.627 | 23 |

- E6-A 三次 within-scenario SD：DIV2K 0.714、LSDIR 0.593；median/max gap 0.457/13.043、0.359/10.854。
- E6-B 三组 within-scenario SD：DIV2K 1.016、LSDIR 0.940；median/max gap 0.421/8.825、0.346/9.046（23 个三组齐全场景）。
- 选中轮次：E6-A rep3 为 R0 23 / R1 1；setC 为 R0 20 / R1 3。

## 文件

- `robustness_summary.json/md`：三组汇总 + 逐场景表。
- `selection_E6A_rep3.jsonl`、`selection_E6B_setC.jsonl`：support-PSNR 选模结果（含 checkpoint SHA、exp_meta、各轮 support PSNR）。
- `test_metrics_rep3_gpu*.jsonl`、`test_metrics_setC_gpu*.jsonl`：逐图 fixed-LQ 指标（DIV2K 100 + LSDIR 250/run，共 16,450 行；含 LQ SHA）。
- `reflection_plan_E6A_rep3.json`、`reflection_plan_E6B_setC.json`、`r2_plan_*.json`：R1/R2 触发与依据。
- `tasks_r0.psv`、`tasks_r1_setC.psv`、`tasks_r2_setC.psv`、watcher 日志：训练队列与自动化记录。
- 各挑战目录内保留 `predicted_params*.json`、`reflection.json`、`r1_decision.json`/`r2_decision.json`、`agent_timing*.json`、`r0_result.json`/`r1_result.json`、`support_manifest.json`、`training_strategy*.json`。
- 相关脚本：`rebuttal_runs/scripts/build_ds1017_robustness.py`、`collect_robustness_r0.py`、`collect_robustness_r1.py`、`select_robustness_rounds.py`、`aggregate_robustness.py`、`wait_*_then_*.sh`、`enqueue_robustness_r1.py`、`build_robustness_*_tasks.py`。
- 指令：`E6A_full24/BLIND_INSTRUCTIONS_rep3.md`、`REFLECT_INSTRUCTIONS_rep3.md`；`E6B_full24/BLIND_INSTRUCTIONS_setC.md`、`STRATEGY_INSTRUCTIONS_setC.md`（反思沿用 `REFLECT_INSTRUCTIONS.md`）。

## 口径与限制

- 指标为 PSNR RGB / SSIM（与 E6-A/E6-B 既有 fixed-LQ 评测一致，无 LPIPS）；同一场景三组/三次比较使用相同固定 LQ（`lq_sha256` 一致；不一致会被 `aggregate_robustness.py` 标记）。
- 选模按 support PSNR；rep3/setC 与既有 rep1/rep2、setA/setB 使用同一评测脚本与数据划分。
- 结果只说明测试范围内的重复性/支持集敏感性；最大 gap 仍大，不能声称普遍稳定。E6-A 与 E6-B 的 support 来源不同（DIV2K_valid vs DIV2K_train），不能直接合并方差解释。
