# 对 ICML 服务器实验质询的逐项回复

锚点：DS-1017 E6-B setA Full。所有新实验使用同一份 **canonical 固定 LQ**（24 场景 × 350 图 = 8,400 张，DIV2K 100 + LSDIR 250/场景），哈希清单见 `fixed_lq/manifest.json`；LQ 由锁定环境按 `make_lq(sid, "{ds}/{image}", "test-lq-v1", "v1")` 生成。全部为既有 checkpoint 的补评估或按清单补训练，未改动旧记录。

## P0-1 N2N zero-shot 与 5-LQ 自监督适配

- 已有可复用：官方 `model_gauss5-50_b4e100r02.pth`；SIDD N2N-ft 22.852/0.3035/0.6162。
- 新训练：24 场景各用 E6-B setA 的 5 张 LQ，从官方权重出发，N2N 自监督同预算（1,000 patches/epoch × 242 epochs，batch 4，241,504 样本）；共 4.06 GPU-h。
- canonical 固定 LQ 结果（PSNR / SSIM / LPIPS）：

| 条件 | DIV2K | LSDIR |
|---|---|---|
| N2N zero-shot | 20.6669 / 0.6194 / 0.4866 | 19.1904 / 0.5651 / 0.4803 |
| N2N-ft (5 LQ) | 20.6935 / 0.6324 / 0.4691 | 18.9360 / 0.5684 / 0.4656 |
| ft − zero（逐图配对均值） | **+0.0265 / +0.0130 / −0.0175** | **−0.2544 / +0.0032 / −0.0147** |

逐图配对：DIV2K +0.0265、LSDIR −0.2544；合并 24 场景的 ft−zero 为 **−0.174 [−0.697,+0.478]**（场景 bootstrap 5000，跨 0）。结论：常规 N2N 流程用同样 5 张目标域 LQ 适配，**PSNR 没有可证实的提升，LSDIR 略降，SSIM/LPIPS 小幅改善**；不能把它写成普遍增益。五张图来源为 setA `support_manifest.json`；AutoIR 另有配对 HQ 用于诊断/选点，两者不是同一信息条件。

## P0-2 等预算非 LLM 对照

- 已有可复用：E1 的 24 个 `decisions/*.json` 保存逐场景可重放候选链、`candidate_scores` 与 `candidates_tested`（4–11 次/场景）。
- 新实验：把冻结的 E1 规则控制器在 **E6-B setA 同一 5 对 support、同一算子/严重度范围与仿真打分接口**上重放，候选 3–10 次/场景（中位 8），18/24 场景选择 R1 链；随后用同样 Swin+SG、2 epoch、固定测试 LQ 训练并评测 24 次（34.10 GPU-h）。
- 结果：LLM setA **27.6328/0.7712/0.3793（DIV2K）**、**25.1766/0.7153/0.3739（LSDIR）**；确定性控制器 **24.3796/0.7010/0.4323**、**22.2121/0.6371/0.4310**；逐数据集配对差 **+3.253（DIV2K）/ +2.964（LSDIR）dB**，合并 24 场景 bootstrap **+3.047 [+1.160,+5.318]**。NED/Exact：LLM 24.31%/13/24，控制器 68.75%/6/24。
- **预算披露**：LLM setA 的 R0 候选为 5–28 次（中位约 19），含反思后更高；控制器为 3–10 次。两者支持集、工具与打分接口相同，但**不是严格等预算**，因此 +3.05 dB 不能全部归因于搜索策略；如需要严格等预算，需按同一上限重跑 LLM agent（未在本轮执行）。

## P0-3 GT 链训练参照

- 新训练：24 场景 GT 链、Swin+SG、2 epoch、与预测链 D 共用训练 HQ 池/预算/固定测试 LQ；34.12 GPU-h。
- 结果（canonical 固定 LQ）：

| 条件 | DIV2K | LSDIR |
|---|---|---|
| GT-chain | 28.2129 / 0.7875 / 0.3656 | 25.5729 / 0.7309 / 0.3613 |
| D_predicted (R0 chain) | 26.9320 / 0.7582 / 0.3868 | 24.5704 / 0.7021 / 0.3823 |
| 配对 GT−D | **+1.281 / +0.029 / −0.021** | **+1.003 / +0.029 / −0.021** |

逐数据集配对差：DIV2K +1.281、LSDIR +1.003 dB；合并 24 场景 bootstrap **+1.082 [+0.127,+2.232]**。NED：GT 0%、D 31.25%；ordered exact：24/24 vs 12/24。该行量化了固定架构/预算下退化估计误差的剩余代价。

## P0-4 主表同口径与延迟

- **基线标准 SSIM**：从各方法逐挑战 CSV 重汇总（24 场景等权，PSNR/LPIPS 与 `main_comparison.csv` 完全一致）。标准 11×11 SSIM 下：X-Restormer 0.8726/0.8573、AirNet 0.8437/0.8368、PromptIR 0.8712/0.8593、N2N 0.8711/0.8568、AgenticIR 0.8766/0.8371、DFPIR 0.8292/0.8110、DIP 0.8624/0.8389；**AutoIR canonical 为 0.7711/0.7153，低于上述 zero-shot 基线**。AutoIR 仍在 PSNR（27.633/25.177）和 LPIPS（0.3793/0.3738）领先；**“所有指标最优”在标准 SSIM 下不成立**。完整表：`baseline_standard_table.csv/md`。
- **DFPIR 官方 CLIP**：19.2906/18.2125（14 denoise25、8 deblur、2 lowlight prompt）；SIDD 官方 5D 26.424（CLIP σ=25）；17.77/16.10 仍是历史随机文本 prompt，不能混用。
- **AutoIR 效率复现**：canonical setA checkpoint（0.421763M），512×512、batch 1、warmup 3 + 10 次同步计时：**fp32 97.5 ms、bf16 57.4 ms**；thop MACs **110.49G @512²**、**441.98G @1024²**（与 `efficiency.csv` 一致）；1024² 延迟 fp32 **392.9 ms**。因此稿件 111G/98.3 ms 对应 512² fp32，数值可复现。
- **MambaIR-V2 8123.6 ms**：`mamba_ssm` 环境已不存在，无法在本次复测；原始同口径日志未找到，标 `needs_artifact`。

## P1 已有结果补证据

- **鲁棒性（canonical 固定 LQ，全六组同一 LQ）**：

| 组 | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| rep1 | 28.0307/0.7814/0.3716 | 25.5537/0.7258/0.3666 |
| rep2 | 27.2777/0.7658/0.3787 | 24.9276/0.7104/0.3736 |
| rep3 | 27.7766/0.7717/0.3759 | 25.2453/0.7164/0.3719 |
| setA | 27.6328/0.7712/0.3793 | 25.1766/0.7153/0.3739 |
| setB | 27.5406/0.7667/0.3739 | 25.1776/0.7132/0.3683 |
| setC | 27.1260/0.7542/0.3831 (n=23) | 24.6282/0.6933/0.3812 |

  六组现在共享同一份逐图 LQ 哈希，不再只有 13 个场景可配对；setC 的 blind_0018 仍为 GCM R0 NaN、R1 NO_CHANGE，分母 23；setC 的 R1 沿用 R0 策略，setA/B 会重新调用策略，差异需在正文披露。
- **SIDD 定性**：逐块指标（1,280/1,275/1,120 三个分母）与部分方法的恢复图存在；但 AutoIR、M_blind、X-Restormer 的 restored 图像未落盘（checkpoint 在，需重推理），因此本批只能给指标与现有可恢复方法的裁剪；稿件若保留这三者的视觉解释需补推理图，否则应改为定量陈述。
- **成本/模型身份**：`cost_ledger.csv/md`：E6-A rep1/2 81.12 GPU-h、E6-B setA/B 82.57；rep3 36.98（26 runs）、setC 38.59（27）、GT-chain 34.12（24）、非 LLM 34.10（24）、N2N-ft 4.06（24）。token/API 费用、缓存 token、逐阶段 LLM 墙钟缺失；`723+/267+/400+/3,840` 仍缺去重台账，不能作为精确计数。DS-1017 的 deepseek-flash、Qwen baseline qwen3.7-plus-2026-05-26、AgenticIR qwen3-vl-plus 为声明值，缺 API 原始日志。

## 交付文件

- `fixed_lq/`：canonical LQ + manifest（8,400 图）。
- `gt_chain/`：24 次 GT 链训练、selection、评测。
- `n2n_ft/`：24 个 5-LQ 适配 checkpoint；`eval/n2n_zero_shot_*`、`eval/n2n_ft_*`。
- `nonllm_seta/`：24 个规则控制器 decision、训练与评测。
- `eval/`：六组鲁棒性、D、GT、N2N、非 LLM 的逐图指标。
- `requests_summary.json`、`baseline_standard_table.csv/md`、`latency_autoir*.json`、`cost_ledger.csv/md`、`CHECK_REPORT.md`。
- 复现脚本：`rebuttal_runs/scripts/{build_icml_fixed_lq, build_icml_gt_chain_tasks, eval_icml_fixed_lq, collect_icml_gt_chain, build_icml_n2n_ft_tasks, n2n_train_seta_one, run_icml_nonllm_seta, build_icml_nonllm_tasks, collect_icml_nonllm, aggregate_icml_requests, build_icml_cost_ledger}.py` 与 `wait_*_then_*.sh`。

## 仍未闭合

1. 严格等预算的 LLM 参考（按控制器 3–10 次候选上限重跑 agent）未执行；当前对比为同支持/同工具、不同实际预算。
2. SIDD 的 AutoIR/M_blind/X-Restormer 视觉裁剪需重推理；现有产物不足以支撑图像级解释。
3. MambaIR-V2 8123.6 ms 的原始日志/环境缺失。
4. token/API 费用与 `723+/267+/400+/3,840` 去重台账缺失。
