# 实验结果总览（2026-12-11）

本文件汇总 DS-1017、E1/E2、DC/CLR/RS 补充实验、ICML 数据审计与服务器质询补实验的最终结果，并给出逐项证据路径。旧记录均保留；所有新评估基于显式协议与哈希清单，汇总数值以本文件引用的明细为准。

## 1. 主运行与固定 LQ

- **canonical_run_id = E6-B setA Full**：DIV2K **27.6325 / 0.7711 / 0.3793**，LSDIR **25.1768 / 0.7153 / 0.3738**（8,400 条逐图记录）。表 2/表 3 Full/表 5/表 9 统一到该运行；表 2 原 E6-A rep1 行需替换（差异 −0.397/−0.377 dB）。
- **canonical 固定 LQ**：24 场景 × 350 图（DIV2K 100 + LSDIR 250/场景），8,400 张，`ICML_SERVER_REQUESTS/fixed_lq/manifest.json`；所有新实验共用该 LQ。

## 2. 六组重复/支持集结果（同一 canonical 固定 LQ）

| 组 | DIV2K PSNR / SSIM / LPIPS | LSDIR PSNR / SSIM / LPIPS |
|---|---|---|
| rep1 | 28.0307 / 0.7814 / 0.3716 | 25.5537 / 0.7258 / 0.3666 |
| rep2 | 27.2777 / 0.7658 / 0.3787 | 24.9276 / 0.7104 / 0.3736 |
| rep3 | 27.7766 / 0.7717 / 0.3759 | 25.2453 / 0.7164 / 0.3719 |
| setA | 27.6328 / 0.7712 / 0.3793 | 25.1766 / 0.7153 / 0.3739 |
| setB | 27.5406 / 0.7667 / 0.3739 | 25.1776 / 0.7132 / 0.3683 |
| setC | 27.1260 / 0.7542 / 0.3831（n=23） | 24.6282 / 0.6933 / 0.3812（n=23） |

- 固定支持三次（rep1/2/3）：within-scene SD **0.715/0.594 dB**；median gap 0.456/0.359，max gap **13.043/10.854**（24 场景）。
- 更换支持三组（setA/B/C）：within-scene SD **1.017/0.940 dB**；median gap 0.421/0.346，max gap **8.825/9.046**（23 场景；setC 的 blind_0018 GCM R0 NaN、R1 NO_CHANGE）。
- 与 13 场景严格子集结论一致（0.714/0.593、1.016/0.940）；现在六组共享完整逐图 LQ 哈希，不再只有 13 场景可配对。setC 的 R1 沿用 R0 策略，setA/B 会重新调用策略，差异需披露。
- 数据：`ICML_SERVER_REQUESTS/eval/robustness_gpu*.jsonl`、`requests_summary.json`、`DS1017_ROBUSTNESS/robustness_summary.md`。

## 3. 服务器质询补实验

| 实验 | 结果 |
|---|---|
| **GT 链 vs 预测 R0 链 D**（均为 Swin+SG、同预算/固定 LQ） | GT **28.2129 / 0.7875 / 0.3656**、**25.5729 / 0.7309 / 0.3613**；D 26.9320 / 24.5704；GT−D **+1.281/+1.003 dB**，合并 **+1.082 [+0.127,+2.232]**；NED 0% vs 31.25%，exact 24/24 vs 12/24 |
| **N2N zero-shot vs 5-LQ 自监督适配** | zero 20.6669 / 19.1904；ft 20.6935 / 18.9360；ft−zero 合并 **−0.174 [−0.697,+0.478]**（跨 0）；SSIM/LPIPS 小幅改善 |
| **LLM setA vs 确定性规则控制器**（同 support/工具/打分） | LLM 27.6328 / 25.1766；控制器 24.3796 / 22.2121；合并 **+3.047 [+1.160,+5.318]**；NED 24.31%/13/24 vs 68.75%/6/24。控制器候选 3–10 次，LLM R0 5–28 次，**非严格等预算** |

- 数据：`ICML_SERVER_REQUESTS/{gt_chain,n2n_ft,nonllm_seta}/`、`eval/`。
- 成本：rep3 36.98、setC 38.59、GT 链 34.12、非 LLM 34.10、N2N-ft 4.06 GPU-h；`cost_ledger.csv`。

## 4. 基线与效率（P0-4）

- **标准 11×11 SSIM**（逐挑战 CSV 重汇总，PSNR/LPIPS 与主表一致）：X-Restormer 0.8726/0.8573、AirNet 0.8437/0.8368、PromptIR 0.8712/0.8593、N2N 0.8711/0.8568、AgenticIR 0.8766/0.8371、DFPIR 0.8292/0.8110、DIP 0.8624/0.8389；**AutoIR canonical 0.7711/0.7153，低于上述 zero-shot 基线**。AutoIR 仍在 PSNR/LPIPS 领先；“所有指标最优”不成立。表：`baseline_standard_table.csv/md`。
- **DFPIR 官方 CLIP**：19.2906/18.2125；SIDD 官方 26.424（σ=25）；17.77/16.10 为历史随机 prompt。
- **AutoIR 延迟**：512² batch1 fp32 97.5 ms、bf16 57.4 ms；MACs 110.49G@512²、441.98G@1024²；1024² fp32 392.9 ms。稿件 111G/98.3 ms 对应 512² fp32。
- **MambaIR 8123.6 ms**：环境缺失，未复测。

## 5. Exp1（blind_0014 DC/CLR）与 Exp2（RS 矩阵）

- **Exp1**：42 事件/38 管线；MMD² R0 1.226 → R1 0.522 → R2 ≈0；Δ(R1−R0)=−0.704 [−0.737,−0.672]，Δ(R2−R1)=−0.522 [−0.567,−0.479]。A1–A5 图见 `DC_CLR_RS_VIS/figures/`；A5 跨场景面板未做。
- **Exp2**：T1 contrast+JPEG GCM +1.529（仅 1/3 seed）/OCAB −0.316；T2 motion+JPEG GCM +1.229/OCAB +0.362；T3 JPEG GCM 失效/OCAB +0.900（DIV2K；LSDIR 同向）。GCM 9 个 run 中 5 个权重 NaN、1 个推理 NaN，按 fail 标注。选择器回放：真实 T1→GCM、T2→默认（motion 误判 gaussian）、T3→默认；输入干预可区分 GCM/OCAB/默认。图与 summary 见 `DC_CLR_RS_VIS/`。

## 6. SIDD（独立真实噪声实验）

- AutoIR/Skill 1,280 块 **30.5885/0.6743/0.4512**；1,275 块 30.5852/0.6743/0.4513；1,120 块 30.5328/0.6705/0.4513。
- X-Restormer 31.954/0.7163/0.4213；DFPIR-ft 31.982/0.7997/0.3638（不同协议）；官方 DFPIR 5D 26.424/0.5308/0.5419；M_blind 30.634/0.6949/0.4143。
- AgenticIR 适配 31.812/0.7900/0.4433（JPEG-CAR 换 noise50、SR 排除）；pure noise50 33.663；in-domain Restormer 39.929/0.9250/0.2957（仅参考，不与 zero-shot 混排）。

## 7. 数据审计与文档

- `rebuttal_runs/ICML_DATA_AUDIT/`：canonical 六项、跨表一致性、表 9 分母、DC 指标、退化空间 28 函数、稿件补丁。
- 文档更新：`rebuttal_plan/15_DS1017_当前结果表格.md`（三次/三组与 canonical LQ 注记）、`02_结果与逐条回应_已填写.md`、`16_论文最终表格_DS1017.md`、`rebuttal_runs/STATUS.md`。
- 服务器质询答复：`ICML_SERVER_REQUESTS/RESPONSE.md`、`CHECK_REPORT.md`。

## 8. 未闭合项

1. 表 3(e) 27.200/24.796 的 run_id/checkpoint 哈希登记；表 2 需替换为 canonical setA。
2. 严格等预算 LLM 参考（按控制器 3–10 次候选上限重跑 agent）。
3. SIDD 的 AutoIR/M_blind/X-Restormer 视觉裁剪需重推理；当前只有指标。
4. MambaIR-V2 延迟环境缺失。
5. token/API 费用、723+/267+/400+/3,840 去重台账缺失。
6. Exp1 A5 跨场景轨迹；GCM 稳定性对照（grad-clip 重训 9 格）仍为可选项。
