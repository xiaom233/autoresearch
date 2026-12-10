# ICML AutoIR 服务器实验质询：现状核查

锚点：DS-1017 E6-B setA Full（canonical）。核查只读既有记录；新产物写入本目录，旧记录保留。代码基准 `7630c81`（文档同步后）。

| 需求 | 状态 | 现有证据 / 缺口 | 场景数 |
|---|---|---|---|
| P0-1 N2N zero-shot | 已有可复用（需在统一固定 LQ 上补评估） | 官方权重 `benchmark/Neighbor2Neighbor/pretrained_model/model_gauss5-50_b4e100r02.pth`；历史合成/ SIDD 逐图记录存在，但 setA 固定 LQ 上的逐图记录缺失 | 24 |
| P0-1 N2N-ft（5 LQ） | 需新训练 | SIDD 已有 `22.852/0.3035/0.6162`；历史合成 N2N-ft `20.66/18.91` 使用 exp40 support + 另一批测试 LQ；E6-B setA 同口径缺失。脚本 `scripts/n2n_finetune.py` 与官方权重可用，训练实现为 N2N 自监督 | 24 |
| P0-2 等预算非 LLM 搜索 | E1 证据可复用；setA 等预算对照需新实验 | E1 24 个 `decisions/*.json` 含 `pipeline_R0/R1`、`candidate_scores`、`candidates_tested`（可重放、可计数），但 support 为 exp41，不是 E6-B setA；LLM 的 setA 候选/仿真预算可从各 challenge 的 reflection/agent_timing 回收 | 24 |
| P0-3 GT 链训练参照 | 需新训练 | 未发现全 24 场景、同模型 GT-chain 训练；E5c 仅单场景诊断。P2 预测链 Swin+SG 条件为 D（26.9317/24.5706，setA），可作为配对基线 | 24 |
| P0-4 基线同口径 SSIM | 部分可复用/部分需重做 | X-Restormer 等恢复图 tar 存在（`benchmark_results/xrestormer/DIV2K_gpu*.tar` 等，含 clean/restored/degraded），可复算标准 SSIM/LPIPS；审计 CSV `P1_consistency/baseline_ssim_audit.csv` 给出标准 11×11 值但未逐图绑定 LQ/checkpoint；其余基线需逐项核查恢复图覆盖 | 24 |
| P0-4 DFPIR 官方 CLIP | 已有可复用 | `benchmark_results/paper_ds1017/dfpir_official_clip.csv`：19.2906/18.2125（prompt 计数 14/8/2）；SIDD 官方 26.424（CLIP σ=25） | 24 / SIDD |
| P0-4 延迟/效率 | 部分缺证据 | `efficiency.csv` 为 1024×1024：AutoIR 0.42M/441.98G/397.5 ms；主表 111G/98.3 ms 与 MambaIR-V2 8123.6 ms 未找到同口径原始日志 → 需在 512×512 batch1 重测（环境允许时） | — |
| P1 鲁棒性固定 LQ 复评 | 需补评估 | rep3/setC 的选中 checkpoint 与主协议逐图记录存在，但 LQ 仅在 13 个场景哈希一致；需用同一份 canonical 固定 LQ 重评 rep3/setC（并同步重评 setA/B/rep1/2 以严格配对） | 24（每 run） |
| P1 SIDD 定性图 | 可复用（需出图） | E4 SIDD 的 LQ/GT/各方法 restored 输出与逐块指标存在；可生成典型块及 SSIM/LPIPS 较差块的固定裁剪 | 1,280 块 |
| P1 成本/轮次/模型身份 | 部分可复用、部分缺失 | P3 轮次逐场景日志、EXP_META、训练 GPU-h、部分 DC 墙钟存在；token/API 费用与 512×512 部署延迟台账缺失；723+/267+/400+/3,840 无去重台账 | — |

本轮新增产物：canonical 固定 LQ（24 场景）、GT 链 24 次训练、N2N-ft（setA 5 LQ）24 次训练与 N2N zero-shot 评估、等预算非 LLM 搜索（若 E1 不能直接复用）、rep3/setC 固定 LQ 复评、SIDD 定性图、成本台账。每项完成后在本目录回填数据路径与分母。

## 2026-12-10 结果回填

| 项 | 状态 | 结果与证据 |
|---|---|---|
| P0-1 N2N zero/ft | 已完成 | zero 20.6669/0.6194/0.4866（DIV2K）、19.1904/0.5651/0.4803（LSDIR）；ft 20.6935/0.6324/0.4691、18.9360/0.5684/0.4656；ft−zero 合并 −0.174 [−0.697,+0.478]（跨 0）。`eval/n2n_*` |
| P0-2 非 LLM 对照 | 已完成（预算披露） | 控制器 24.3796/22.2121 vs LLM setA 27.6328/25.1766；合并配对 +3.047 [+1.160,+5.318]；NED 68.75% vs 24.31%。控制器候选 3–10 次，LLM R0 5–28 次，严格等预算参考待定。`nonllm_seta/`、`eval/nonllm_*` |
| P0-3 GT 链 | 已完成 | GT 28.2129/25.5729 vs D 26.9320/24.5704；合并 GT−D +1.082 [+0.127,+2.232]；NED 0% vs 31.25%，exact 24/24 vs 12/24。`gt_chain/`、`eval/gt_chain_*` |
| P0-4 标准 SSIM | 已完成（基线表） | X-Restormer 0.8726/0.8573、AirNet 0.8437/0.8368、PromptIR 0.8712/0.8593、N2N 0.8711/0.8568、AgenticIR 0.8766/0.8371；AutoIR 0.7711/0.7153，标准 SSIM 下低于上述基线；PSNR/LPIPS 仍领先。`baseline_standard_table.csv/md` |
| P0-4 AutoIR 延迟 | 已完成 | 512² batch1 fp32 97.5 ms / bf16 57.4 ms；MACs 110.49G@512²、441.98G@1024²；1024² fp32 392.9 ms。`latency_autoir*.json` |
| P0-4 MambaIR 8123.6 ms | 未复测 | `mamba_ssm` 环境缺失，原始日志未找到，标 needs_artifact |
| P1 鲁棒性六组固定 LQ | 已完成 | rep1/2/3、setA/B/C 在同一 canonical LQ 上重评：28.0307/27.2777/27.7766、27.6328/27.5406/27.1260（DIV2K）；setC n=23。`eval/robustness_*`、`requests_summary.json` |
| P1 SIDD 定性 | 部分 | AutoIR/M_blind/X-Restormer 恢复图未落盘，需重推理；指标与部分方法裁剪可用 |
| P1 成本 | 已完成台账、缺 token | `cost_ledger.csv/md`；token/API/cache、723+/267+/400+/3,840 去重台账缺失 |
