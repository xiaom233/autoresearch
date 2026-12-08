# DS-1017 补实验执行状态（2026-12-04）

依据：`rebuttal_plan/18_DS1017_服务器补实验与表格一致性任务卡.md`（commit 523bbea）与 `rebuttal_runs/DS1017_AUDIT/audit.md`（359 checks, 0 failed）。

## P0：版本/口径锁定 ✅

- `P0/canonical_metrics.jsonl`：4 组 × 16,800 行统一长表（model_version / experiment / run_id / scenario / dataset / image / checkpoint_sha / round / metric_version / lq_sha / support_set / PSNR / SSIM / LPIPS）。
- `P0/table_sources.json`：表→run/filter 映射与全部源文件 SHA256、GT SHA256。
- `P0/table_consistency_report.{json,md}`：111 项检查，0 失败；含 checkpoint 二进制 SHA256、GT 哈希、论文表行复算、1/2/3-deg 算术一致、DC 计数（final rep1 29/48 Type、27/48 joint；pooled 57/96、52/96）。
- 入口：`rebuttal_runs/scripts/build_p0_canonical.py`。

## P1：独立协议核查

- **P1.2 baseline SSIM 冲突** ✅ 报告：`P1_consistency/baseline_ssim_audit.{md,csv}`。根因：论文表 0.6261 等值来自旧“简化标量 SSIM”（trans CSV）；2026-07-16 修正后的标准 11×11 Gaussian SSIM 为 0.8726（nontrans/per-method 一致）。DS-1017/SIDD/E6 均用标准 SSIM；主表需统一到标准口径（或标注旧口径）。逐图 full re-eval 未执行。
- **P1.1 DFPIR 官方 5D CLIP 接口** ✅ 协议已冻结：`P1_DFPIR_official/protocol.json`（官方 checkpoint sha `db0b4130...`；prompt 来自官方 `test_5D_DFPIR.py`）。映射（GT task label，oracle 任务标签，非 test PSNR 选择）：noise→denoise σ25（14 场景）、blur→motion deblur（8）、global→lowlight（2）、compression-only→denoise σ25 fallback。评测器：`eval_dfpir_official_synthetic.py`（同一 hybrid fixed-LQ，24 场景 × 100+250）。✅ 已运行，结果见下方最终结果。

## P2：六单元模块消融 ✅ 完成

- 输出根：`P2_ablation/`；不覆盖 E6A/B/C。
- 冻结 manifest：`P2_ablation/manifest.json`（support setA 5 对逐场景哈希、训练 2ep/batch16/LR5e-4/seed42、Swin+SG Direct、test hybrid fixed-LQ）。
- 单元：
  - A Random：24 个冻结随机管线（1/2/3 步平衡，seed 2026120301+）→ plain Swin 训练。
  - B Qwen ✅：原论文 Qwen 协议（`qwen3.7-plus-2026-05-26`，`exp37/scripts/qwen_blind_id.py`，exp41/exp40 已记录 24 条）。复用 exp40 `qwen_direct_swin_*` 权重（同 Qwen DC、Swin+SG、2ep/batch16/LR5e-4/L1；`model.py`/`prepare.py` 自 exp40 未变，`train.py` 仅验证/指标代码变化），在 setA 5 对 support 上重新选点（step 15092×10、11319×6、3773×6、7546×2）；未重训。
  - C DC* ✅：论文 (c) 粗粒度感知池（简化 Skill：每大类一个代表函数、无小类；历史均值 20.86/19.33 对应 exp42）。按要求改用**新 DS-1017 agent** 在 setA 5 对 support 上重跑 24 场景盲识别（8 个 worktree 隔离子 Agent 并行；24/24 非空、仅含 12 个代表函数、≤3 步），再按 P2 协议重训。
  - D DC：DS-1017 R0 DC + plain Swin；21 个默认场景复用 E6-B setA R0，3 个非默认架构（0012 OCAB / 0018 GCM / 0020 ColorPre）补训。
  - E DC+RS：复用 E6-B setA R0（策略配置）。
  - F Full loop：复用 E6-B setA final（support 选点 R0/R1）。
- 训练队列：27 任务，`tasks_resume_all.psv`，8 卡 `gpu_runner.sh` 排队；首轮 8 个（A0001-0007、D0012）07:35 UTC 启动，约 47 imgs/s/GPU。
- 事故：GPU4/6 曾 NVML error；重启恢复后 8 卡 CUDA 自检通过，全部重启；`gpu_runner.sh` 已修复 `|| true` 的失败掩蔽。
- 训练完成后：`p2_collect.py` → `p2_eval.sh`（A/E/D_new hybrid LPIPS）→ `p2_aggregate.py`（表 + 场景级 bootstrap；F 复用）。

## P3：自适应多轮（2/3/4/5）

- 冻结规则（E6-B 协议）：R1 触发 23/24（0008 高 support 跳过）；R2 触发 2（0001/0020）；R2-0020 CHANGE 但 support 18.25 < R1 20.07（Δ−1.82 ≤2）→ R3/R4 不触发。
- R2-0020 完整测试已评：DIV2K 17.106 / LSDIR 16.416（较 R1 变差）；`P3_rounds/metrics/R2_0020_full.jsonl`。
- 汇总脚本 `build_p3_rounds.py`（R0 指标取自 P2 E 评；R1/support-best 取 ds1017_lpips/E6B_final setA；R2 取 0020 评测；R3/R4 复用最后一轮并标 0 触发）。✅ 已运行，结果见下方最终结果。

## P4/P5

- P4（新 DS-1017 same-DC same-budget DFPIR）与 P5（新 24 条 held-out 链）为条件实验；任务卡规定仅在主文需要对应主张时执行。当前未启动。

## 复现/入口

| 项 | 路径 |
|---|---|
| P0 | `rebuttal_runs/scripts/build_p0_canonical.py` |
| P2 冻结/队列 | `rebuttal_runs/scripts/build_p2_ablation.py`、`P2_ablation/manifest.json`、`tasks_resume_all.psv` |
| P2 收集/评测/汇总 | `p2_collect.py`、`p2_eval.sh`、`p2_aggregate.py` |
| P3 汇总 | `build_p3_rounds.py` |
| P1 DFPIR | `eval_dfpir_official_synthetic.py`、`run_p1_dfpir.sh`、`P1_DFPIR_official/protocol.json` |
| P1 SSIM 审计 | `P1_consistency/baseline_ssim_audit.md` |

## 最终结果（2026-12-04 完成）

### P2（六单元消融）

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A Random | 16.659/0.4809/0.5405 | 15.620/0.4396/0.5342 |
| B Qwen | 21.216/0.6513/0.4779 | 19.520/0.5904/0.4739 |
| C DC* (coarse categories) | 23.766/0.6643/0.4598 | 21.888/0.6110/0.4501 |
| D DC (plain Swin) | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC+RS (strategy) | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full loop | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |

配对（DIV2K / LSDIR，场景级 bootstrap 10k）：Qwen B−A +4.56/+3.90（20/24）；coarse DC* C−A +7.11/+6.27（20/24）；**fine vs coarse DC D−C +3.17 [+1.25,+5.36] / +2.68 [+0.93,+4.67]（18/24、19/24）**；DC D−A +10.27 [+6.88,+13.74]（23/24）；RS E−D +0.04/−0.02（CI 跨 0）；反思 F−E +0.66/+0.63；F−A +10.97/+9.56。完整 CI 见 `P2_ablation/P2_differences.csv`。

**补充：裸 Swin 固定基线（SG 计入 RS，2026-12-08）**

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A0 Random + Swin | 16.794/0.4850/0.5397 | 15.769/0.4441/0.5330 |
| B0 Qwen + Swin | 21.463/0.6575/0.4775 | 19.742/0.5948/0.4734 |
| C0 DC* + Swin | 23.812/0.6669/0.4573 | 21.854/0.6116/0.4495 |
| D0 DC + Swin (blind_0020 R1 DC) | 27.293/0.7615/0.3880 | 24.795/0.7046/0.3825 |
| D DC + Swin+SG | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC + RS | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full (RS+CLR) | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |

配对（PSNR Δ [95% CI]，胜场；DIV2K / LSDIR）：DC D0c−A0 +10.50 [+7.02,+13.93] 23/24 / +9.03 [+6.05,+12.19] 23/24；fine−coarse DC D0c−C0 +3.48 [+1.57,+5.69] 21/24 / +2.94 [+1.20,+4.90] 21/24；**SG D−D0c −0.36 [−0.73,−0.07] 10/24 / −0.22 [−0.50,−0.005] 11/24**；**RS E−D0c −0.32 [−0.79,+0.07] 11/24 / −0.24 [−0.72,+0.11] 12/24**；RS 超出 Swin+SG E−D +0.04 [−0.13,+0.24] 2/24 / −0.02 [−0.26,+0.18] 2/24；反思 F−E +0.66 [0.00,+1.73] 3/24 / +0.63 [−0.01,+1.64] 2/24；F−D0c +0.34 [−0.34,+1.35] 13/24 / +0.38 [−0.17,+1.22] 14/24。D0c = D0 的 blind_0020 替换为 R1 修正 DC + 裸 Swin，其余 23 场景仍 R0 DC；完整 CI 见 `P2_ablation/P2_swin_differences.csv`（原始 R0-DC D0 见 `P2_swin_differences_originalR0DC.csv`）。

结论：DC 是主要增益来源；SimpleGate 在本协议下没有正收益（DIV2K 显著为负，SSIM/LPIPS 中性）；RS 相对裸 Swin 无正收益（点估计为负，CI 跨 0；场景特定配置中 GCM +1.88、OCAB +0.28、ColorPre −0.75/−1.35，均为 R0 DC 下）；反思（CLR）是非 DC 组件中唯一正收益（+0.66，集中在 3 个场景）。

**blind_0020 corrected-DC sensitivity（2026-12-08）**：R0 DC 将 glass/stretch 误判为 gaussian/scale；R1 修正 DC 后：裸 Swin 16.632/15.949、Swin+SG 16.955/16.295、ColorPre+SG（F）18.183/17.496；GCM 两次 NaN（lr5e-4@5079、grad-clip1@4580）不可训练。把 D0 的 blind_0020 替换为 R1-DC 裸 Swin（其余 23 场景仍 R0 DC）得到 corrected D0：DIV2K **27.293/0.7615/0.3880**、LSDIR **24.795/0.7046/0.3825**（原 27.160/24.670）；SG D−D0c −0.36 [−0.73,−0.07] / −0.22 [−0.50,−0.005]；RS E−D0c −0.32 [−0.79,+0.07] / −0.24 [−0.72,+0.11]。在正确 DC 上 ColorPre 是 0020 最优配置，此前的伤害归因于 R0 DC 误识别而非 ColorPre 本身。

### P3（自适应多轮）

| Round | opp | trig | changed | trained | last-model DIV2K | support-best DIV2K |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 24 | 24 | 0 | 24 | 26.971 | 26.971 |
| R1 | 24 | 23 | 3 | 3 | 27.633 | 27.633 |
| R2 | 24 | 2 | 1 | 1 | 27.588 | 27.633 |
| R3/R4 | 24 | 0 | 0 | 0 | 27.588 | 27.633 |

### P1（DFPIR 官方 CLIP）

DIV2K **19.291/0.5663/0.4999**；LSDIR **18.212/0.5266/0.4875**；8,400 行、LQ 哈希与主评测一致。旧随机 text 17.77/16.10；正确官方 CLIP 提升 +1.5~+2.1 dB，仍远低于 DS-1017 Full。

### P1.2（SSIM 口径）

论文表旧简化 SSIM（X-Restormer DIV2K 0.6261）vs 标准 11×11（0.8726）；主表需统一。
