# DS-1017 补实验执行状态（2026-12-03）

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
  - B Qwen：**blocked**（无原 Qwen 协议生成器/API ID 日志；旧 Qwen 预测为 exp41 support）。
  - C DC*：**blocked**（无 coarse DC*/ADP 实现；不自行发明）。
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

## 最终结果（2026-12-03 完成）

### P2（六单元消融）

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A Random | 16.659/0.4809/0.5405 | 15.620/0.4396/0.5342 |
| D DC (plain Swin) | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC+RS (strategy) | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full loop | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |
| B Qwen / C DC* | blocked | blocked |

配对：DC D−A **+10.27** [6.90,13.68] 23/24；RS E−D +0.04 [−0.12,+0.24] 2/24；反思 F−E +0.66 [0.00,+1.73] 3/24；F−A +10.97。完整 CI 见 `P2_ablation/P2_differences.csv`。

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
