# DS-1017 版 benchmark CSV 说明（2026-12-02）

旧 CSV 中的 R0-DS / Qwen-DS / Random-DS / R0-Arch / R1 / exp40-Best 来自 **exp40/exp41 DeepSeek-V4-preview 链**。
本次新增 **DS-1017（deepseek-flash / DS-1017，新 Skill agent）** 的 E6-A/E6-B/E6-C 结果；旧数据保留，不做覆盖。
原始旧表在首次重建时备份为 `*.pre_ds1017.csv`（本地，不提交）。

## 版本与数据源

| 配置 | 数据源 | 说明 |
|---|---|---|
| DS1017-R0 | `E6A_full24/test_metrics_gpu*.jsonl` | E6-A R0-only；24 场景 × rep1/rep2；Swin+SG Direct；support PSNR 选 best ckpt |
| DS1017-final | `E6A_full24/test_metrics_final_gpu*.jsonl` | E6-A final；R0/R1 按 support PSNR 选轮次；rep1+rep2 |
| DS1017-setA / setB | `E6B_full24/test_metrics_final_gpu*.jsonl` | E6-B 两组随机 5 张 DIV2K_train support；完整 LLM 流程 |
| DS1017-size1 / size3 / size5 | `E6C_support_size/test_metrics_final_gpu*.jsonl` + E6-B setA | E6-C support 数量 k=1/3/5；size5 = setA |
| LPIPS | `ds1017_lpips/<set>/*.jsonl` | hybrid fixed-LQ + VGG-LPIPS 复评，4 组各 16,800 行已完成；`build_ds1017_csvs.py` 自动读取 |

- 指标：RGB joint-MSE PSNR、SSIM（11×11 Gaussian σ1.5）、VGG-LPIPS。
- 1/2/3-deg：按 exp41 GT 步数分组（每组 8 个场景），组内场景等权。
- 旧表与新表的差异：DS-1017 使用 24 场景 × 2 rep（E6-A）/ setA/B / k=1/3/5；旧 exp40 表是单链 R0/R1/exp40-Best。

## 已更新的 CSV（`benchmark_results/`）

| 文件 | 更新方式 |
|---|---|
| `degradation.csv` | 追加 DS-1017 列（R0/final/setA/setB/size1/size3 × 1/2/3-deg × PSNR/SSIM/LPIPS）；同时修正旧 1-deg 标签行的错位 |
| `ablation.csv` | 追加 DS-1017 行（R0/final/setA/setB/size1/size3/size5，DIV2K/LSDIR PSNR/SSIM/LPIPS） |
| `blind_id_accuracy.csv` | 追加 DS-1017 行（E6-A R0/R1/final/oracle、E6-B setA/B、E6-C size1/3/5；Type/Spec 定义不变） |
| `blind_id_detail_ds1017.csv` | 新增：逐挑战 GT/预测/Type/Spec 明细（长表） |
| `ds1017_summary.csv` | 新增：各变体 overall + 1/2/3-deg 汇总 |
| `ds1017_scenarios.csv` | 新增：逐挑战 PSNR/SSIM/LPIPS 长表 |
| `ds1017_rounds.csv` | 新增：R0/final/setA/setB/size1/3/5 + E6-A 单 rep 的轮数/超参对比 |
| `ds1017_round_flow.csv` | 新增：E6-A R1 触发/CHANGE/训练、R2、selected rounds、E6-C 配对差值 |
| `ds1017_r0/`, `ds1017_final/`, `ds1017_setA/`, `ds1017_setB/`, `ds1017_size1/`, `ds1017_size3/`, `ds1017_size5/` | 新增：逐挑战 `DIV2K_benchmark.csv` / `LSDIR_benchmark.csv`（旧 exp40_* 同构） |

## 关键数字（full 24 场景宏平均，LPIPS 待复评/已填）

| 配置 | DIV2K PSNR / SSIM / LPIPS | LSDIR PSNR / SSIM / LPIPS |
|---|---|---|
| DS1017-R0（rep1+rep2） | 26.817 / 0.7562 / 0.3888 | 24.549 / 0.6998 / 0.3836 |
| DS1017-final（R0/R1） | 27.654 / 0.7736 / 0.3751 | 25.241 / 0.7181 / 0.3701 |
| DS1017-setA | 27.633 / 0.7711 / 0.3793 | 25.177 / 0.7153 / 0.3738 |
| DS1017-setB | 27.540 / 0.7667 / 0.3739 | 25.178 / 0.7132 / 0.3683 |
| DS1017-size1 | 27.241 / 0.7639 / 0.3833 | 24.844 / 0.7062 / 0.3786 |
| DS1017-size3 | 27.261 / 0.7597 / 0.3856 | 24.820 / 0.7003 / 0.3813 |
| DS1017-size5 (=setA) | 27.633 / 0.7711 / 0.3793 | 25.177 / 0.7153 / 0.3738 |

盲识别（Type/Spec，%）：DS-1017 E6-A R0 **53.1/46.9**、final **59.4/54.2**、oracle R0/R1 **60.4/55.2**；旧 exp40 Ours 31.2/27.1（preview 链）。

## 复现

```bash
# LPIPS 复评（8 卡 × 3 worker；约 1-2h）
bash rebuttal_runs/scripts/run_ds1017_lpips.sh
# 重建全部 DS-1017 CSV（幂等；LPIPS 完成后重跑即可填充）
python3 rebuttal_runs/scripts/build_ds1017_csvs.py
```

## 未更新的 CSV（说明）

| 文件 | 原因 |
|---|---|
| `summarize_cross_experiment.csv` | 仅是 exp5/exp6 两个旧跨实验的记录，不属于 exp41/E6-A/B/C 的 24 场景链，无 DS-1017 对应 |
| `top20_non_global.csv` / `top20_visualization.csv` | 从旧 exp40-Best 逐图 lead 生成的 top20，依赖全方法逐图排名；本次未重算 |
| `efficiency.csv` / `efficiency_v1.csv` | 模型参数量/MACs/推理时间；DS-1017 仍使用 0.42M RestoreNet，与 exp40-Best 相同，无需改 |
| `DIV2K_benchmark.csv` / `LSDIR_benchmark.csv`（根目录） | 旧单方法汇总（mambairv2），各方法逐挑战结果在子目录；DS-1017 使用 `ds1017_*/` |

## 披露

- `degradation.csv` 旧列仍为 preview 链；DS-1017 列才是新版本。不要把两套数字混为同一模型。
- E6-A 的两个 rep 是独立 agent run；final 为 support PSNR 选择，不是 oracle；oracle R0/R1 仅用于与旧表定义对齐。
- E6-B/E6-C 的 support 来自 DIV2K_train（setA/B 独立随机 5 张；size1/3 嵌套于 setA），与 E6-A 的 exp41 DIV2K_valid support 来源不同，不能把 setA/B 差异直接当作 support-set 方差。
- LPIPS 复评使用 hybrid fixed-LQ 协议（7 个非确定场景用 E1E2_fixed_lq 同一实现）；4 组 × 16,800 行均已完成（E6-A R0/final、E6-B setA/B、E6-C size1/3；setA/B 与 size1/3 的缺失 run 已用 1 worker/卡补跑）。
