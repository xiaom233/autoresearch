# SIDD 真实噪声 Benchmark 详细说明（2026-12-02）

本文件记录 E4 SIDD 真实噪声评测的完整流程、数据集构成、各 baseline 协议、结果与披露事项。
主结果文件：`E4/sidd/full_eval_1280_summary.{json,md}`；逐图行：`E4/sidd/full_eval/<method>_gpu*.jsonl`（旧 1,120 块）与 `E4/sidd/full_eval_1280_extra/<method>_gpu*.jsonl`（全 1,280 块）。

## 1. 数据集

| 项目 | 值 |
|---|---|
| 数据集 | SIDD (Smartphone Image Denoising Dataset) validation, sRGB |
| 来源 | NAFNet 提供的 SIDD validation lmdb（`datasets/E4/sidd/sidd_val_lmdb.zip`，解压后 `datasets/E4/sidd/lmdb/{input,gt}_crops.lmdb`） |
| 场景/块 | 官方 validation **40 个场景 × 32 块 = 1,280 块** |
| 分辨率 | 每块 **256×256**，RGB 8-bit |
| 键名 | `ValidationBlocksSrgb_0` … `ValidationBlocksSrgb_1279` |
| support | **5 对**：validation 场景 0–4 的第 0 块（keys 0/32/64/96/128），目录 `datasets/E4/sidd/support/` |
| test_full | **1,120 块**：keys 160–1279（场景 5–39），目录 `datasets/E4/sidd/test_full/` |
| test_support_scenes | **160 块**：keys 0–159（场景 0–4），目录 `datasets/E4/sidd/test_support_scenes/` |
| 合并 test | **1,280 块**（test_full + test_support_scenes；含 5 个 support 块 = 0.39%） |
| 无重叠敏感性 | `no_overlap1275`：排除 5 个 support 块后的 1,275 块 |
| 旧口径 | 1,120 块（scene-disjoint，35 场景）保留为 sensitivity |

- `datasets/E4/sidd/manifest.json`：support keys / test keys 列表。
- `datasets/E4/sidd/test_full_manifest.json`：1,120 块的 index/key/scene 映射。
- `datasets/E4/sidd/test_support_scenes/manifest.json`：160 块的 index/key/scene 映射（index 1120–1279 与合并后的 figure id 对齐）。
- `datasets/E4/sidd/test_all_manifest.json`：1,280 块完整 manifest。
- 逐图行中的 `image_id = clean_<index>`（0–1279），与上述 manifest 一一对应。

## 2. 指标与统计

- **PSNR**：RGB joint-MSE（`psnr_rgb`），不是 YCbCr、不是逐通道平均。
- **SSIM**：11×11 Gaussian 窗，σ=1.5。
- **LPIPS**：VGG backbone（`lpips.LPIPS(net='vgg')`）。
- 逐图计算 PSNR/SSIM/LPIPS；full 1,280 为 40 场景**等权宏平均**，同时报告 `test1120`、`balanced40`（每场景第 0 块）、`per-scene macro`、`no_overlap1275`。
- 方法间对比使用**场景级 paired bootstrap**（40 场景，10,000 次重采样），报告 ΔPSNR 均值、95% CI 与胜场景数。
- 所有 baseline 使用同一份真实 clean/degraded pair；GT 仅用于评估（以及下文明确标注的 support 选点/校准）。

## 3. 方法清单与协议

### 3.1 本文系统 / 项目模型

| 方法 | 协议 |
|---|---|
| LQ 输入 | 不恢复，仅作下界 |
| M_blind | 项目预训练通用盲复原模型（0.46M，随机合成退化训练），zero-shot |
| AutoIR/Skill specialist | RestoreNet Swin+SG 0.46M，R0-only；训练数据 = DIV2K clean + Skill 预测退化 `noise_gaussian_YCrCb:1` 合成；EPOCH=2、LR=5e-4、batch16、seed42；**不用 SIDD 图像做梯度**；support PSNR 选点（best step 7546） |
| 规则 specialist | 同架构，规则预测 `YCrCb:5+contrast:4+sat:4`（过度预测），R0-only；best step 3773 |
| DFPIR-blinded（项目参考） | 31M DFPIR，DIV2K 随机退化训练；zero-shot；仅项目内参考，不是官方基线 |
| DFPIR-ft | blinded DFPIR 初始化；DIV2K + Skill 预测 `YCrCb:1` 合成；**1.5 GPU-h**（5400s pure train，batch4 × accum4，lr2e-4，seed42）；5 对 support 验证；snapshot 1/3、2/3、T 与 last，按 support PSNR 选 best；**best = T1/3（opt564，support 34.078）**；SIDD full 1,280 = **31.982**（T2/3 = 30.617，last support 31.927） |

### 3.2 多退化 / all-in-one 基线（zero-shot）

| 方法 | checkpoint / 协议 |
|---|---|
| PromptIR | 官方模型（`benchmark/PromptIR/ckpt/model.ckpt`），zero-shot |
| AirNet | 官方 `All.pth`，zero-shot，float32，tile 1024/pad16 |
| DCPT-5D | 官方 `dcpt_promptir_5d.pth`（5D），zero-shot |
| R2R-5D | 官方 5D checkpoint + prompt bank，zero-shot |
| DATPRL-IR 5-task | 官方 5D checkpoint，zero-shot |
| DATPRL-IR CDD11 | 官方 combined multi-degradation checkpoint，zero-shot |
| DFPIR official release 5D | 官方 `DFPIR-5D-...pth.tar`；CLIP ViT-B/32 prompt σ=25（官方接口）；zero-shot；不是随机 text 的 23.291 非官方协议 |

### 3.3 专用单退化去噪基线（仅 X-Restormer 与 MambaIR-V2）

| 方法 | checkpoint / 协议 |
|---|---|
| **X-Restormer** | 官方 `benchmark/X-Restormer/weights/denoise_300k.pth`（**Gaussian σ=50**），zero-shot。**官方仅发布 σ50**（Google Drive Denoising 文件夹只有该权重，测试配置 `sigma_test: 50`），不存在官方 σ15/25 checkpoint；因此保持 σ50，并在披露中说明其相对 SIDD 中位噪声偏高（σ50 过强去噪；若存在匹配权重结果只会更高，当前行不被高估） |
| **MambaIR-V2** | 官方 `mambairv2_ColorDN_15.pth`（**ColorDN σ=15**），zero-shot。官方 HuggingFace `MambaIRv2_ckpt/` **只有 level15**；level25/50 属于 MambaIR **v1**（不同架构），不适用；v1 的 SIDD-trained realDN 属于 in-domain，不符合本表 zero-shot 口径，未使用 |

### 3.4 其他去噪 / 优化基线

| 方法 | 协议 |
|---|---|
| N2N | 官方 `model_gauss5-50_b4e100r02.pth`（论文协议默认 Gaussian-like，**不使用 σ25 专用 checkpoint**），zero-shot；UNet 48ch，pad32 reflect |
| N2N-ft | 从 gauss5-50 初始化；在 **5 对 SIDD support degraded 块**上自监督 N2N 邻居对微调（**不用 clean GT**）；241,504 samples（论文 N2N-ft 预算：242 epochs × 1000 patches，batch4，lr3e-4，milestones 20/40/60/80%，gamma 0.5）；保存 final model |
| DIP（Ulyanov et al.，单网络） | 逐块 Deep Image Prior 优化（实现复用官方 Double-DIP 仓库的 skip 网络与 `doubledip` 环境，但**不是** Double-DIP 的双网络分解）；在 **5 对 support 上用 GT 校准**迭代数（每对 best step 336/177/191/590/525，中位 **336**），测试块固定 336 步；input noise depth 8，var 1/10；5 尺度 skip net（8–128 channels，bilinear，reflection，LeakyReLU）；Adam lr 1e-3；每块确定性 seed |
| N2N-σ25（仅敏感性） | 官方 `model_gauss25_b4e100r02.pth`；**不属于论文 N2N 协议，不进入主表/结论**；逐图行在 `E4/sidd/full_eval_1280_sensitivity/` |
| AgenticIR（adapted） | `qwen3-vl-plus` 规划器（gpt4v 模式）在 SIDD support 块上规划为 JPEG-CAR → denoising → SR；**SR 因 SIDD GT 为 256×256 原生分辨率而排除**；工具 SwinIR colorCAR jpeg40 → SwinIR colorDN noise50；1,280 块，逐图输出 |

> **DIP SSIM 数据级复核（2026-12-07）**：从 NAFNet SIDD validation lmdb 重建 1,280 块（160 个 support 场景的 degraded 哈希全部匹配），用与评分相同的 `eval_paired` SSIM 逐图复算，DIP **0.7545 完全复现**（逐图误差 0）；skimage 高斯 SSIM（data_range=1, σ=1.5）交叉验证同量级（DIP≈0.81、LQ≈0.30–0.35、N2N≈0.36–0.41）。高 SSIM 的来源：SIDD GT 本身平滑（Laplacian var≈45），LQ 噪声强（≈2607）；DIP 输出极平滑（≈13.5）且对比度 std 接近 GT（14.5 vs 14.7），SSIM 因此偏高。**DIP 低 PSNR 主要来自全局光度偏置**：逐图均值偏移均值 +7.3（std 13.3，p90 +28，暗场景更亮），PSNR 对偏置敏感而 SSIM 的亮度项（C1=1e-4）几乎不敏感；仅做逐通道均值校正后 DIP 为 **PSNR 31.638 / SSIM 0.8282**（原始 26.152 / 0.7545），说明其结构恢复远好于原始 PSNR 所示，但主表保留未校正的原始输出。N2N(σ50) 对 SIDD 去噪不足（输出 Laplacian≈1560），SSIM 仅 0.414。**代码/色域链路（RGB、PNG、同一 SSIM 实现）无错位**；复核脚本 `rebuttal_runs/scripts/verify_sidd_dip_ssim.py`。

### 3.5 未运行 / 不可运行

| 方法 | 原因 |
|---|---|
| FAPE-IR | 本地无权重，需从 HuggingFace 下载大模型，本次未运行 |
| JarvisIR / ProWess / IRAgent | 本地无代码/权重，论文表为空，本次未运行 |

### 3.6 AgenticIR 审计（2026-12-08）

同一 1,280 块、同一 LQ/GT、同一 `eval_paired` 指标下的控制实验：

| Pipeline | PSNR | SSIM | LPIPS | 说明 |
|---|---:|---:|---:|---|
| AgenticIR adapted（planner JPEG-CAR→denoise，SR excluded） | 31.812 | 0.7900 | 0.4433 | 写入主表的 as-executed 行；qwen3-vl-plus planner；工具 SwinIR jpeg40→noise50 |
| 纯 SwinIR noise50（无 JPEG-CAR） | **33.663** | **0.8211** | **0.4181** | 单工具控制；比 adapted 高 **1.85 dB** |
| 纯 SwinIR noise25（无 JPEG-CAR） | 31.199 | 0.6937 | 0.4376 | σ 等级控制 |
| In-domain Restormer（SIDD-trained `real_denoising.pth`） | **39.929** | **0.9250** | **0.2957** | 原 AgenticIR 工具集参考；**in-domain，不可与 zero-shot 基线混排**；vs M_blind **+9.295 [8.367,10.216]**，40/40 场景 |

结论：
- adapted 行可复现（逐图复算 PSNR/SSIM 误差 0；skimage SSIM 一致；R/B swap 显著降分，色域正确；final > LQ 1,280/1,280）。逐图指标：`E4/sidd/agenticir_sidd/agenticir_metrics.jsonl`。
- **规划器的 JPEG-CAR 步骤有害**：SIDD sRGB 块被误判为 JPEG very high；JPEG-CAR 后 noise50 从 33.663 降到 31.812（−1.85 dB）。noise50 也优于 noise25（+2.46 dB）。
- **原 AgenticIR 工具集是 in-domain**：SIDD-trained Restormer 39.929，远高于所有 zero-shot 方法；因此 in-domain 结果单列参考，不能放进 zero-shot 主表，也不能用 adapted 31.812 代表原系统上限。
- adapted 行的 denoising 工具由我们固定为 SwinIR noise50（规划器未执行到该子任务；conda 工具环境缺失；原 `qwen-vl-max` 不可用）；这是受限工具集复现，不是原 AgenticIR 的完整系统。in-domain Restormer 逐图指标：`E4/sidd/agenticir_sidd/agenticir_restormer_lq_metrics.jsonl`。

## 4. 结果（full 1,280，40 场景等权宏平均）

**SIDD 训练数据使用**：主表 learned 方法中，仅 **N2N-ft**（5 对 support 自监督，无 GT）与 **DIP**（逐测试块优化；support GT 校准步数）使用了 SIDD 数据；其余（X-Restormer、DFPIR official/blinded/ft、M_blind、AutoIR/Skill、Rule、PromptIR、AirNet、DCPT、R2R、DATPRL、N2N、MambaIRv2）均为非 SIDD 训练（DIV2K/BSD 合成退化或官方 5D/all-in-one 权重），zero-shot 评测。AgenticIR 的 SIDD-trained Restormer 属 in-domain，单列参考（3.6），不进入 zero-shot 主表。

| 方法 | 类别 | PSNR / SSIM / LPIPS | Δ vs M_blind [95% CI] | 胜场 | no_overlap1275 |
|---|---|---|---:|---:|---:|
| DFPIR-ft | few-shot 同预算 | **31.982 / 0.7997 / 0.3638** | **+1.349 [+0.535,+2.190]** | 27/40 | 31.974 |
| X-Restormer | 专用 σ50 | **31.954 / 0.7163 / 0.4213** | **+1.320 [+0.154,+2.558]** | 19/40 | 31.953 |
| AgenticIR（adapted，SR excl.） | agent（qwen3-vl-plus） | **31.812 / 0.7900 / 0.4433** | **+1.178 [+0.281,+2.091]** | 25/40 | 31.810 |
| DFPIR-blinded | 项目参考 | 31.395 / 0.8205 / 0.3935 | +0.761 [−0.329,+1.901] | 22/40 | 31.389 |
| M_blind | 项目模型 | 30.634 / 0.6949 / 0.4143 | 0 | — | 30.630 |
| AutoIR/Skill | ours（0.46M） | 30.588 / 0.6743 / 0.4512 | −0.045 [−0.720,+0.638] | 24/40 | — |
| DFPIR official 5D | 多退化 5D | 26.424 / 0.5308 / 0.5419 | −4.210 [−4.819,−3.559] | 2/40 | 26.425 |
| DIP | 逐块优化 | 26.152 / 0.7545 / 0.5754 | −4.482 [−6.080,−2.899] | 10/40 | 26.128 |
| N2N | 通用去噪（论文协议） | 24.858 / 0.4141 / 0.5642 | −5.775 [−6.637,−4.898] | 0/40 | 24.857 |
| PromptIR | all-in-one | 24.325 / 0.4061 / 0.5771 | −6.309 [−7.228,−5.348] | 0/40 | — |
| AirNet | all-in-one | 23.660 / 0.3846 / 0.5905 | −6.973 [−8.150,−5.813] | 0/40 | — |
| DCPT-5D | 多退化 5D | 23.161 / 0.3908 / 0.5823 | −7.473 [−9.023,−6.106] | 0/40 | — |
| N2N-ft | few-shot 自监督 | 22.852 / 0.3035 / 0.6162 | −7.782 [−8.631,−6.919] | 0/40 | 22.851 |
| R2R-5D | 多退化 5D | 22.772 / 0.3769 / 0.5855 | −7.862 [−8.945,−6.929] | 0/40 | — |
| 规则 specialist | ours（规则） | 21.312 / 0.6909 / 0.7400 | −9.322 [−11.040,−7.565] | 0/40 | — |
| MambaIR-V2 | 专用 σ15 | 18.329 / 0.4257 / 0.6366 | −12.305 [−13.849,−10.783] | 0/40 | 18.341 |
| DATPRL-IR 5-task | 多退化 5D | 16.057 / 0.2242 / 0.6598 | −14.577 [−17.130,−12.061] | 0/40 | — |
| DATPRL-IR CDD11 | 多退化 | 13.729 / 0.1846 / 0.6901 | −16.904 [−18.245,−15.573] | 0/40 | — |
| LQ 输入 | 不恢复 | 23.662 / — / — | −6.972 | — | — |
| *N2N-σ25（敏感性，不进主表）* | *专用 σ25* | *31.343 / 0.7013 / 0.4446* | *+0.710 [−0.482,+1.965]* | *20/40* | *31.347* |

## 5. 结论

1. **专用去噪/强模型 fine-tune 是 SIDD 上的主要威胁**：X-Restormer（σ50，zero-shot）31.954（+1.32，显著），DFPIR-ft（同预算 1.5 GPU-h）31.982（+1.35，显著，best 在 1/3 预算）。两者均高于 M_blind。
2. **M_blind 30.634 不是全面落后**：它显著落后于 X-Restormer 与 DFPIR-ft；对 DFPIR-blinded（+0.76）只是点估计落后（CI 跨 0）；对**所有多退化/all-in-one 基线**（官方 DFPIR 26.4、PromptIR 24.3、AirNet 23.7、DCPT 23.2、R2R 22.8、DATPRL 13.7–16.1）以及 N2N/N2N-ft/DIP 均领先；与 AutoIR 持平（−0.045，CI 跨 0）。
3. **AutoIR 没有真实 SIDD 优势**：0.46M RestoreNet specialist 30.588，低于 DFPIR-ft 1.39 dB；说明 Skill 预测的 `YCrCb:1` 可迁移，但模型容量/优化是瓶颈。
4. **MambaIR-V2 ColorDN-15（18.329）在真实 SIDD 上分布外失败**；它是官方 v2 唯一的 color-denoising checkpoint（level15 已与 SIDD 中位噪声匹配）。
5. **N2N-ft（22.852）与 DIP（26.152）低于 M_blind**；N2N-ft 在 5 个 support 块上自监督 loss→0 但不跨场景泛化（与论文 N2N-ft 不如 N2N 一致）。
6. **AgenticIR 审计（2026-12-08）**：adapted（JPEG-CAR→noise50，SR 排除）31.812 / 0.7900 / 0.4433（+1.178 vs M_blind，25/40）；但纯 SwinIR noise50 **33.663**（JPEG-CAR 步骤 **−1.85 dB**），noise25 31.199；原工具集 SIDD-trained Restormer **39.929 / 0.9250 / 0.2957**（**+9.295 [+8.367,+10.216]**，40/40 场景；in-domain，不可与 zero-shot 基线混排）。adapted 行不是原 AgenticIR 上限，详见 3.6。

## 6. 复现命令

```bash
cd /data/zyli/projects/autoresearch

# 1) N2N zero-shot（gauss5-50）+ MambaIRv2（7 卡，GPU0 留给 DIP 校准）
bash rebuttal_runs/scripts/run_sidd_quick.sh

# 2) DIP：先校准 5 对 support（GPU0），再 7 卡全量
python rebuttal_runs/scripts/sidd_extra_restore.py --method dip --calibrate-only \
  --support-dir datasets/E4/sidd/support \
  --calib-file rebuttal_runs/E4/sidd/extra_calib/dip_steps.json --gpu-id 0
bash rebuttal_runs/scripts/run_sidd_dip.sh

# 3) N2N-ft：5 对 support degraded 块自监督微调
/home/zyli/anaconda3/envs/dfpir/bin/python rebuttal_runs/scripts/finetune_n2n_sidd.py \
  --support-dir datasets/E4/sidd/support \
  --out-dir rebuttal_runs/E4/sidd/extra_ckpts/n2n_ft --gpu-id 0

# 4) DFPIR-ft：1.5 GPU-h，DIV2K + Skill 预测 YCrCb:1
CUDA_VISIBLE_DEVICES=7 /home/zyli/anaconda3/envs/dfpir/bin/python \
  rebuttal_runs/scripts/train_dfpir_budget.py --scenario sidd \
  --params rebuttal_runs/E4/sidd/skill/predicted_params.json \
  --support-dir datasets/E4/sidd/support --budget-seconds 5400 \
  --out-dir rebuttal_runs/E4/sidd/dfpir_ft

# 5) 打分到 full_eval_1280_extra/，并汇总
bash rebuttal_runs/scripts/run_sidd_score.sh
python rebuttal_runs/scripts/aggregate_e4_sidd_full1280.py
```

- 环境：N2N/N2N-ft 用 `dfpir` 环境（`n2n` 环境 numpy/torch 不兼容）；MambaIRv2 用 `mambair`；DIP 用 `doubledip`；评分/DFPIR-ft 用 `dfpir`。
- 逐图行格式：`{"controller", "scenario", "dataset", "image_id", "psnr_rgb", "ssim_rgb", "lpips_vgg"}`；N2N/N2N-ft/DIP/MambaIR 的恢复图为 8-bit PNG，PNG 往返量化误差 ≤0.001 dB。

## 7. 披露与限制

1. **support/test 重叠**：5 个 support 块包含在 full 1,280 中（0.39%）；`no_overlap1275` 与 full 差异 ≤0.024 dB。
2. **N2N checkpoint**：主表用论文协议的官方 gauss5-50；**不使用 σ25 专用 checkpoint**。σ25（31.343）仅作敏感性，位于 `full_eval_1280_sensitivity/`，不进入主表/结论。
3. **X-Restormer**：官方仅发布 σ50（`denoise_300k.pth`），无 σ15/25；σ50 相对 SIDD 中位 σ≈16.5 偏高，因此当前 31.954 不被高估。
4. **MambaIR-V2**：官方 v2 仅 ColorDN-15（level25/50 为 v1）；ColorDN-15 已与 SIDD 噪声匹配。
5. **DIP**：逐块优化（transductive），迭代数在 5 对 support 上用 GT 校准；这是 DIP 的标准用法。
6. **N2N-ft**：自监督于 5 对 support degraded 块，不使用 clean GT；final model，无 test 反馈。
7. **DFPIR-ft**：DIV2K + 预测 `YCrCb:1`，1.5 GPU-h；support PSNR 选点（best = T1/3）；不使用 SIDD GT 做梯度；T2/3 与 last 更差。
8. **DFPIR official 5D**：CLIP σ=25 官方接口；随机 text 的 23.291 属非官方协议，不能混用。
9. **未运行**：FAPE-IR（无本地权重）；JarvisIR/ProWess/IRAgent（无本地代码/权重）。
10. **指标口径**：全部为 RGB joint-MSE PSNR；不报告 YCbCr PSNR。旧的 1,120 块（35 场景）为 scene-disjoint sensitivity，主表以 1,280 为准。
