# AutoIR DC CLR 与 RS 补充实验包

两组实验：实验一重放 `blind_0014` 的 DC 候选验证，检验 CLR 修订是否让模拟退化分布接近 GT；实验二用 3 任务 × 3 架构 × 3 种子的受控矩阵检验模块效应，并回放实际 RS 选择器。所有新增产物位于本目录，历史结果保留原路径。

## 版本与口径

- 源码版本：`59d98e9`（实验二冻结时的 dev）；实验一事件/状态读取自 exp41 原始 `reflection.json`。
- 实验一（历史案例）：`run_id=exp41`，与 DS-1017 数字分开呈现。
- 实验二：`protocol.json`、`task_design.json`、`exp2/manifests/*` 冻结；27 次训练使用固定 2 epoch、lr 5e-4、batch 16、seed 42/43/44、最后一步 checkpoint。
- 测试 LQ：实验二同一任务/数据集/图像 ID 的 LQ 哈希跨架构、种子一致（`exp2/manifests/test_lq_manifest.json`）；实验一 GT LQ 由同一模拟器确定性重建，原 challenge 图逐像素校验 max diff = 0（`exp1/replay_checks.json`）。
- 指标：PSNR RGB、SSIM 11×11 Gaussian σ1.5；实验一另含 VGG-LPIPS 以外的主轴特征与 MMD²。

## 实验一：blind_0014 候选重放

- 事件：42 次验证（R0 24、R1 4、R2 14），去重后 38 条管线；R3/R4 DC 未变（checkpoint 与 R2 逐字节一致）。
- 三个保留状态：R0 `blur_glass:1+compression_jpeg:1`、R1 `brightness_brighten_shfit_HSV:3+blur_glass:1+compression_jpeg:2`、R2 `brightness_brighten_shfit_HSV:3+compression_jpeg:2`（= GT）。
- 留出集：DIV2K valid 86 + LSDIR val 250（排除 support 与 0801–0810 校准图）；随机 glass/motion 用 3 个固定重放种子，逐图取均值；MMD² 用标准化 RBF、图像等权、bootstrap B=1000。
- 结果（MMD²，95% CI）：

| 状态 | MMD² | CI |
|---|---|---|
| R0 | 1.226 | [1.183, 1.274] |
| R1 | 0.522 | [0.479, 0.567] |
| R2 | 0.000002 | [~0, ~0] |

Δ(R1−R0) = −0.704 [−0.737, −0.672]；Δ(R2−R1) = −0.522 [−0.567, −0.479]。CLR 每次修订都把模拟分布显著拉近 GT。

交付：`exp1/candidate_events.jsonl`、`dc_state_updates.jsonl`、`replay_manifest.json`、`gt_features.jsonl`、`features_long.jsonl`、`mmd_timeline.csv`、`mmd_summary.json`、`protocol_exp1.json`；图见 `figures/A1–A5`（A5 为病例裁剪面板，跨场景轨迹部分尚未重放，索引中已注明）。

## 实验二：受控矩阵与 RS 回放

- 任务：T1 `contrast_strengthen_stretch:4 → compression_jpeg:2`；T2 `blur_motion:3 → compression_jpeg:2`；T3 `compression_jpeg:2`。support 为 DIV2K-train 5 图（0024/0044/0584/0608/0699），测试为 DIV2K valid 100 + LSDIR val 250。
- 架构：A0 Swin+SG 0.4218M；A1 +GCM 0.4475M；A2 OCAB(embed30/ws16)+SG 0.4669M。参数量与开关由 checkpoint 严格加载核验。
- 主结果（配对 ΔPSNR vs A0，均值/CI，见 `exp2/summary.md`）：

| 任务 | GCM ΔPSNR | OCAB ΔPSNR |
|---|---|---|
| T1 Contrast+JPEG (DIV2K) | +1.53 [1.02, 2.13]（仅 1/3 seed 有效） | −0.32 [−0.48, −0.13] |
| T2 Motion+JPEG (DIV2K) | +1.23 [1.05, 1.39] | +0.36 [0.27, 0.46] |
| T3 JPEG only (DIV2K) | 失效（3/3 GCM seed NaN） | +0.90 [0.82, 0.98] |

LSDIR 方向一致（+0.49/−0.18、+0.97/+0.40、失效/+0.90）。
- **GCM 稳定性**：9 个 GCM run 中 5 个 checkpoint 权重全 NaN（T1 2 个、T3 3 个），另有 T3 1 个权重有限但推理 NaN；已在 B1/B2 中标灰 `fail` 并从均值中排除（`exp2/summary.md` 列出 run 名单）。这是固定协议下的真实结果，不是评测口径问题。
- RS 回放：真实 support 诊断下 T1→GCM、T2（motion 误判为 gaussian）→默认 Swin、T3→默认；输入替换干预下 contrast+JPEG→GCM、motion+JPEG→OCAB、JPEG-only→默认（`exp2/selector_replay.json`；实现为冻结 `rs_for` 规则，非 LLM-agent 重放，已披露）。

交付：`exp2/protocol.json`、`task_design.json`、`params/`、`support/`、`test_lq/`、`manifests/`、`tasks.psv`、`test_metrics/`（逐图 350 行/run）、`summary.json/md`、`matrix.csv`、`selector_replay.json`；图见 `figures/B1/B2/B1_seed_points/B2_selector_intervention`。

## 复现命令

```bash
# 实验二冻结与数据（锁定 python3.10 环境，保证 LQ 与 canonical 一致）
/data/zyli/venv310/bin/python3 rebuttal_runs/scripts/build_dcclrrs_exp2.py
# 训练队列
bash scripts/exp_launcher.sh start rebuttal_runs/DC_CLR_RS_VIS/exp2/tasks.psv 0,1,2,3,4,5,6,7
# 评测、聚合、选择器回放、出图
.venv/bin/python3 rebuttal_runs/scripts/eval_dcclrrs_exp2.py --gpu-id 0 --num-gpus 8
.venv/bin/python3 rebuttal_runs/scripts/aggregate_dcclrrs_exp2.py
.venv/bin/python3 rebuttal_runs/scripts/replay_dcclrrs_exp2_selector.py
/data/zyli/venv310/bin/python3 rebuttal_runs/scripts/plot_dcclrrs_exp2.py

# 实验一
.venv/bin/python3 rebuttal_runs/scripts/build_dcclrrs_exp1_freeze.py
.venv/bin/python3 rebuttal_runs/scripts/replay_dcclrrs_exp1.py --workers 10 --stage all
.venv/bin/python3 rebuttal_runs/scripts/analyze_dcclrrs_exp1_mmd.py
/data/zyli/venv310/bin/python3 rebuttal_runs/scripts/plot_dcclrrs_exp1.py
```

## 验收检查

- 实验一：42 事件/38 唯一管线、5 个 DC 状态；R3/R4 checkpoint 与 R2 SHA 相同；GT 模拟器对原 challenge 图 max diff 0；R2 候选 LQ 与 GT 在 336 张留出图上逐图哈希一致（`replay_checks.json`）。
- 实验二：27 个最后一步 checkpoint；同一任务行 LQ 哈希跨架构/种子一致（manifest）；GCM 失效 run 与有效 seed 数在 `summary.json` 可追溯；B1/B2 的 Δ 与 `matrix.csv` 一一对应。
- 缺失项：实验一 A5 跨场景轨迹（需 DS-1017 场景重放）；GCM 稳定性对照（可选，grad-clip 重训 9 格）未执行。

## 成本与环境

- 实验二训练：27 次 × 约 1.4–2.0 GPU-h（Swin/GCM 与 OCAB），8 卡约 6.5 h 墙钟；评测 27 run × 350 图，8 卡约 20 min。实验一重放为纯 CPU，10 进程约 20 min。
- 锁定环境：`/data/zyli/venv310`（numpy 2.2.6 / skimage 0.25.2 / cv2 4.13.0 / numba 0.65.1 / torch 2.9.1），用于 LQ 生成；训练与评测使用项目 `.venv`。
