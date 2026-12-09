# ICML AutoIR 数据问责与服务器核查任务

本任务要求从原始实验记录重建投稿数据，并为每个冲突指定核查责任、修复动作和验收证据。稿件基准为 `_ICML_27__AutoIR (1).pdf`，共 20 页，SHA-256 为 `443CB4D72D831180D2C4EB20B1185A1B18557E939BBE82B5F3304524D903D3D0`。以下页码为 PDF 物理页码。数据基准为 `xiaom233/autoresearch` 的 `dev` 提交 `4d8e3f8f9cbeeb9b104d74a8132af35b473be62a`。在服务器另建 `rebuttal_runs/ICML_DATA_AUDIT/` 存放核查产物，使用只读历史输入和有版本的评估输出。

本轮已读全部 20 页并核对实验表格。主表和现行 Full 消融行可从逐图记录复算，但指向不同支持集。RS 行混用了反思前后 checkpoint，正文也继续引用旧消融数值。服务器必须先消除这些冲突，再决定补跑范围。本文中的“逐图复算”指对已保存的 PSNR、SSIM、LPIPS 日志重新匹配与聚合。还需由服务器读取原图、模型权重和评估程序进行独立像素复评。

## 发布硬条件

主表 AutoIR、消融表 Full 和鲁棒性重复试验必须能追溯到 **同一个主运行**。提交时建议将 E6-B setA Full 设为该运行，因为它已经是消融、轮次、复杂度和链识别组的来源，而且使用训练集支持图。下列检查是发布门槛。

1. **主表与消融表逐格相同。** 表 2 AutoIR 的 DIV2K/LSDIR 六项指标和表 3 Full 必须从同一 `canonical_run_id` 生成。逐场景选中的 checkpoint、support、测试图、LQ/HQ、评价实现、失败处理和精确聚合结果都必须相同。不得只替换打印值。现有 setA Full 的记录级候选为 `27.633 / 0.7711 / 0.3793` 与 `25.177 / 0.7153 / 0.3738`，最终采用独立复评并由作者确认的值。
2. **鲁棒性逐次结果能复现主表。** 在鲁棒性表正文或紧邻的补充明细中标出 `main run`，单列它在完整主协议上的同一批精确指标。对相同评估范围，这一行必须回算并逐项等于表 2 AutoIR 和表 3 Full。鲁棒性三次运行的均值和 SD 作为单独的派生统计。若仅有 13 个同 LQ 场景，另报主运行在相同 13 场景上的数值，提供到完整 24 场景的桥接表。失败同样写入分母和状态。主要工作项是将新增运行和主运行统一在完整固定测试集上复评。
3. **重复对象和主运行一致。** 若锚定 setA，现有 setA/B/C 是更换支持集的扩展，且须披露 setC 的 R1 策略差异。固定支持集的 E6-A 使用不同支持来源和固定 Swin+SG，只能作为单列的历史设置。若稿件将固定支持实验称为主结果的独立重复，则须用 setA 的同一五对 support、同一 RS/CLR 策略和统一 LQ 另外运行两次，并将原 setA 主运行纳入三次统计。若决定保留 E6-A 为主运行，则需按 E6-A 口径重建 Full 消融、后续方法表与对应重复关系。

输出 `cross_table_consistency.json`，为同一运行逐场景列出三个出处、哈希、分母、精确数和显示值。自动生成稿件时，主表与消融 Full 有任一字段不一致，或鲁棒性无法回算主运行，生成程序应退出并列出差异。

## 1. 已确认的问题和优先级

| 编号 | PDF 位置 | 查到的问题 | 负责核查的工作项 |
|---|---|---|---|
| P0-01 | p.6–8 表 2–6、12 | 表 2 的 AutoIR 是 E6-A rep1，表 3 的 Full、表 4 和表 5 是 E6-B setA。表 6 与表 12 的 Full 也使用 setA 的链。相同方法名和固定 LQ 无法说明是同一次开发运行。 | 冻结主协议，建立跨表 run / checkpoint 映射 |
| P0-02 | p.6–7 表 3 与 §4.3 | 正文引用旧消融。当前表中标为无 CLR 的 `(e)` 混入了 `blind_0020` 的 R1 checkpoint。 | 恢复全 R0 的 RS 对照，重算模块差分及 CLR 差分 |
| P0-03 | p.7–8 表 5 与复杂度段落 | `30.70 → 19.52`、`28.44 → 17.89` 来自与现表不同的口径。现表还需要与主表统一支持集协议，或清楚标明使用不同协议。 | 由逐图记录生成分层表和正文引用 |
| P0-04 | p.6 表 2 与 §4.2 | 合成基线存在旧 SSIM 实现和 DFPIR 随机文本输入问题。SIDD 主列包含支持样本，AgenticIR 的 `†` 暂无对应训练证据。 | 基线逐模型重建和 SIDD 数据切分核验 |
| P0-05 | p.8 表 9 | 数值可复算，但 PDF 丢了 NED、PSNR 的分母和 SD 定义。新增运行与历史运行的部分测试 LQ 哈希不一致。setC 有一次训练失败并使用了不同的 R1 配置策略。 | 严格同 LQ 复评及鲁棒性定义披露 |
| P0-06 | p.5、13–15 §4.1、表 11 和 13 | §4.1 声称 10 个全局算子、合计 20 个。表 11 与生成器列出 18 个全局具体函数、合计 28 个。 | 区分算子家族、实际函数、可调用库和 benchmark 采样集合 |
| P1-01 | p.7、15–16、19 表 4 与 CLR 规则 | 场景触发反思、候选变化、实际重训、最终保留混用。三训练轮上限与“三次反思”存在歧义。 | 从决策日志重建逐场景轮次和停止原因 |
| P1-02 | p.8、12 表 7、10 | 三组 CASE 数字一致，但与表 3 使用的 Swin 对照不同。个案是选取的成功案例。 | 核验每例单变量控制，给出可追溯图像及 checkpoint |
| P1-03 | p.8 表 8 与 OOD 段落 | `Out-of-library detected` 容易被理解成已测 OOD 检测率。Rain100H 诊断目前可追到实验报告，提交中未找到它的原始 AutoIR 预测 JSON。 | 回收原始诊断和评估 manifest |
| P1-04 | p.5–6、15–20 模型、成本、规则计数 | 现有材料没有证明部署效率的数字与新主表使用相同模型集合。`26.9/54`、`3,840`、`723+`、`267+`、`400+` 的分母、去重和版本有待回收。 | 建立部署与开发成本台账、规则和校准来源台账 |
| P1-05 | p.3、7、18–20 图 2–4 与实际实现 | 定性资产、示意数值以及工具配置未与投稿 checkpoint 一起登记。 | 为图和方法陈述建立证据映射 |
| P1-06 | p.8、14 表 6 和 12 | NED、ordered exact、type F1、operator+severity F1 和条件 MAE 的分母不同。 | 同一链清单复算和确认历史 Qwen 预测版本 |

## 2. 数字复算和具体任务

### P0-01 主结果和支持集

- **表 2 E6-A rep1**。DIV2K `28.0302108 / 0.7814232 / 0.3715868`，LSDIR `25.5537900 / 0.7258370 / 0.3666180`，对应稿件 `28.030 / 25.554`。这是一次固定支持集运行。核查 e6a support manifest 与 DIV2K 测试原图的实际重叠数，区分完全同一 LQ–HQ pair、仅原图相同、与校准原图相同。固定支持对包含 DIV2K validation 来源，现稿未披露排除规则。
- **表 3(f)、4、5 E6-B setA**。DIV2K `27.6325302 / 0.7711447 / 0.3793056`，LSDIR `25.1767881 / 0.7152829 / 0.3738223`，对应 `27.633 / 25.177`。每个 run 有 8,400 个有效逐图键。两组按 `(scenario_id, dataset, image_id)` 对齐后的 8,400 个测试 LQ 哈希一致。因此这两个均值差异应从支持集、模型选择和实际 RS 配置核查，不能归为测试 LQ 差异。
- **不要混用重复均值**。E6-A rep1/rep2 的记录级复评均值约 `27.654 / 25.241`。它既不是表 2 的单次值，也不是表 9 的三次、13 场景配对值。旧 `24.34 / 22.37`、`24.968 / 22.956` 仅在追溯历史协议时引用。
- **关闭条件**。按发布硬条件冻结一套主协议，将表 2 AutoIR、表 3 Full 及鲁棒性主运行对齐。复杂度分层从该主运行生成。不同协议的历史结果只能以明示对照单列。报全量和去支持重叠的敏感性结果。对于校准碰撞，另给排除口径。附上每个场景的支持原图 ID、哈希、评估 split 和实际模型配置。

证据路径 `rebuttal_runs/ds1017_lpips/{E6A_final,E6B_final}/`，`rebuttal_runs/E6A_full24/selection_final.jsonl`，`rebuttal_runs/E6B_full24/selection_final.jsonl`，`benchmark_results/paper_ds1017/{main_comparison,ablation_current,degradation_rep1}.csv`。既有 `DS1017_AUDIT/audit.json` 的 359 项记录检查不覆盖当前 PDF 的跨协议引用问题。

### P0-02 消融表正文和 RS 行

表 3 前四行与原 R0 消融汇总相符。正文旧值包括 `DC*=20.86`、DC `+1.82/+1.56`、RS `+0.34/+0.37` 和 CLR `+1.32/+1.11 dB`。它们不能用来解释当前表。现表 `(c)→(d)` 的 PSNR 增益是 `+3.348/+2.816 dB`。现表直接相减的 `(d)→(e)` 约 `+0.040/+0.126`，`(e)→(f)` 约 `+0.433/+0.381`，但 `(e)` 本身含有 R1。

| 对照版本 | DIV2K PSNR / SSIM / LPIPS | LSDIR PSNR / SSIM / LPIPS | 证据含义 |
|---|---|---|---|
| `(d)` 原 R0 DC 裸 Swin | 27.160 / 0.7578 / 0.3879 | 24.670 / 0.7015 / 0.3827 | 纯 RS 比较的公共 R0 DC 起点 |
| `(e)` 原完整 R0 DC+RS | 26.971 / 0.7556 / 0.3869 | 24.550 / 0.7008 / 0.3815 | 24 个场景均从 R0 出发，表 4 的 1-Round 就使用这行 |
| PDF `(e)` 的混合值 | 27.200 / 0.7640 / 0.3846 | 24.796 / 0.7073 / 0.3798 | 原 E 的 23 个场景，加 `blind_0020` 的 Full R1 ColorPre+SG checkpoint，属于敏感性分析 |
| `(f)` setA Full | 27.633 / 0.7711 / 0.3793 | 25.177 / 0.7153 / 0.3738 | 按 support PSNR 选模的闭环结果 |

- 对干净的 R0 比较，裸 Swin 到完整 RS 的平均 PSNR 为 `−0.190/−0.120 dB`，配对场景 bootstrap 95% CI 分别为 `[-0.5222,+0.1079]`、`[-0.3830,+0.1268]`。从 Swin+SG 到额外场景模块，均值 `+0.039/−0.020 dB`，其中 21/24 场景沿用相同配置。GCM 个案 `+1.815/+1.419 dB`，ColorPre 个案 `−1.157/−2.133 dB`。个案说明效果依场景而异，RS 平均正收益尚未建立。
- 对原 R0 E 至 Full F，CLR 的平均 PSNR 增益为 `+0.662/+0.626 dB`，其中图像级记录相符的主要变化在 `blind_0001`、`blind_0020`、`blind_0018`。保留场景级差分，不把三个变化场景的平均当成 24 场景均值。SSIM 和 LPIPS 也从同一复评 pass 生成。
- **关闭条件**。把原 R0 `(e)` 恢复为消融主行或由服务器在同协议下完整复评。给 `(d)/(e)` 的训练 DC 哈希、support、训练策略、架构差异和 test LQ 哈希，并从同一 manifest 生成正文。将 `blind_0020` R1 敏感性行另列。若同时用 `D_sg→E` 评估额外模块，明确它和 `D0→E` 的区别并附每个模块的实际启用清单。

证据路径 `rebuttal_runs/DS1017_REPAIR/P2_ablation/{P2_swin_summary_originalR0DC.csv,P2_swin_scenarios_originalR0DC.csv,P2_swin_differences_originalR0DC.csv,P2_rsfix0020_summary.csv}` 和同目录 `selection/`。定位 `selection_D0_swin_originalR0DC.jsonl`、`selection_E_dc_rs.jsonl`、`selection_F_full.jsonl`。远端另一版 `D0=27.293/24.795` 也替换了 `blind_0020`，不要误读为原 R0 裸 Swin。

### P0-03 复杂度分组与正文

| 数据来源 | DIV2K 1/2/3 层 PSNR | LSDIR 1/2/3 层 PSNR | 1 至 3 层下降 |
|---|---|---|---|
| PDF 表 5，E6-B setA | 34.666 / 26.800 / 21.431（精确值 `21.4314608`） | 31.941 / 24.188 / 19.401 | 13.234 / 12.540 dB |
| 表 2 对应 E6-A rep1 | 34.439 / 27.756 / 21.896 | 31.683 / 25.167 / 19.812 | 12.543 / 11.871 dB |

PDF 的 `21.432` 与逐图精确平均相差末位，和先取四位小数 `21.4315` 再舍入到三位相符。应从原始值一次舍入。PDF 正文 `11.18/10.55` 与表 5 不符。按 setA 复算，最大的相邻组落差出现在从 1 层到 2 层，这是不同场景组之间的比较，单靠它无法隔离“增加一步退化”的因果效应。

**关闭条件**。从发布主协议的逐图表按 GT 链长度分组，保证每组 8 个场景，组均值按场景等权后复原主表各指标。同步更新正文数值和限制。报告每组的场景列表与精确值，LaTeX 只在展示时舍入。

### P0-04 基线、SIDD 和部署效率

- **合成 SSIM**。PDF 的多条基线使用历史简化实现。`P1_consistency/baseline_ssim_audit.csv` 例如记录 X-Restormer 从 `0.6261/0.5680` 到标准 11×11 的 `0.8726/0.8573`，而 AutoIR 最新行是标准实现。审计表里的替换值也不能直接粘贴，因为还要绑定同一 LQ、对应 checkpoint 和评估输入。当前“所有指标最优”的陈述要等全表同口径后再判定。
- **DFPIR 合成列**。PDF 的 `17.77/16.10` 对应历史随机文本向量，SIDD 的 `26.42` 对应官方权重加 Gaussian σ=25 官方 CLIP 输入。P1 官方接口在 24 场景另有 `19.2906/18.2125`，用了 14 个 denoise25、8 个 deblur 和 2 个 lowlight prompt；需核验任务 prompt 用了什么信息。如按 GT 指派，应标明额外任务信息。用同一 LQ 和冻结 prompt 协议做全三指标比较。
- **其他合成基线**。核对 AirNet、PromptIR、R2R、DCPT、DATPRL-IR 5-task、N2N、X-Restormer、MambaIR-V2、DIP、AgenticIR 的 release checkpoint、预训练任务、support 访问和 test-time adaptation。DIP/Double-DIP 名称、AgenticIR 实际执行工具、裁边和瓦块尤其要落到脚本及 checkpoint。重算高亮和 `+7.05/+6.12 dB` 最强基线差距。标签“tiny/superior/most efficient”以核验后的同指标排序为准。
- **SIDD 分母**。PDF 的 AutoIR `30.59/0.6743/0.4512` 复现 E4 R0-only 的官方 validation 1,280 块，其中包括 5 个 support 块，合计来自 40 个场景。排除这 5 块得 1,275 块 `30.58517/0.674346/0.451307`。排除这 5 个 support 场景得 1,120 块 `30.532761/0.670489/0.451303`。建议用 1,120 场景独立切分重排整列，另报两种敏感性。`30.53` 对项目盲模型约 `+0.03 dB`，已有场景配对 bootstrap 95% CI `[-0.69,0.71]`。同估计退化微调的项目版本 DFPIR-ft 为 `31.84 dB`，与官方 DFPIR `26.47` 是不同协议；比较不得混称。SIDD 的历史 E4 R0-only 结果也要与 DS-1017 合成闭环标记区分。
- **AgenticIR SIDD `†`**。`31.812/0.789969/0.443338` 对应适配版计划，使用一张支持图、Qwen3-VL-Plus 和固定 SwinIR JPEG/去噪工具。独立的 SIDD 训练 Restormer 参考约 `39.929/0.9250/0.2957`。稿件把 `†` 定义为 SIDD-trained，需要以实际权重训练来源核对并修正，不能从同目录出现 Restormer 推断该行。PromptIR 源记录 `24.324906` 按两位直接舍入为 `24.32`，稿件 `24.33` 需确认生成链。
- **部署效率**。PDF 报 `0.42M/111G/98.3 ms`，未找到与新主表 24 个选中 checkpoint 一一对应的实测台账。恢复单模型或场景聚合的口径，逐一记录 Params/MACs/GPU/精度/输入分辨率/batch/warmup/同步计时/重复次数。核对 DIP `0.57M` 的模型身份和历史列错位。部署单次推理和按场景开发的诊断、训练、反思成本分别报告。

**关闭条件**。复用可核验的预测图并重新算像素指标，缺图的模型以权重重推理。所有主表方法对同一固定 LQ 测试版本，保存统一的 `metric_version`、逐图输入哈希和精确统计。源指标确实不同的公开数字只能单列并注明出处和用途。SIDD 各方法逐图分割一致，明确报告 support 用途和梯度训练数据。

证据路径 `rebuttal_runs/DS1017_REPAIR/{P1_consistency,P1_DFPIR_official}/`，`benchmark_results/paper_ds1017/dfpir_official_clip.csv`，`rebuttal_runs/E4/sidd/{full_eval_1280_summary.json,test_all_manifest.json,agenticir_sidd/protocol.json}`，`rebuttal_plan/13_end_to_end_cost_and_timing.md`。

### P0-05 鲁棒性主张和一致输入复评

- 表 9 的 `20.83 ±2.50/24.40 ±2.93` 是三次运行的平均 NED 及样本 SD，分别基于 24/23 场景。PSNR 的 `27.52 ±0.36 / 24.94 ±0.29` 和 `27.41 ±0.46 / 24.81 ±0.51` 是 **13 个严格匹配场景** 上三次场景宏平均分的均值和样本 SD。它们既不是 24/23 场景的整体成绩，也不是先计算场景内 SD 再平均。PDF 表注只有 `AutoIR robustness`，需要恢复分母和定义。
- 本地核查读取 50,050 条有效逐图记录，按 `(scenario,dataset,image_id)` 匹配。历史规范复评 rep1/rep2 的 LQ 哈希一致，setA/setB 也一致。rep3 对两次历史复评有 3,055 个不同哈希，涉及 11 场景；setC 对 A/B 有 2,705 个，涉及 10 场景。哈希差异首先证明文件不同，服务器还需确认是否有无损编码差异或真实像素/随机实现变化。原 `aggregate_robustness.py` 对单次运行聚合所有图像哈希后做 `len>1`，会把不同图像也判成不一致，必须改成同图跨 run 比较。
- setC 的 `blind_0018` GCM R0 训练失败且 R1 为 `NO_CHANGE`，没有可用 checkpoint。setC 在 R1 沿用初始架构，setA/B 会重新调用策略；因此观察值同时包含支持集变化与执行协议差异。失败率与共同场景结果并报。固定支持与重采样的来源分别为 validation 和 train，勿把差异当成单独的 resampling 因果效应。13 场景极差最大仍为固定组 `13.04/10.85 dB`、不同支持组 `8.83/9.05 dB`。
- **关闭条件**。先核对原 checkpoint 和统一的按图 LQ。将 rep3、setC 重新推理到历史规范那套已物化测试对上，补充原组作回归校验。若历史测试对不可恢复，重建一套生效的固定测试对并将六组统一重评，明确新版本。保留当前 13 场景复算作为敏感性。若希望隔离 support sampling 的影响，在统一 R1 策略下补对照，不用后验最优 run 替换失败。

证据路径 `rebuttal_runs/DS1017_ROBUSTNESS/{README.md,selection_E6A_rep3.jsonl,selection_E6B_setC.jsonl,test_metrics_*}`、`rebuttal_runs/scripts/aggregate_robustness.py` 和 `rebuttal_runs/E6B_full24/challenges/blind_0018_setC/{r0_result,r1_decision}.json`。

### P0-06 和 P1-06 退化空间与 DC 指标

- 表 11 中 `4 blur + 5 noise + 1 JPEG + 18 global = 28` 个具体函数，与已核的 `blind_challenge.py` 列举一致，其中全局是 brightness 8、contrast 4、saturation 4、quantization 2。正文 `4+5+1+10=20` 可作为粗分组的候选解释，但目前缺少 20→28 的明确映射。服务器须输出实际运行版 `DEG_CATEGORIES`、DC 可调用 registry、coarse `DC*` 的九类定义、具体函数到 subtype/family 的映射，并从执行时版本生成表 11 的全部 severity 数值。核对 JPEG、Poisson、YCrCb 与强度定义、算子命名和 24 条有序 GT，注明任何只存在于诊断库的函数。
- Table 13 共 24 个场景、48 个算子位置，目标按 8/8/8 分层。须逐条核对原始 GT 配置、实际合成日志/哈希、表中的顺序及其与 calibration 的交集。运行中的 Agent 目录与离线 GT 评估目录分离，核查真实工具可读权限、日志反馈来源、选模规则是否只使用 support。
- 表 6 的 NED 和 Exact 与当前链级汇总相符，Full `24.31%/13/24`，R0 `31.25%/12/24`。表 12 的 Full **类型**匹配为 `38/42` precision、`38/48` recall、F1 `84.44%`，条件 severity MAE `4/38≈0.105`。同一批 Full 的**类型+强度** micro-F1 为 `75.56%`，完整有序链 exact 是 `54.17%`。三者衡量的错误不同，避免把旧“类型准确率”“severity accuracy”混指。这组表的 Qwen 继承历史预测，核对 §4.1、AI use 声明、checkpoint 与 Qwen 显示名及真实 API ID 的对应关系。
- **关闭条件**。从每个场景的原始有序预测、训练所用管线和 GT 再算 NED、exact、type/joint 的 TP/FP/FN、匹配内 MAE，必要时保留未匹配条件。生成逐场景 trace、全部分母与版本。`Full` 预测绑定最终选中 checkpoint，历史 Qwen 单列实际模型来源，排除后验最优管线。表 6 与表 12 引自同一链清单。

证据路径 `blind_challenge.py`、`x_distortion/`、`benchmark_results/blind_id_detail_ds1017.csv`、P2 selection manifests、E6-B setA selection。远程可以从 `rebuttal_runs/DS1017_AUDIT/` 的相应记录开始追溯。

### P1-01 反思轮数和训练选择

表 4 的数字与 P3 日志一致。1-Round 是 R0 初训 `26.971`，Max-2 包含 R1 `27.633`，Max-3 含 R2 的最新模型 `27.588`，support-best 仍 `27.633`。R1 的 `23/24` 是触发数，真正调整并重训仅 **3** 场景。R2 的 `2/24` 触发，仅 **1** 场景重训。`blind_0020` 的 R2 support `18.25` 低于 R1 `20.07`，因此 best ~ latest 的差别由实际选择解释。R3/R4 零触发是日志范围内的后续机会，不能解读为五个预算全部重新训练。统一“3 个总训练轮（R0/R1/R2，上限）”和“至多 2 次训练后反思”的术语，并根据具体运行证明实际算法阈值和可继续机会。

**关闭条件**。将每场景 `eligible → triggered → revised → trained → retained` 输出长表。对照最大训练轮数、最大候选数、`NO_CHANGE`、NaN、`rollback`、同分 tie-break 及版本化指令。明确“按真实 support PSNR 选择”与“在当前合成管线上的验证 PSNR 选择”各自用于哪个阶段，回填附录 C.3/C.7/C.8，并用原日志证明没有 test PSNR 决策或选择。

证据路径 `rebuttal_runs/DS1017_REPAIR/P3_rounds/{P3_table.md,round_trace.jsonl,rounds_summary.csv}`。

### P1-02 和 P1-05 个案、定性资产和模块机制

- 表 7 和表 10 的 PSNR 一致。DC 例为 `blind_0005`，报告 `26.10→44.19`、`24.88→40.84`，两端是 Swin+SG 的 C/D。它不等同于表 3 的裸 Swin C0/D0。RS `blind_0018` 同一估计退化链下是 D_sg→E，`17.25→19.07`、`17.27→18.69`，真实 GT 含弱 impulse，个案估计链并不相同。CLR `blind_0001` 是 E R0→F R1，`20.29→30.43`、`19.00→28.26`，support `20.63→30.82` 是独立字段。分别核验三例的 LOG、实际生效模块、随机流和训练步数。公开选择准则为展示大幅收益的个案，不能代替整体消融。
- 若引用新补的模块交叉实验，Exp2 中 `contrast+JPEG` 的 GCM 仅 1/3 种子可用，JPEG only 的 GCM 0/3，motion+JPEG 中 GCM 优于 OCAB。OCAB 相对基础架构的效果会随任务改变，但当前 GCM/OCAB 排名未反转。选择器回放使用编码后的 `rule_controller.rs_for`，并未复跑原 LLM Agent。失败需保留，不能把幸存种子的 CI 当成跨训练种子的稳定性证明。Exp1 规模仅按真实场景覆盖作结论，不能把候选验证次数或一例 MMD 轨迹当全 24 场景单调收敛。
- **关闭条件**。图 3/4 每列每个裁剪保存 `scenario/image_id/LQ hash/预测文件与 checkpoint/裁剪坐标/显示变换/是否依结果挑图`，核对相同尺寸、色彩空间、缩放核与输入。图 2 的 `21.32 dB`、`−10` 等数值若是流程示意就明示，若来自实验则绑定候选事件。表 1 所有配置项检查其列定义和实际运行协议，核查所引用 AgenticIR 是否进行任务专用权重更新、是否需要与 IKC 概念演示分开。

证据路径 `rebuttal_runs/DS1017_REPAIR/P2_ablation/selection/`、`rebuttal_runs/DC_CLR_RS_VIS/{exp1,exp2}/`。Exp2 用 `summary.md`、`selector_replay.json` 和逐图记录核查。

### P1-03 OOD 判定范围

SIDD 是真实噪声分布偏移，实际 R0 诊断为高层可归入库内噪声、低置信具体链 `noise_gaussian_YCrCb:1`，可训练 specialist。UHDM 是真实摩尔纹，5 对 support 后返回 `POOR` 和空链，495 是扣除 support 后的恢复评估对数。Rain100H 是合成重雨，95 是扣除 support 后的对数，其空链判定目前来自 `rain/README.md`。每个数据集只用一组五对 support 的诊断，不能把 495/95 当成独立 OOD 检测试验次数。稿件宜写“abstained on the observed support set”，并区分可训练和库外 abstain；输入恒等 PSNR 是参考，空链没有训练后 specialist。

**关闭条件**。追回 `predicted_params`、`reflection`、实际诊断时间、版本、算子库哈希、支持图清单和测试排除集合。SIDD 的 noise-only 假设不得宣称逐项识别了真实噪声机制；UHDM/Rain100H 的 abstention 不扩展为已校准检测器。若想报告检测准确率，需要预登记多组独立库内/库外支持、盲阈值并提供错误率分母。原始 Rain100H 诊断找不到时保留“报告记录”标记或重新独立采样复现，不能生成伪历史日志。

证据路径 `rebuttal_runs/E4/{EXECUTION_NOTE.md,sidd/skill/predicted_params.json,uhdm/skill/predicted_params.json,rain/README.md}`。

### P1-04 模型身份、成本和知识来源

- §4.1、表 14 与 AI use 声明需要把真实 backend/API ID、角色、主辅模型、日期、prompt/skill 哈希、随机种子、并发角色和版本固定下来。区分 Qwen baseline、DS-1017 主实验、AgenticIR 适配、图文写作，以及脚本化规则回放。运行中训练是否一律 scratch、固定 A6000、两 epoch/约 15k steps、不同策略是否共享参数预算，应以 `EXP_META` 及实际日志为准。表 14 的固定 seed 不证明 LLM 重复或随机退化的像素完全一致。
- `26.9 平均/54 最大` 要从对应版本逐场景候选调用重建。分别统计同候选复验、PSNR 与 SIGNAL 切换、内层 DC、外层 CLR、失败调用。`3,840` 校准尚缺历史唯一配置 manifest；既有记录指出 JPEG 校准用 0801–0810，且 3/24 的 GT 链与可恢复校准配置重叠。这些是应核查的交集，影响范围和版本待核，不能推断发生了测试 GT 泄漏。恢复阈值冻结日期并列出实际命中条件。对表 15 和 16 核验单位、严格不等式、适用版本，附最低复现命令及日志。
- `723+` 总训练、`267+` 模块、`400+` 规则构建的计数缺少能复算的去重台账。历史 `1,137` 条日志混有失败、重复和重跑，历史分组相加 `724` 不能作为去重凭证。对表 17 逐条绑定实际启用条件、路径、配置生效、训练/评估策略与验证对照。尤其核实 GCM 失败时是否确实回退、失败样本占比、SimpleGate `~32K` 的依赖结构、是否启用 curriculum 和早停。把运行中自主决策与离线人工定义的工具库/规则版本分列。
- **关闭条件**。提交按 `run_id + data/config/seed` 去重的 run ledger，标签区分校准、离线开发、评估、失败/重试和论文主实验。报告单次 1.5 GPU-h 的样本分布及实际 per-scenario 在线 GPU-h 墙钟。历史 exp41 `101.95 GPU-h / 24 = 4.248 GPU-h` 只覆盖其 R0–R2 训练，不替代 DS-1017 成本。LLM token、调用、诊断、评估和离线成本另列。找不到来源的精确计数标状态并建议删去数值。可追溯的表 15–17 版本按 commit 冻结。

证据路径 `rebuttal_plan/RS_rule_provenance_audit.md`，`rebuttal_plan/13_end_to_end_cost_and_timing.md`，`rebuttal_plan/18_DS1017_服务器补实验与表格一致性任务卡.md` 与服务器校准档案。

## 3. 服务器执行顺序和回传格式

1. **锁定证据**。建立 `source_manifest.json`，含稿件 SHA、代码 commit、API/权重版本、GT 及固定测试对、支持图和初始数据分割。历史文件只读。可先运行现有 `python3 rebuttal_runs/scripts/audit_ds1017_results.py` 建立回归基线，再跑本任务的跨表检查。已有审计通过不代表本任务关闭。
2. **对齐原始记录**。建立 `paper_claims.csv`，每条包含 `claim_id,pdf_page,figure_or_table,cell,printed,expected,scope,source,priority,owner,status,closure_evidence`。推荐状态 `record_reproduced`、`pixel_reproduced`、`mixed_protocol`、`needs_artifact`、`remove_or_qualify`。由各项负责人签认结论；若数据或源码存在多个版本，逐项说明何时由哪个脚本生成、当前采用哪一版及理由。
3. **归一指标长表**。以 `protocol_id,model_id,run_id,scenario_id,dataset,split,image_id,selected_round,checkpoint_sha256,lq_sha256,hq_sha256,metric_version` 为主键。补 support hash、GT/训练管线哈希、资源预算、失败状态等字段。检查同键异值、图像覆盖、有限值、失败回退和重叠。合成完整运行应有 `24×(100+250)=8,400` 张评估记录。以 `scenario` 为基本配对单位做主表宏平均与区间。SIDD 按场景配对并注明每种 split。所有指标先用原精度聚合，再按稿件显示位数舍入一次。
4. **按缺失证据复评**。先用 CPU 汇总原记录。优先复评无法确认固定 LQ 的 rep3/setC、缺少标准 SSIM 证据的基线、涉及错误 DFPIR 接口的结果，以及结论依赖的争议个案。每个新评估保存输入版本和准确命令。只有 checkpoint 丢失、失败需按同协议重试，或对照本身缺失时才安排重训。不要用从 test 选出的最优候选填补失败。
5. **从同源数据生成稿件**。回传 `canonical_metrics.jsonl`、`paper_claims.csv`、`table_sources.json`、`cross_table_consistency.json`、`recompute_report.md`、`patches/` 和必要的新结果。`patches/` 至少提供更新后的表 2–9/12、正文差分和附录文案，表 1/10/11/13–17 及图 2–4 提供证据或修改意见。核对正文数字、图注的单位、赢家排序与实际报告分母。发布前，作者和服务器负责人共同确认发布硬条件已经通过。

## 4. 结项条件

| 工作项 | 需要交回的关闭证据 |
|---|---|
| 主结果、消融和轮次 | 可复跑命令、24 个场景的 checkpoint 与 DC 哈希、同一 LQ 评估版本、层级聚合重算、更新后的精确数与 LaTeX |
| 鲁棒性 | 按同一测试对核验的六次运行及失败状态、完整分母、旧与新 LQ 差异诊断、跟随统一 R1 策略的解释边界 |
| 基线、SIDD、OOD | 官方或适配权重与推理协议、真实支持权限、逐图覆盖、分割重叠核对、库外决策原日志或缺失记录 |
| 校准、计数、效率和视觉 | 资产/运行/校准 manifest，阈值版本，去重政策，实测硬件和推理设置，图中每一列的来源 |

P0 全部要有可追溯结论。仍欠缺权重、原图、日志或版本的项，明确写“待服务器证据”及其对论文主张的影响；投稿源文件中的对应数字应改成有证据支持的范围或移除，由作者审核确认。
