# ICML AutoIR 数据问责核查报告

基准稿件：`_ICML_27__AutoIR (1).pdf`（SHA-256 `443CB4D72D831180D2C4EB20B1185A1B18557E939BBE82B5F3304524D903D3D0`，20 页；服务器未保存 PDF，页码与表格映射来自问责文档）。代码基准：`4d8e3f8f9cbeeb9b104d74a8132af35b473be62a`（当前 `2cc0cac`）。全部核查只读既有记录，未进行新训练、推理、诊断或测试数据生成。

## 结论摘要

- **主运行已统一为 E6-B setA Full（canonical_run_id）**。其六项指标从 8,400 条逐图记录复算为 DIV2K `27.6325 / 0.7711 / 0.3793`、LSDIR `25.1768 / 0.7153 / 0.3738`；与表 3 Full 的印刷值一致。
- **表 2 AutoIR 当前是 E6-A rep1**（DIV2K `28.0302 / 0.7814 / 0.3716`、LSDIR `25.5538 / 0.7258 / 0.3666`），与 canonical 相差 `-0.397/-0.376 dB`（DIV2K/LSDIR）。已生成表 2 补丁，必须替换并说明统一主运行。
- **表 9 的 NED/PSNR 定义已恢复并复算**：NED 三次均值/SD 为 `20.83±2.50`（24 场景）与 `24.40±2.93`（23 场景，blind_0018 无可用 checkpoint）；PSNR 为 13 个逐图像哈希一致场景上的三次场景宏平均均值/SD：固定支持 `27.52±0.36` / `24.94±0.29`，更换支持 `27.41±0.46` / `24.81±0.51`。canonical setA 在同一 13 场景上为 `27.3831` / `24.7263`。
- **LQ 差异已定位**：rep3 对 rep1/rep2 有 3,055 行不同哈希、涉及 11 场景；setC 对 setA/B 有 2,705 行、10 场景。7 个场景为全量差异（随机算子重新 realization：0003/0005/0017/0018/0020/0022/0023），另有 0002/0008/0010/0024 为部分差异（3–206/350，确定性与编码/版本差异，需像素级复核）。严格统计因此只用 13 个逐图哈希一致场景。
- **退化空间与 DC 指标已复算**：实际启用 28 个具体函数（4 blur + 5 noise + 1 JPEG + 18 global），不是正文的 20；Full setA 的 type F1 `84.44%`、joint F1 `75.56%`、ordered exact `13/24`、NED `24.31%`、条件 severity MAE `0.105` 与稿件一致。
- **P0-04 的未闭合项**：基线 SSIM 仍是历史简化实现（标准 11×11 审计值高很多，如 X-Restormer 0.8726/0.8573）；DFPIR 列混用历史随机 prompt（17.77/16.10）与官方 prompt（19.29/18.21）；部署效率的 111G/98.3 ms 无法由现有 `efficiency.csv`（0.42M/441.98G/397.5 ms @1024²）复核；AgenticIR 的 † 实际是 adapted zero-shot，不是 SIDD-trained。以上均标 `needs_artifact`/`mixed_protocol`，不静默替换。
- **P1 未闭合项**：723+/267+/400+/3,840/26.9/54 等计数缺去重台账；Rain100H 原始 AutoIR 诊断 JSON 未找到；图 2–4 的逐列来源未登记。已在 `paper_claims.csv` 标记并给出可证实范围。

## P0-01 主结果与支持集

canonical setA：每次 run 8,400 个有效逐图键；表 2/表 3/鲁棒性主运行映射见 `cross_table_consistency.json`。E6-A 支持来自 exp41 的 DIV2K_valid 图（74/100 唯一图，校准重叠 8 张）；E6-B 支持全部来自 DIV2K_train（113 张唯一图，test 无重叠）。rep1/rep2/rep3 的六项分别见 `run_ledger.csv`。旧的两 run 均值 27.654/25.241 不是任何单次值，不能当作表 2 或表 9 的数字。

## P0-02/P0-03 消融与复杂度

表 3 是 plain-Swin 消融，而不是 P2 的 Swin+SG 六格：`(a) 16.794/15.769`、`(b) 21.463/19.742`、`(c) 23.812/21.854`、`(d) 27.160/24.670`（original R0 DC）由 `ablation_p2_swin_summary.csv` / `P2_swin_summary_originalR0DC.csv` 支撑，`(f) 27.633/25.177` 为 setA Full。D0 的 `27.293/24.795` 是 corrected-0020 变体，不是 `(d)`。`(e) 27.200/24.796` 为作者确认的 blind_0020 ColorPre+SG 配置，但当前 P2 汇总无匹配行（E=26.9707/24.5503），其 run_id、实际 DC 与 checkpoint 哈希待登记——这是 P0-02 的唯一未闭合子项。printed 差值：`(c)->(d) +3.348/+2.816`、`(d)->(e) +0.040/+0.126`、`(e)->(f) +0.433/+0.381 dB`；旧正文的 DC*/DC/RS/CLR 数值应删除。表 4 的 1-Round 是独立 R0 初训口径（26.9707），不能与表 3(e) 混用。复杂度按 canonical setA 的 GT 链长分组（8/8/8）：DIV2K `34.6658/26.8003/21.4315`，LSDIR `31.9414/24.1878/19.4012`；1→3 层下降 `13.234/12.540 dB`，正文 11.18/10.55 错误。PDF 21.432 的末位来自先舍入到四位再舍入，应改为 21.4315 一次舍入。

## P0-04 基线与 SIDD

- SSIM：`P1_consistency/baseline_ssim_audit.csv` 证明基线使用历史简化实现；标准 11×11 的替换值尚需绑定同一 LQ/checkpoint 后才能替换，否则“所有指标最优”不成立（X-Restormer 标准 SSIM 0.8726 > AutoIR 0.7814）。
- DFPIR：17.77/16.10 对应历史随机文本向量；官方 CLIP 接口 19.2906/18.2125（14 denoise25/8 deblur/2 lowlight prompt），需写明任务 prompt 信息。SIDD 26.424 是官方 5D 权重 + CLIP σ=25 输入。
- SIDD AutoIR：full 1,280 `30.5885/0.67433/0.45120`；1,275 `30.5852/0.67435/0.45131`；1,120 `30.5328/0.67049/0.45130`。对 M_blind 的差约 +0.03 dB，CI 跨 0；DFPIR-ft 31.982 是不同协议。
- AgenticIR †：实际 adapted zero-shot（31.812/0.7900/0.4433）；in-domain Restormer 39.929/0.9250/0.2957 仅作参考，不能混入 zero-shot。
- 部署：main_comparison 的 AutoIR 111G/98 ms 与 efficiency.csv 的 441.98G/397.5 ms 不一致；X-Restormer/AirNet/PromptIR 的 MACs 也相差约 4×（time 部分相同），说明表格混用了不同分辨率/协议。需恢复逐模型 Params/MACs/分辨率/batch/warmup 实测台账。
- PromptIR 24.324906 两位舍入应为 24.32，稿件 24.33 需确认生成链。

## P0-05 鲁棒性

13 个一致场景：blind_0001, blind_0004, blind_0006, blind_0007, blind_0009, blind_0011, blind_0012, blind_0013, blind_0014, blind_0015, blind_0016, blind_0019, blind_0021。24→13 清单与逐场景值见 `robustness_common13.json`。NED 的 24/23 分母、PSNR 的 13 场景分母、三次/三组的 sample SD 定义已写入 `patches/table_9.csv`。setC 的 R1 沿用 R0 策略，setA/B 会重新调用策略；blind_0018_setC 的 GCM R0 NaN、R1 NO_CHANGE，按失败计入披露但不进入 23 场景统计。E6-A 与 E6-B 的支持来源分别为 validation/train，不能把两组差异当作单一 resampling 因果效应。

## P0-06/P1-06 退化空间与 DC

`degradation_space.json` 导出实际 `DEG_CATEGORIES`：4 blur + 5 noise + 1 JPEG + 18 global = 28；粗粒度 9 类 DC* 是另一套 taxonomy，两者需在文中分开。Full setA 的 DC 指标以 multiset 匹配复算：type P/R/F1 = 38/42、38/48、84.44%；joint 34/42、34/48、75.56%；ordered exact 13/24=54.17%；条件 severity MAE 4/38=0.105；NED 24.31%。R0 为 NED 31.25%、exact 12/24。表 6/12 必须写清这三种不同匹配。

## P1 摘要

- P1-01：R1 触发 23、revised/trained 3；R2 触发 2、trained 1；R3–R5 无触发。`round_trace_long.csv` 给出逐场景 eligible→triggered→revised→trained→retained。
- P1-02：三例数值均可复算（blind_0005 26.0975→44.1898 / 24.8759→40.8353；blind_0018 17.2517→19.0668 / 17.2731→18.6917；blind_0001 20.2886→30.4304 / 18.9993→28.2591）；需补单变量控制与图片/checkpoint 来源。
- P1-03：SIDD/UHDM/Rain100H 各仅一组 5 对 support 诊断；Rain100H 原始预测 JSON 未找到，只能按实验报告记录，措辞应为“在观测 support 集上 abstain”。
- P1-04：exp41 的 101.95 GPU-h/71 次训练可复算（4.248 h/场景），但 723+/267+/400+/3,840/26.9/54 无去重台账；DS-1017 token/API 成本 UNKNOWN。表 15–17 的精确计数应补台账或删除。

## 交付文件

`source_manifest.json`、`canonical_metrics.jsonl`、`cross_table_consistency.json`、`table_sources.json`、`paper_claims.csv`、`recompute_report.md`、`patches/`，以及 `dc_metrics.json`、`degradation_space.json`、`robustness_common13.json`、`run_ledger.csv`、`round_trace_long.csv`、`case_evidence.json`。
