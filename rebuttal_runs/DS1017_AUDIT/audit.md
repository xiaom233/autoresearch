# DS-1017 实验结果审计

359 checks; 0 failed.

核验逐图覆盖、指标有限性、同图LQ哈希、选中checkpoint哈希字段、汇总与盲识别计数；不等于本地重算图像指标或重新训练。

## 必须核查/修正

- 无记录级不一致。

## 同一复评pass的PSNR统计

|Group|Dataset|Mean|Mean within-SD|Max gap|
|---|---|---:|---:|---:|
|E6A_R0|DIV2K|26.816728|1.490952|10.398298|
|E6A_R0|LSDIR|24.549458|1.256252|9.061595|
|E6A_final|DIV2K|27.653851|0.855497|13.043435|
|E6A_final|LSDIR|25.240881|0.723548|10.853940|
|E6B_final|DIV2K|27.586251|0.790358|8.825379|
|E6B_final|LSDIR|25.177255|0.723570|9.045768|
|E6C_final|DIV2K|27.251179|0.987081|10.736752|
|E6C_final|LSDIR|24.831899|0.856529|9.330448|

完整逐项证据与源文件哈希见 audit.json。旧fixed_lq_sensitivity与新LPIPS复评pass有GPU数值差异，最终投稿应统一来源，不跨pass拼接统计。
