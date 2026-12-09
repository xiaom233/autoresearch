# Figure index — Experiment 2 (RS module matrix)

Controlled matrix: 3 tasks x 3 architectures x 3 seeds; fixed test LQ (DIV2K valid 100 + LSDIR val 250 per task); last-step checkpoints. Selector replay uses the frozen codified `rs_for` entry on the real task support diagnosis plus controlled diagnosis-input bundles (no GT input to the selector).

| Figure | PDF | PNG |
|---|---|---|
| B1_gain_heatmap | [B1_gain_heatmap.pdf](B1_gain_heatmap.pdf) | [B1_gain_heatmap.png](B1_gain_heatmap.png) |
| B2_absolute_psnr | [B2_absolute_psnr.pdf](B2_absolute_psnr.pdf) | [B2_absolute_psnr.png](B2_absolute_psnr.png) |
| B1_seed_points | [B1_seed_points.pdf](B1_seed_points.pdf) | [B1_seed_points.png](B1_seed_points.png) |
| B2_selector_intervention | [B2_selector_intervention.pdf](B2_selector_intervention.pdf) | [B2_selector_intervention.png](B2_selector_intervention.png) |

## B1_gain_heatmap

B1. Gain heatmap for the controlled matrix (3 tasks x 3 architectures x 3 seeds; last-step checkpoints; fixed test LQ, DIV2K 100 and LSDIR 250). Cell text is ΔPSNR of the module against the plain-Swin+SimpleGate base A0, averaged over seeds; the colour scale is zero-centred and fixed across both datasets (±2.0 dB). Bold marks the row maximum. Grey hatched cells labelled `fail` are GCM runs whose last-step checkpoint or inference is non-finite (5 of 9 GCM runs diverged at lr 5e-4 under the fixed 2-epoch protocol; see summary.md); they are excluded from means. The black outline marks the architecture chosen by the frozen rule selector from the real support diagnosis of that task; rows are the actual evaluated tasks. The plain-Swin base and SimpleGate are shared by every column.

## B2_absolute_psnr

B2. Same matrix and identical ΔPSNR colour scale as B1, but each cell shows the absolute PSNR (dB). Numbers and colours encode different quantities; use the colour for gains and the text for absolute levels. Bold marks the row maximum; the outline marks the RS choice from the real support diagnosis. No per-row colour stretching is applied. Grey `fail` cells are non-finite GCM runs (5 of 9 GCM runs diverged); GCM cells are averaged over the surviving seeds (1/3 contrast, 3/3 motion, 0/3 JPEG-only), so their intervals are weak or undefined.

## B1_seed_points

B1 (supplementary). Per-seed ΔPSNR against the plain-Swin base for the GCM and OCAB modules in every task and dataset (points = seeds 42/43/44; black dash = seed mean; grey bar = paired image-bootstrap 95% interval, B=1000, images resampled with seeds averaged per image). Intervals are estimates under only three training repetitions.

## B2_selector_intervention

B2-input. Output of the frozen rule selector (`rs_for`) when the diagnosis package is replaced by controlled bundles. Each row is one self-consistent bundle (operators, signal evidence, order and confidence held together); the outlined column is the deterministic architecture choice. This isolates whether the degradation evidence changes the module choice; the real support-diagnosis replay is shown by the outlines in B1/B2. Evidence level: codified rule implementation, not an LLM-agent replay.
