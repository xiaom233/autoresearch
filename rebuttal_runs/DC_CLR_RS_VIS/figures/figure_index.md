# Figure index — Experiment 1 (blind_0014 DC/CLR replay)

Historical case: exp41 preview chain (`run_id=exp41`), plotted separately from DS-1017 numbers. Replay set: 86 DIV2K valid + 250 LSDIR val held-out images (support and JPEG-calibration images 0801–0810 excluded; n=336). MMD$^2$: standardised RBF, image-equal weights, bandwidth locked on the GT sample; random glass-blur pipelines use three fixed replay seeds averaged per image. Plot ranges and feature bins are locked from the GT and initial retained-R0 reference samples, both fixed before candidate replay. GT pipeline: brightness_brighten_shfit_HSV:3 + compression_jpeg:2. Replay validation: the simulator reproduces the original GT degraded image exactly (max abs diff 0).

| Figure | PDF | PNG |
|---|---|---|
| A1 | [A1_retained_states_scatter.pdf](A1_retained_states_scatter.pdf) | [A1_retained_states_scatter.png](A1_retained_states_scatter.png) |
| A2 | [A2_contours_and_distance_timeline.pdf](A2_contours_and_distance_timeline.pdf) | [A2_contours_and_distance_timeline.png](A2_contours_and_distance_timeline.png) |
| A3 | [A3_diff_heatmaps.pdf](A3_diff_heatmaps.pdf) | [A3_diff_heatmaps.png](A3_diff_heatmaps.png) |
| A4 | [A4_diff_heatmaps_with_marginals.pdf](A4_diff_heatmaps_with_marginals.pdf) | [A4_diff_heatmaps_with_marginals.png](A4_diff_heatmaps_with_marginals.png) |
| A5 | [A5_case_crop.pdf](A5_case_crop.pdf) | [A5_case_crop.png](A5_case_crop.png) |

## A1_retained_states_scatter

A1. Replayed candidate distributions for the three retained DC states of blind_0014 (historical exp41 preview chain). Each panel uses the same 336 held-out images (86 DIV2K + 250 LSDIR; support and JPEG-calibration images excluded), the same axes and 336 simulated points. The grey contour is the GT LQ distribution (brightness_brighten_shfit_HSV:3 + compression_jpeg:2); colored points are simulations of the retained pipeline. MMD$^2$ is the standardised RBF distance to the GT sample (image-equal, bandwidth locked on GT). Random glass-blur pipelines use three fixed replay seeds averaged per image before plotting.

## A2_contours_and_distance_timeline

A2. Top: GT contour (grey) overlaid with the KDE contours of the initial, intermediate and final retained DC simulations (336 held-out images each). Bottom: MMD$^2$ of every one of the 42 verification events in original chronological order. Filled markers are accepted or explored candidates, open markers are rejected candidates, triangles are TRY_ALTERNATIVE and squares ADJUST_SEVERITY; stars mark the round-end retained pipelines. Grey vertical bars are paired image-bootstrap 95% intervals (B=1000); thin colored bars show the spread over the three fixed replay seeds for random glass-blur pipelines. Dashed vertical lines mark the CLR feedback boundaries R0→R1 and R1→R2. The GT pipeline is deterministic, so the GT-vs-independent-GT reference fluctuation is zero. Event 39 (PSNR=inf against the actual GT image) and event 42 (SIGNAL re-verification) share the final pipeline and hence the same MMD$^2$.

## A3_diff_heatmaps

A3. Distribution difference heatmaps for brightness shift (top) and log gradient ratio (bottom). Columns are the 42 verification events in original order; rows are fixed feature bins locked from the GT and initial-R0 reference samples (both fixed before candidate replay). Colour is P$_{sim}$ - P$_{GT}$ per bin with a symmetric scale fixed across all events for each feature; black outlines mark the retained-DC events (24, 28, 39/42); dashed lines mark the CLR feedback boundaries. Grey columns mark candidates with no mass inside the locked bins. 336 held-out images per event.

## A4_diff_heatmaps_with_marginals

A4. Same two difference heatmaps as A3 (x: verification event order; y: fixed feature bins locked from GT and initial-R0 references; colour: simulated probability mass minus GT mass, symmetric scale fixed per feature), with aligned marginal distributions on the right: grey = GT, blue/orange/green = initial, intermediate and final retained DC simulations. All curves use the same bins, normalisation and Gaussian smoothing (sigma = 1 bin); 336 held-out images, seed-averaged for random pipelines.

## A5_case_crop

A5. Disease-case panel for blind_0014: a fixed 256x256 display crop of DIV2K valid 0811 (center of the fixed 512x512 replay crop, 8-pixel-block aligned). From left: GT LQ, replayed initial (R0), intermediate (R1) and final (R2) retained DC pipelines, labeled with the held-out MMD$^2$. Lower panels show per-pixel brightness differences and Sobel gradient-magnitude distributions inside the 480x480 feature region for the same crop. The cross-scenario distance-trajectory panel is reported separately (pending DS-1017 replay; see figure index).
