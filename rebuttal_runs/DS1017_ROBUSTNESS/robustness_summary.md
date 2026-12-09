# DS-1017 robustness follow-up

Fixed-LQ protocol (DIV2K valid 100 + LSDIR val 250; PSNR RGB / SSIM; support-selected final checkpoint per run).

## E6-A fixed support set

| Group | DIV2K PSNR | LSDIR PSNR |
|---|---|---|
| rep1 | 28.030 (24) | 25.553 (24) |
| rep2 | 27.278 (24) | 24.928 (24) |
| rep3 | 27.773 (24) | 25.243 (24) |

Within-scenario SD (dB): DIV2K 0.714 (n=24), LSDIR 0.593 (n=24); median/max gap DIV2K 0.457/13.043, LSDIR 0.359/10.854.

LQ hash inconsistency: blind_0001_rep1, blind_0005_rep1, blind_0009_rep1, blind_0013_rep1, blind_0017_rep1, blind_0021_rep1, blind_0001_rep2, blind_0005_rep2, blind_0009_rep2, blind_0013_rep2, blind_0017_rep2, blind_0021_rep2, blind_0002_rep1, blind_0006_rep1, blind_0010_rep1, blind_0014_rep1, blind_0018_rep1, blind_0022_rep1, blind_0002_rep2, blind_0006_rep2, blind_0010_rep2, blind_0014_rep2, blind_0018_rep2, blind_0022_rep2, blind_0003_rep1, blind_0007_rep1, blind_0011_rep1, blind_0015_rep1, blind_0019_rep1, blind_0023_rep1, blind_0003_rep2, blind_0007_rep2, blind_0011_rep2, blind_0015_rep2, blind_0019_rep2, blind_0023_rep2, blind_0004_rep1, blind_0008_rep1, blind_0012_rep1, blind_0016_rep1, blind_0020_rep1, blind_0024_rep1, blind_0004_rep2, blind_0008_rep2, blind_0012_rep2, blind_0016_rep2, blind_0020_rep2, blind_0024_rep2, blind_0001_rep3, blind_0005_rep3, blind_0009_rep3, blind_0013_rep3, blind_0017_rep3, blind_0021_rep3, blind_0002_rep3, blind_0006_rep3, blind_0010_rep3, blind_0014_rep3, blind_0018_rep3, blind_0022_rep3, blind_0003_rep3, blind_0007_rep3, blind_0011_rep3, blind_0015_rep3, blind_0019_rep3, blind_0023_rep3, blind_0004_rep3, blind_0008_rep3, blind_0012_rep3, blind_0016_rep3, blind_0020_rep3, blind_0024_rep3

| Scenario | rep1 | rep2 | rep3 | DIV2K gap | LSDIR gap |
|---|---|---|---|---|---|
| blind_0001 | 27.32 / 25.45 | 30.34 / 28.21 | 30.39 / 28.18 | 3.07 | 2.76 |
| blind_0002 | 32.16 / 30.08 | 32.00 / 29.99 | 32.04 / 29.93 | 0.16 | 0.16 |
| blind_0003 | 28.13 / 24.30 | 28.17 / 24.35 | 28.14 / 24.32 | 0.05 | 0.05 |
| blind_0004 | 34.73 / 30.50 | 34.88 / 30.68 | 34.70 / 30.42 | 0.19 | 0.27 |
| blind_0005 | 44.53 / 40.97 | 44.08 / 40.70 | 44.72 / 40.65 | 0.64 | 0.32 |
| blind_0006 | 31.63 / 28.51 | 31.62 / 28.48 | 31.79 / 28.64 | 0.17 | 0.16 |
| blind_0007 | 34.30 / 32.53 | 34.35 / 32.55 | 34.98 / 33.12 | 0.68 | 0.59 |
| blind_0008 | 42.71 / 41.11 | 41.34 / 39.77 | 43.80 / 41.45 | 2.47 | 1.68 |
| blind_0009 | 31.38 / 28.92 | 18.33 / 18.06 | 22.32 / 21.17 | 13.04 | 10.85 |
| blind_0010 | 31.86 / 29.28 | 30.98 / 28.55 | 31.59 / 28.82 | 0.88 | 0.73 |
| blind_0011 | 25.35 / 22.17 | 25.11 / 21.88 | 25.92 / 22.47 | 0.81 | 0.59 |
| blind_0012 | 23.43 / 21.03 | 23.59 / 21.16 | 23.53 / 21.08 | 0.16 | 0.13 |
| blind_0013 | 28.09 / 25.94 | 29.24 / 26.55 | 29.16 / 26.46 | 1.15 | 0.61 |
| blind_0014 | 27.05 / 25.05 | 26.90 / 24.82 | 27.18 / 24.93 | 0.28 | 0.23 |
| blind_0015 | 29.50 / 26.38 | 29.22 / 26.52 | 29.42 / 26.14 | 0.28 | 0.38 |
| blind_0016 | 25.38 / 22.58 | 24.74 / 22.18 | 24.78 / 22.12 | 0.64 | 0.46 |
| blind_0017 | 23.05 / 20.66 | 23.46 / 21.03 | 23.58 / 21.04 | 0.54 | 0.37 |
| blind_0018 | 17.50 / 17.29 | 17.57 / 17.43 | 17.24 / 17.10 | 0.33 | 0.33 |
| blind_0019 | 20.02 / 17.93 | 20.09 / 17.95 | 19.76 / 17.62 | 0.34 | 0.34 |
| blind_0020 | 18.29 / 17.42 | 15.82 / 15.08 | 17.88 / 17.11 | 2.46 | 2.34 |
| blind_0021 | 24.04 / 21.26 | 24.39 / 21.59 | 24.41 / 21.60 | 0.38 | 0.35 |
| blind_0022 | 25.51 / 22.36 | 25.48 / 22.33 | 25.49 / 22.33 | 0.03 | 0.03 |
| blind_0023 | 21.83 / 19.61 | 21.56 / 19.46 | 21.53 / 19.37 | 0.30 | 0.24 |
| blind_0024 | 24.94 / 21.96 | 21.38 / 18.92 | 22.19 / 19.80 | 3.56 | 3.04 |

## E6-B support-set sampling

| Group | DIV2K PSNR | LSDIR PSNR |
|---|---|---|
| setA | 27.633 (24) | 25.177 (24) |
| setB | 27.540 (24) | 25.178 (24) |
| setC | 27.124 (23) | 24.627 (23) |

Within-scenario SD (dB): DIV2K 1.016 (n=23), LSDIR 0.940 (n=23); median/max gap DIV2K 0.421/8.825, LSDIR 0.346/9.046.

LQ hash inconsistency: blind_0001_setA, blind_0005_setA, blind_0009_setA, blind_0013_setA, blind_0017_setA, blind_0021_setA, blind_0001_setB, blind_0005_setB, blind_0009_setB, blind_0013_setB, blind_0017_setB, blind_0021_setB, blind_0002_setA, blind_0006_setA, blind_0010_setA, blind_0014_setA, blind_0018_setA, blind_0022_setA, blind_0002_setB, blind_0006_setB, blind_0010_setB, blind_0014_setB, blind_0018_setB, blind_0022_setB, blind_0003_setA, blind_0007_setA, blind_0011_setA, blind_0015_setA, blind_0019_setA, blind_0023_setA, blind_0003_setB, blind_0007_setB, blind_0011_setB, blind_0015_setB, blind_0019_setB, blind_0023_setB, blind_0004_setA, blind_0008_setA, blind_0012_setA, blind_0016_setA, blind_0020_setA, blind_0024_setA, blind_0004_setB, blind_0008_setB, blind_0012_setB, blind_0016_setB, blind_0020_setB, blind_0024_setB, blind_0001_setC, blind_0005_setC, blind_0009_setC, blind_0013_setC, blind_0017_setC, blind_0022_setC, blind_0002_setC, blind_0006_setC, blind_0010_setC, blind_0014_setC, blind_0019_setC, blind_0023_setC, blind_0003_setC, blind_0007_setC, blind_0011_setC, blind_0015_setC, blind_0020_setC, blind_0024_setC, blind_0004_setC, blind_0008_setC, blind_0012_setC, blind_0016_setC, blind_0021_setC

| Scenario | setA | setB | setC | DIV2K gap | LSDIR gap |
|---|---|---|---|---|---|
| blind_0001 | 30.43 / 28.26 | 30.43 / 28.28 | 30.39 / 28.20 | 0.04 | 0.08 |
| blind_0002 | 31.98 / 29.91 | 32.06 / 29.98 | 32.05 / 29.89 | 0.08 | 0.08 |
| blind_0003 | 28.17 / 24.34 | 28.12 / 24.31 | 28.27 / 24.39 | 0.15 | 0.09 |
| blind_0004 | 34.15 / 30.23 | 34.65 / 30.59 | 34.23 / 29.98 | 0.49 | 0.61 |
| blind_0005 | 44.19 / 40.84 | 44.10 / 40.65 | 44.98 / 40.78 | 0.88 | 0.19 |
| blind_0006 | 31.60 / 28.47 | 31.59 / 28.45 | 31.75 / 28.62 | 0.15 | 0.16 |
| blind_0007 | 34.77 / 33.00 | 34.92 / 33.05 | 34.93 / 33.06 | 0.16 | 0.05 |
| blind_0008 | 42.03 / 40.49 | 41.64 / 39.09 | 42.71 / 40.72 | 1.07 | 1.63 |
| blind_0009 | 31.07 / 28.86 | 26.32 / 25.45 | 22.79 / 21.08 | 8.28 | 7.78 |
| blind_0010 | 31.66 / 29.17 | 31.23 / 29.01 | 23.62 / 21.38 | 8.05 | 7.79 |
| blind_0011 | 25.56 / 22.30 | 24.64 / 21.68 | 25.92 / 22.50 | 1.28 | 0.82 |
| blind_0012 | 23.63 / 21.28 | 23.77 / 21.36 | 23.47 / 21.05 | 0.30 | 0.31 |
| blind_0013 | 29.12 / 26.50 | 29.25 / 26.56 | 29.16 / 26.43 | 0.13 | 0.14 |
| blind_0014 | 27.08 / 25.07 | 27.27 / 25.15 | 26.84 / 24.80 | 0.42 | 0.35 |
| blind_0015 | 20.91 / 17.69 | 29.73 / 26.74 | 21.91 / 19.11 | 8.83 | 9.05 |
| blind_0016 | 25.38 / 22.63 | 25.53 / 22.74 | 25.24 / 22.53 | 0.29 | 0.20 |
| blind_0017 | 22.50 / 20.31 | 21.44 / 19.26 | 23.48 / 21.02 | 2.03 | 1.76 |
| blind_0018 | 19.31 / 18.58 | 16.29 / 16.33 | NA | NA | NA |
| blind_0019 | 18.20 / 15.90 | 20.00 / 17.95 | 19.70 / 17.43 | 1.80 | 2.05 |
| blind_0020 | 18.18 / 17.50 | 16.71 / 15.91 | 14.09 / 14.01 | 4.10 | 3.49 |
| blind_0021 | 24.09 / 21.24 | 24.42 / 21.61 | 24.28 / 21.57 | 0.33 | 0.36 |
| blind_0022 | 25.50 / 22.36 | 25.43 / 22.31 | 25.50 / 22.33 | 0.07 | 0.05 |
| blind_0023 | 21.59 / 19.45 | 21.18 / 19.24 | 21.46 / 19.38 | 0.41 | 0.21 |
| blind_0024 | 22.08 / 19.87 | 20.24 / 18.57 | 17.06 / 16.15 | 5.02 | 3.72 |

Note: blind_0018_setC is excluded because its GCM R0 training diverged (NaN loss) and R1 was NO_CHANGE; the three-set E6-B statistics use the 23 scenarios with all sets.