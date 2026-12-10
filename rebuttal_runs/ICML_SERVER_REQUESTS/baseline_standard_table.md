# Baseline table with standard SSIM (11x11 Gaussian, sigma=1.5)

Aggregated from each method's per-challenge DIV2K/LSDIR CSVs (24 scenarios, equal weight).
PSNR/LPIPS reproduce `main_comparison.csv`; SSIM replaces the old simplified implementation. AutoIR row is the canonical E6-B setA Full run on its fixed test protocol.

| Method | DIV2K PSNR | DIV2K SSIM | DIV2K LPIPS | LSDIR PSNR | LSDIR SSIM | LSDIR LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| xrestormer | 20.9750 | 0.8726 | 0.4843 | 19.4342 | 0.8573 | 0.4842 |
| airnet | 19.6696 | 0.8437 | 0.4890 | 18.7879 | 0.8368 | 0.4755 |
| promptir | 20.6171 | 0.8712 | 0.4866 | 19.3692 | 0.8593 | 0.4797 |
| mambairv2 | 19.4833 | 0.8493 | 0.5139 | 18.2083 | 0.8385 | 0.5029 |
| n2n | 20.7387 | 0.8711 | 0.4829 | 19.2896 | 0.8568 | 0.4764 |
| n2n_ft | 20.6625 | 0.8717 | 0.4688 | 18.9104 | 0.8538 | 0.4646 |
| dip | 20.3496 | 0.8624 | 0.5872 | 18.6529 | 0.8389 | 0.5958 |
| r2r | 17.4800 | 0.8058 | 0.4932 | 16.8808 | 0.8069 | 0.4835 |
| dcpt | 17.6592 | 0.8044 | 0.4993 | 16.9804 | 0.8097 | 0.4929 |
| datprl-ir | 14.9138 | 0.7701 | 0.5156 | 14.9333 | 0.7767 | 0.5006 |
| datprl-ir_5task | 17.9871 | 0.7965 | 0.5031 | 17.4850 | 0.8124 | 0.4926 |
| dfpir | 17.7671 | 0.8292 | 0.5344 | 16.0979 | 0.8110 | 0.5203 |
| dfpir_ft | 17.0621 | 0.8084 | 0.6142 | 16.4208 | 0.8045 | 0.5900 |
| agenticir | 20.2517 | 0.8766 | 0.5002 | 18.5579 | 0.8371 | 0.5047 |
| exp40-Best | NA | NA | NA | NA | NA | NA |
| AutoIR_DS1017_canonical_setA | 27.6325 | 0.7711 | 0.3793 | 25.1768 | 0.7153 | 0.3738 |

Note: under the standard SSIM, AutoIR (0.771/0.715) is lower than the zero-shot baselines X-Restormer (0.873/0.857), AirNet (0.844/0.837), PromptIR (0.871/0.859), N2N (0.871/0.857), AgenticIR (0.877/0.837) and others; AutoIR remains best in PSNR and LPIPS. The 'all metrics best' claim is not supported after SSIM standardization.
