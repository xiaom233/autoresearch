# Body text updates (P0-01/02/03/05)

- Table 2 AutoIR must print the canonical E6-B setA Full six metrics (27.6325/0.7711/0.3793; 25.1768/0.7153/0.3738), not E6-A rep1. State that Table 2, Table 3 Full, Table 5 and the robustness main run all use the same canonical run.
- Table 3 printed differences: (c)->(d) +3.348/+2.816 dB; (d)->(e) +0.040/+0.126 dB; (e)->(f) +0.433/+0.381 dB. Replace the old DC*=20.86, DC +1.82/+1.56, RS +0.34/+0.37 and CLR +1.32/+1.11 references. Keep the author-confirmed (e) configuration (blind_0020 ColorPre+SG).
- Table 5: setA exact group PSNR 34.6658/26.8003/21.4315 (DIV2K) and 31.9414/24.1878/19.4012 (LSDIR); 1->3 drop 13.234/12.540 dB, replacing the printed 11.18/10.55. The drop is between GT-step groups, not an isolated causal effect of one extra degradation.
- Table 9: restore denominators and definitions: NED mean/SD over 24 (E6-A) and 23 (E6-B, blind_0018 excluded) scenes; PSNR mean/SD over the 13 byte-identical-LQ scenes; report the 24->13 scene list; setC uses the R0 strategy in R1, so support-set and protocol differences are confounded.
- Sec 4.1: replace '10 global operators / 20 total' with the actual registry: 4 blur + 5 noise + 1 JPEG + 18 global = 28 concrete functions; the coarse nine-category DC* grouping is a separate taxonomy.
