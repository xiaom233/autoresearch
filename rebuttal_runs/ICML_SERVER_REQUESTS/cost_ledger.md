# ICML server-request cost ledger

| Stage | Runs/Images | GPU-h | Source | Note |
|---|---:|---:|---|---|
| E6-A rep1/rep2 (48 R0 + 9 R1) | 57 | 81.12 | documented in rebuttal_plan/02 row | EXP_META/logs; no token ledger |
| E6-B setA/setB (48 R0 + 7 R1 + 1 R2) | 56 | 82.57 | documented in rebuttal_plan/02 row | EXP_META/logs; no token ledger |
| E6-A rep3 (24 R0 + 2 R1) | 26 | 36.982 | R0 timing.json + R1 TRAIN END wall | R1 walls from logs |
| E6-B setC (24 R0 + 3 R1) | 27 | 38.593 | R0 timing.json + R1 TRAIN END wall | R1 walls from logs |
| GT-chain (24 Swin+SG) | 24 | 34.117 | TRAIN END wall | per-run logs |
| non-LLM controller (24 Swin+SG) | 24 | 34.101 | TRAIN END wall | per-run logs |
| N2N-ft setA 5 LQ | 24 | 4.06 | training log final wall | 611 s/run typical |
| Canonical fixed LQ generation | 8400 |  | 24 scenarios x 350 images (CPU) | rebuttal_runs/ICML_SERVER_REQUESTS/fixed_lq |

Missing: per-call API token/cache/price records; LLM wall-clock per phase; 512x512 latency for non-AutoIR methods (MambaIR environment unavailable). The exp41 historical 101.95 GPU-h / 71 runs covers only its R0-R2 training and is not a DS-1017 cost substitute.
