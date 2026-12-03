# P3 DS-1017 adaptive multi-round trace

| round | opportunities | triggered | changed | trained |
|---|---:|---:|---:|---:|
| R0 | 24 | 24 | 0 | 24 |
| R1 | 24 | 23 | 3 | 3 |
| R2 | 24 | 2 | 1 | 1 |
| R3 | 24 | 0 | 0 | 0 |
| R4 | 24 | 0 | 0 | 0 |

R3/R4 have no triggers: R2-0020 model support 18.25 < R1 20.07 (delta -1.82 <= 2).
Last-model and support-best per-round metrics are in `rounds_summary.csv`; per-scenario trace in `round_trace.jsonl`.
