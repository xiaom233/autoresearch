# Table 12 patch (DC metrics, canonical setA Full)

All values recomputed from the ordered chain lists with multiset type/joint matching; denominators restored.

| Metric | Value | Denominator |
|---|---|---|
| NED | 24.31% | 24 scenes |
| ordered exact chain | 13/24 = 54.17% | 24 scenes |
| type precision / recall / F1 | 38/42 = 90.48% / 38/48 = 79.17% / 84.44% | 42 pred / 48 GT |
| type+severity precision / recall / F1 | 34/42 = 80.95% / 34/48 = 70.83% / 75.56% | 42 pred / 48 GT |
| conditional severity MAE | 0.105 | 38 type-matched positions |

R0 setA reference: NED 31.25%, exact 12/24, type F1 77.42%, joint F1 66.67%.
