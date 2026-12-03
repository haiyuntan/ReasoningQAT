# O3 四条件独立复核

| 模型 | R+ NLL | Rctrl NLL | evidence gain | 相对P0 gain差 | 95% CI |
|---|---:|---:|---:|---:|---|
| P0 | 0.1092 | 0.6963 | 7.6179 | 0.0000 | [0.0, 0.0] |
| P1 | 6.4603 | 6.5997 | 1.2377 | -6.3802 | [-9.083586383553651, -3.801904177665712] |
| P2 | 15.0974 | 15.0981 | 0.0085 | -7.6094 | [-9.733673040454205, -5.651229645884955] |
| P3 | 0.1903 | 0.8090 | 7.9470 | 0.3291 | [-0.38939784856942977, 1.0187105238437648] |
| P4 | 0.1862 | 0.7437 | 7.1248 | -0.4931 | [-1.2423126718172661, 0.1919989941211843] |
| P5 | 0.2381 | 0.8191 | 7.4440 | -0.1740 | [-1.0593733342794271, 0.6136289108258021] |
| P6 | 0.2196 | 0.8333 | 7.8968 | 0.2789 | [-0.4623803166242746, 0.9775887775879639] |


- Held-out replicateation: primary P4 minus P0 evidence gain; other model/condition comparisons exploratory; no causal mechanism claim
- Positive gain is not theorem accuracy; inspect both absolute conditions
- Donor irrelevance is AI-audited judgment, no formal logical-independence certification
- Fixed512 candidate budget, content-reviewed subset; precision limited, no power guarantee
- Name-only control not included; name copying and type-information use not separated
