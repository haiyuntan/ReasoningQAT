# O0 confirm observation report

Primary: P4-P0 paired macro reference NLL delta = 0.10562327155792367, 95% group-bootstrap CI [0.08947091442622461, 0.12087829233343944].

This measures teacher-forced reference prediction, not theorem correctness or semantic-binding ability.

| Model | Samples | Macro NLL | Delta vs P0 | 95% CI |
|---|---:|---:|---:|---|
| P0 | 3353 | 0.131045 | 0.000000 | [0.0, 0.0] |
| P1 | 3353 | 5.866826 | 5.735781 | [5.681283442370451, 5.79080045393682] |
| P2 | 3353 | 14.676161 | 14.545116 | [14.480757644117302, 14.60729667507966] |
| P3 | 3353 | 0.246906 | 0.115861 | [0.09844571494052598, 0.13246699914230678] |
| P4 | 3353 | 0.236668 | 0.105623 | [0.08947091442622461, 0.12087829233343944] |
| P5 | 3353 | 0.314628 | 0.183583 | [0.16391310884663604, 0.20400368467874322] |
| P6 | 3353 | 0.269776 | 0.138731 | [0.12163893040245113, 0.15525928915794415] |

## Limits

- P0 likely saw official SFT source; not an unseen-theorem evaluation
- Raw reference tactics are not uniquely correct; no new verifier correctness labels
- Aggressive declaration-shape grouping can over-group; theorem independence unproven
- No semantic-specific mechanism inference from NLL alone
- No INT2 throughput claim
- Future specialized exploratory hypotheses need independent pre-registered holdout, not selected using O0 confirm outcomes

O1/O2 require independently reviewed natural counterfactuals; O3 requires entry/control QA; O4 requires AST QA. These are untested, not negative findings. Span-category attribution is pending parser QA; no span NA is treated as zero.
