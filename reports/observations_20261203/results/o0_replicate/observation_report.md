# O0 replicate observation report

Primary: P4-P0 paired macro reference NLL delta = 0.09607217923613177, 95% group-bootstrap CI [0.07326101896177699, 0.11858522483794551].

This measures teacher-forced reference prediction, not theorem correctness or semantic-binding ability.

| Model | Samples | Macro NLL | Delta vs P0 | 95% CI |
|---|---:|---:|---:|---|
| P0 | 1440 | 0.133378 | 0.000000 | [0.0, 0.0] |
| P1 | 1440 | 5.919076 | 5.785698 | [5.701822958596993, 5.865991100373247] |
| P2 | 1440 | 14.755418 | 14.622040 | [14.539651560474244, 14.701696440435075] |
| P3 | 1440 | 0.239974 | 0.106596 | [0.08458030975360872, 0.12926129623716992] |
| P4 | 1440 | 0.229450 | 0.096072 | [0.07326101896177699, 0.11858522483794551] |
| P5 | 1440 | 0.306208 | 0.172830 | [0.1473961793542493, 0.20083461856078735] |
| P6 | 1440 | 0.269488 | 0.136110 | [0.1143256836492592, 0.15862573315606007] |

## Limits

- P0 likely saw official SFT source; not an unseen-theorem evaluation
- Raw reference tactics are not uniquely correct; no new verifier correctness labels
- Aggressive declaration-shape grouping can over-group; theorem independence unproven
- No semantic-specific mechanism inference from NLL alone
- No INT2 throughput claim
- Future specialized exploratory hypotheses need independent pre-registered holdout, not selected using O0 confirm outcomes

O1/O2 require independently reviewed natural counterfactuals; O3 requires entry/control QA; O4 requires AST QA. These are untested, not negative findings. Span-category attribution is pending parser QA; no span NA is treated as zero.
