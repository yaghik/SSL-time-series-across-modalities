# H2 — Label efficiency (stew)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.7913 | 0.8150 | 0.8226 | 0.962 |
| MiniRocket | 0.8936 | 0.9104 | 0.9629 | 0.928 |
| SpecTemp-5A | 0.7902 | 0.7990 | 0.8052 | 0.981 |
| SpectralOnly | 0.7823 | 0.7879 | 0.7950 | 0.984 |
| TS2Vec | 0.7809 | 0.7825 | 0.7898 | 0.989 |
| TemporalOnly | 0.7599 | 0.7723 | 0.7812 | 0.973 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
