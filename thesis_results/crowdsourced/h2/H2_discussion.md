# H2 — Label efficiency (crowdsourced)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.7375 | 0.8274 | 0.8485 | 0.869 |
| MiniRocket | 0.9520 | 0.9740 | 0.9989 | 0.953 |
| SpecTemp-5A | 0.7301 | 0.7610 | 0.7820 | 0.934 |
| SpectralOnly | 0.7414 | 0.7788 | 0.7946 | 0.933 |
| TS2Vec | 0.7862 | 0.7969 | 0.8026 | 0.979 |
| TemporalOnly | 0.7442 | 0.7576 | 0.7733 | 0.963 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
