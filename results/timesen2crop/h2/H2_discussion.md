# H2 — Label efficiency (timesen2crop)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.5246 | 0.5304 | 0.5330 | 0.984 |
| MiniRocket | 0.7070 | 0.7371 | 0.8116 | 0.871 |
| SpecTemp-5A | 0.7215 | 0.7376 | 0.7532 | 0.958 |
| SpectralOnly | 0.5628 | 0.5811 | 0.5875 | 0.958 |
| TS2Vec | 0.3988 | 0.4052 | 0.4130 | 0.965 |
| TemporalOnly | 0.6900 | 0.7039 | 0.7110 | 0.970 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
