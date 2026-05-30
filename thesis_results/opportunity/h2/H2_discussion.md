# H2 — Label efficiency (opportunity)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.8641 | 0.8816 | 0.8997 | 0.961 |
| MiniRocket | 0.8973 | 0.9157 | 0.9328 | 0.962 |
| SpecTemp-5A | 0.8722 | 0.8957 | 0.9124 | 0.956 |
| SpectralOnly | 0.8932 | 0.9071 | 0.9246 | 0.966 |
| TS2Vec | 0.8073 | 0.8292 | 0.8540 | 0.945 |
| TemporalOnly | 0.8473 | 0.8617 | 0.8802 | 0.963 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
