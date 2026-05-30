# H2 — Label efficiency (tiselac)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.6879 | 0.7106 | 0.7163 | 0.960 |
| MiniRocket | 0.7593 | 0.7807 | 0.8220 | 0.924 |
| SpecTemp-5A | 0.7032 | 0.7183 | 0.7222 | 0.974 |
| SpectralOnly | 0.6848 | 0.6978 | 0.6980 | 0.981 |
| TS2Vec | 0.6981 | 0.7031 | 0.7076 | 0.987 |
| TemporalOnly | 0.7096 | 0.7241 | 0.7261 | 0.977 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
