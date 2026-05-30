# H2 — Label efficiency (pamap2)

## Level 1 — Does it happen?

| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |
|---|---|---|---|---|
| JointCNN | 0.9042 | 0.9229 | 0.9422 | 0.960 |
| MiniRocket | 0.9535 | 0.9633 | 0.9844 | 0.969 |
| SpecTemp-5A | 0.9248 | 0.9376 | 0.9555 | 0.968 |
| SpectralOnly | 0.9481 | 0.9594 | 0.9762 | 0.971 |
| TS2Vec | 0.8703 | 0.8884 | 0.9035 | 0.963 |
| TemporalOnly | 0.9198 | 0.9321 | 0.9512 | 0.967 |

## Level 2 — How does it happen?

A method that learns rich representations should hold more F1 at very small label fractions (1%, 5%) — measured by the `low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means the method already extracts the key signal at 1% labels; ratio near 0 means it needs all labels.

The slope from 1% → 10% gives a complementary view: a steep positive slope means each additional label is highly informative; a flat slope means representation quality is the bottleneck, not label count.

## Level 3 — Why does it happen?

SSL pretraining is hypothesised to help most when labels are scarce, because the encoder has already discovered the signal structure without supervision. A non-learned baseline like MiniRocket has random kernels with no task-specific structure, so it relies on the downstream classifier to find discriminative directions in a wide feature space — which requires more labelled data. Where SSL methods plateau early and MiniRocket catches up at 100% labels, that crossover point is itself informative: it tells the practitioner *when* SSL pretraining is worth its compute.
