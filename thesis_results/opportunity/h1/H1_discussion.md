# H1 — Missing-band robustness (opportunity)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.8994 | 0.7295 ± 0.0180 | 0.1699 |
| MiniRocket | 0.9440 | 0.6302 ± 0.1595 | 0.3138 |
| SpecTemp-5A | 0.9048 | 0.8201 ± 0.0191 | 0.0846 |
| SpectralOnly | 0.9265 | 0.5564 ± 0.0338 | 0.3701 |
| TS2Vec | 0.8615 | 0.6733 ± 0.0192 | 0.1882 |
| TemporalOnly | 0.8805 | 0.0784 ± 0.0000 | 0.8021 |

## Level 2 — How does it happen?

Per-band importance (`h1_band_importance.png`) shows which channels each method depends on. Methods with concentrated importance (one or two bands carrying most of the F1 budget) are fragile to losing those specific bands.

## Level 3 — Why does it happen?

Three mechanisms can produce missing-band robustness: (A) training-time mask exposure, (B) architectural inductive bias on the band axis, (C) data-side redundancy. The L2 evidence helps disambiguate these.
