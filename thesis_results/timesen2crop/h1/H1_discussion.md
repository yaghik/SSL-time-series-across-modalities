# H1 — Missing-band robustness (timesen2crop)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.5369 | 0.4480 ± 0.0615 | 0.0889 |
| MiniRocket | 0.8125 | 0.0570 ± 0.0429 | 0.7555 |
| SpecTemp-5A | 0.7571 | 0.2239 ± 0.0803 | 0.5332 |
| SpectralOnly | 0.6007 | 0.0879 ± 0.0421 | 0.5128 |
| TS2Vec | 0.4147 | 0.0583 ± 0.0243 | 0.3564 |
| TemporalOnly | 0.7075 | 0.0094 ± 0.0000 | 0.6981 |

## Level 2 — How does it happen?

Per-band importance (`h1_band_importance.png`) shows which channels each method depends on. Methods with concentrated importance (one or two bands carrying most of the F1 budget) are fragile to losing those specific bands.

## Level 3 — Why does it happen?

Three mechanisms can produce missing-band robustness: (A) training-time mask exposure, (B) architectural inductive bias on the band axis, (C) data-side redundancy. The L2 evidence helps disambiguate these.
