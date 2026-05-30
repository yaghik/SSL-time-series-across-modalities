# H1 — Missing-band robustness (tiselac)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.7150 | 0.4920 ± 0.1119 | 0.2230 |
| MiniRocket | 0.8190 | 0.2338 ± 0.0824 | 0.5852 |
| SpecTemp-5A | 0.7239 | 0.1755 ± 0.0200 | 0.5484 |
| SpectralOnly | 0.6905 | 0.0675 ± 0.0632 | 0.6229 |
| TS2Vec | 0.7027 | 0.1215 ± 0.0553 | 0.5811 |
| TemporalOnly | 0.7211 | 0.0284 ± 0.0000 | 0.6927 |

## Level 2 — How does it happen?

Per-band importance (`h1_band_importance.png`) shows which channels each method depends on. Methods with concentrated importance (one or two bands carrying most of the F1 budget) are fragile to losing those specific bands.

## Level 3 — Why does it happen?

Three mechanisms can produce missing-band robustness: (A) training-time mask exposure, (B) architectural inductive bias on the band axis, (C) data-side redundancy. The L2 evidence helps disambiguate these.
