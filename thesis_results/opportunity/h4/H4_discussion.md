# H4 — Temporal corruption robustness (opportunity)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.9008 | 0.8508 ± 0.0030 | 0.0500 |
| MiniRocket | 0.9394 | 0.6556 ± 0.0308 | 0.2839 |
| SpecTemp-5A | 0.9136 | 0.6245 ± 0.0133 | 0.2891 |
| SpectralOnly | 0.9290 | 0.0881 ± 0.0025 | 0.8409 |
| TS2Vec | 0.8555 | 0.8115 ± 0.0068 | 0.0441 |
| TemporalOnly | 0.8782 | 0.7395 ± 0.0082 | 0.1387 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
