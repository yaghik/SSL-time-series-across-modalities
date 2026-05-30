# H4 — Temporal corruption robustness (crowdsourced)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.8479 | 0.3348 ± 0.0000 | 0.5131 |
| MiniRocket | 0.9992 | 0.7098 ± 0.0036 | 0.2894 |
| SpecTemp-5A | 0.7788 | 0.3370 ± 0.0018 | 0.4419 |
| SpectralOnly | 0.7934 | 0.3355 ± 0.0011 | 0.4580 |
| TS2Vec | 0.7984 | 0.6382 ± 0.0088 | 0.1601 |
| TemporalOnly | 0.7689 | 0.7388 ± 0.0073 | 0.0300 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
