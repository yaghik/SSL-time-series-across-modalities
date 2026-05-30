# H4 — Temporal corruption robustness (timesen2crop)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.5369 | 0.5102 ± 0.0028 | 0.0267 |
| MiniRocket | 0.8125 | 0.1163 ± 0.0066 | 0.6962 |
| SpecTemp-5A | 0.7571 | 0.6118 ± 0.0053 | 0.1453 |
| SpectralOnly | 0.6007 | 0.1066 ± 0.0018 | 0.4941 |
| TS2Vec | 0.4147 | 0.1855 ± 0.0069 | 0.2291 |
| TemporalOnly | 0.7075 | 0.6828 ± 0.0028 | 0.0247 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
