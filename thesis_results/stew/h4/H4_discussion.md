# H4 — Temporal corruption robustness (stew)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.8268 | 0.7550 ± 0.0112 | 0.0718 |
| MiniRocket | 0.9642 | 0.6948 ± 0.0197 | 0.2694 |
| SpecTemp-5A | 0.8081 | 0.7132 ± 0.0052 | 0.0949 |
| SpectralOnly | 0.7931 | 0.3381 ± 0.0000 | 0.4550 |
| TS2Vec | 0.7896 | 0.7065 ± 0.0045 | 0.0831 |
| TemporalOnly | 0.7805 | 0.6896 ± 0.0065 | 0.0910 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
