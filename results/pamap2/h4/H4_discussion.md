# H4 — Temporal corruption robustness (pamap2)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.9391 | 0.8318 ± 0.0159 | 0.1074 |
| MiniRocket | 0.9845 | 0.2204 ± 0.0188 | 0.7641 |
| SpecTemp-5A | 0.9559 | 0.4616 ± 0.0198 | 0.4943 |
| SpectralOnly | 0.9778 | 0.3876 ± 0.0022 | 0.5903 |
| TS2Vec | 0.9068 | 0.7714 ± 0.0079 | 0.1354 |
| TemporalOnly | 0.9470 | 0.6797 ± 0.0082 | 0.2673 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
