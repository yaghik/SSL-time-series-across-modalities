# H4 — Temporal corruption robustness (tiselac)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.7150 | 0.6523 ± 0.0309 | 0.0627 |
| MiniRocket | 0.8190 | 0.2206 ± 0.0259 | 0.5984 |
| SpecTemp-5A | 0.7239 | 0.4921 ± 0.0136 | 0.2317 |
| SpectralOnly | 0.6905 | 0.4191 ± 0.0036 | 0.2714 |
| TS2Vec | 0.7027 | 0.3336 ± 0.0553 | 0.3691 |
| TemporalOnly | 0.7211 | 0.4999 ± 0.0416 | 0.2212 |

## Level 2 — How does it happen?

Time-segment importance reveals *where* in the sequence each method extracts its signal. A method that depends primarily on the early segment is fragile to early-segment corruption; a method that depends uniformly across the sequence is robust. See `h4_segment_importance.png`.

## Level 3 — Why does it happen?

Temporal models with learned timestep mask tokens (TemporalOnly, SpecTemp-5A, JointCNN) degrade gracefully under random time-drop because the corruption pattern is in-distribution from training. SpectralOnly applies mean-pooling over time at extraction, with no learned time mask token — under random missingness it absorbs the corruption as long as the missing fraction is small, but contiguous corruption removes a coherent block of evidence.

TS2Vec is intermediate: its hierarchical contrastive objective gives some implicit invariance to local temporal noise, but it has no mechanism to identify "this timestep is missing" — it simply processes zero-valued inputs as if they were real, which biases its full-series pooling.
