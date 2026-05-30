# H1 — Missing-band robustness (stew)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.8228 | 0.3407 ± 0.0043 | 0.4821 |
| MiniRocket | 0.9625 | 0.4159 ± 0.0952 | 0.5465 |
| SpecTemp-5A | 0.8055 | 0.3649 ± 0.0202 | 0.4406 |
| SpectralOnly | 0.7952 | 0.3381 ± 0.0000 | 0.4571 |
| TS2Vec | 0.7898 | 0.4613 ± 0.1154 | 0.3285 |
| TemporalOnly | 0.7812 | 0.3285 ± 0.0000 | 0.4528 |

## Level 2 — How does it happen?

Per-band importance (drop one band at a time) reveals which inputs each method relies on. Methods with concentrated importance are fragile under random drops; methods with distributed importance remain functional even when half the bands are removed. See `h1_band_importance.png`.

Method-method agreement on band importance (`h1_method_agreement.png`) reveals whether different SSL strategies discover the same underlying signal structure (high Spearman ρ) or learn different things (low ρ).

Importance entropy vs degradation (`h1_entropy_vs_robustness.png`) tests the bridge from L2 to L3: methods with more distributed band reliance should degrade less.

## Level 3 — Why does it happen?

Three mechanisms can plausibly explain the H1 result:

**Mechanism A — Trained mask-token exposure.** Custom models (SpectralOnly, JointCNN, SpecTemp-5A) were trained with random band masking, so the mask token at inference is in-distribution. TS2Vec was trained without any masking exposure — zero-fill at inference is out-of-distribution, leading to catastrophic degradation. **Note on TemporalOnly:** its mask token replaces *entire timesteps*, not bands, and the model was trained only with timestep masking. Under band corruption we apply the mask token at every timestep (Option B convention), giving the model an in-distribution but information-poor input. Severe degradation here is expected and supports the argument that band-level inductive bias is what matters for H1.

**Mechanism B — Architectural inductive bias.** SpectralOnly convolves over the band dimension; even when a band is masked, neighboring bands' features inform the prediction through the receptive field. TemporalOnly mixes bands only at the input projection, then convolves over time — corruption at the input propagates uniformly downstream.

**Mechanism C — Data-side band redundancy.** Modalities differ in how redundant their bands are. EEG channels are spatially correlated; satellite spectral bands may be more complementary. The H5 cross-modality analysis tests whether this third mechanism also explains why H1 holds more strongly on some modalities.
