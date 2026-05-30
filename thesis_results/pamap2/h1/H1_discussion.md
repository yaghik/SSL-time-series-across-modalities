# H1 — Missing-band robustness (pamap2)

## Level 1 — Does it happen?

| Method | F1 clean | F1 @50% (random) | Degradation |
|---|---|---|---|
| JointCNN | 0.9424 | 0.5648 ± 0.0765 | 0.3776 |
| MiniRocket | 0.9841 | 0.3661 ± 0.1719 | 0.6179 |
| SpecTemp-5A | 0.9557 | 0.6690 ± 0.0547 | 0.2867 |
| SpectralOnly | 0.9762 | 0.7371 ± 0.1393 | 0.2391 |
| TS2Vec | 0.9041 | 0.5358 ± 0.0699 | 0.3682 |
| TemporalOnly | 0.9508 | 0.0143 ± 0.0000 | 0.9365 |

## Level 2 — How does it happen?

Per-band importance (drop one band at a time) reveals which inputs each method relies on. Methods with concentrated importance are fragile under random drops; methods with distributed importance remain functional even when half the bands are removed. See `h1_band_importance.png`.

Method-method agreement on band importance (`h1_method_agreement.png`) reveals whether different SSL strategies discover the same underlying signal structure (high Spearman ρ) or learn different things (low ρ).

Importance entropy vs degradation (`h1_entropy_vs_robustness.png`) tests the bridge from L2 to L3: methods with more distributed band reliance should degrade less.

## Level 3 — Why does it happen?

Three mechanisms can plausibly explain the H1 result:

**Mechanism A — Trained mask-token exposure.** Custom models (SpectralOnly, JointCNN, SpecTemp-5A) were trained with random band masking, so the mask token at inference is in-distribution. TS2Vec was trained without any masking exposure — zero-fill at inference is out-of-distribution, leading to catastrophic degradation. **Note on TemporalOnly:** its mask token replaces *entire timesteps*, not bands, and the model was trained only with timestep masking. Under band corruption we apply the mask token at every timestep (Option B convention), giving the model an in-distribution but information-poor input. Severe degradation here is expected and supports the argument that band-level inductive bias is what matters for H1.

**Mechanism B — Architectural inductive bias.** SpectralOnly convolves over the band dimension; even when a band is masked, neighboring bands' features inform the prediction through the receptive field. TemporalOnly mixes bands only at the input projection, then convolves over time — corruption at the input propagates uniformly downstream.

**Mechanism C — Data-side band redundancy.** Modalities differ in how redundant their bands are. EEG channels are spatially correlated; satellite spectral bands may be more complementary. The H5 cross-modality analysis tests whether this third mechanism also explains why H1 holds more strongly on some modalities.
