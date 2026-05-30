# H5 — The Modality Hypothesis (cross-modality)

## Level 1 — Method × dataset F1 table

| Method | crowdsourced | stew | opportunity | pamap2 | timesen2crop | tiselac |
|---|---|---|---|---|---|---|
| JointCNN | 0.8482 | 0.8228 | 0.8983 | 0.9424 | 0.5613 | 0.7375 |
| MiniRocket | 0.9989 | 0.9625 | 0.9326 | 0.9841 | 0.8133 | 0.8224 |
| SpecTemp-5A | 0.7821 | 0.8055 | 0.9132 | 0.9557 | 0.7782 | 0.7309 |
| SpectralOnly | 0.7921 | 0.7952 | 0.9241 | 0.9762 | 0.6019 | 0.7145 |
| TS2Vec | 0.8026 | 0.7898 | 0.8532 | 0.9041 | 0.4196 | 0.7090 |
| TemporalOnly | 0.7730 | 0.7812 | 0.8795 | 0.9508 | 0.7451 | 0.7445 |

## Level 2 — Within-modality vs across-modality consistency

- **Within-modality** rank correlation (n=3 pairs): 0.810 ± 0.097
- **Across-modality** rank correlation (n=12 pairs): 0.433 ± 0.237

**The Modality Hypothesis is supported.** Method rankings are more consistent within a modality than across modalities, indicating that the optimal SSL strategy depends on modality-level structure.

## Level 3 — Practitioner guidance

Best method per modality (averaged over datasets in that modality):

| Modality | Best method | Avg F1-macro |
|---|---|---|
| EEG | MiniRocket | 0.9807 |
| HAR | MiniRocket | 0.9583 |
| SATELLITE | MiniRocket | 0.8179 |

**Why these patterns emerge.** Modalities differ along three axes that interact with SSL inductive biases: (a) sequence length T, (b) channel count B, and (c) the structure of redundancy between channels. EEG has medium T with spatially-correlated channels; HAR has short T with high channel count; satellite has variable T with relatively few but informative bands. The method × modality table reveals how these axes shape which inductive bias pays off.
