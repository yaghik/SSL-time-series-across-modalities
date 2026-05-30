# Pre-registration

This document records the hypotheses, predicted outcomes, evaluation protocol, and
analysis plan **before** the final cross-modality results were interpreted. The study
is assessed as a pre-registered design: supported and unsupported predictions carry
equal weight, and an unsupported hypothesis is treated as evidence rather than failure.

The split (80/10/10), the split seed (`SPLIT_SEED=42`), the corruption rates, the label
fractions, the seed counts, and the analysis scripts (`h1.py`-`h5.py`, `a1.py`-`a4.py`)
were all fixed in advance.

## Fixed experimental settings

| Item                  | Value                                                          |
|-----------------------|----------------------------------------------------------------|
| Training seeds        | 0, 1, 2                                                        |
| Data split            | 80 / 10 / 10 train / validation / test, stratified by class    |
| Split seed            | 42 (fixed across all training seeds)                          |
| Embedding dimension   | 128 for all SSL methods; ~9,996 for MiniRocket                 |
| Linear probe          | logistic regression, C tuned on validation, refit on train+val |
| KNN probe             | k = 5, cosine distance                                         |
| Corruption rates      | 10%, 20%, 30%, 50% (band drop for H1; time drop for H4)        |
| Corruption modes      | random and contiguous                                          |
| Corruption seeds      | 5 per (rate, mode)                                             |
| Headline metric       | macro-F1 (all datasets are class-imbalanced)                   |

## Hypotheses

### H1 - Missing-band robustness
Models that learn band relationships (SpectralOnly, JointCNN, SpecTemp-5A) are more
robust than band-blind models when input bands are dropped at evaluation, because they
train with random band masking. **Prediction rejected if** band-aware methods degrade
as much as, or more than, the band-blind TS2Vec.

### H2 - Low-label efficiency
SSL representations need fewer labelled examples to reach strong downstream performance,
because pretraining organises the embedding space before any labels are used. Measured
by the ratio F1 @ 1% / F1 @ 100% and the 1-10% slope. **Prediction rejected if**
MiniRocket matches or beats all SSL methods at low label fractions.

### H3 - Embedding geometry
Different SSL methods organise their embedding space differently. The KNN-LR gap
(nearest-neighbour minus linear-probe F1) separates local clustering from global linear
separability; contrastive methods are expected to show large positive gaps.
**Prediction rejected if** all SSL methods produce similar geometry.

### H4 - Temporal-corruption robustness
Time-aware methods (TemporalOnly, TS2Vec, SpecTemp-5A) are more robust than the
band-focused SpectralOnly when timesteps are dropped at evaluation.
**Prediction rejected if** SpectralOnly degrades as little as the temporal methods.

### H5 - Modality-dependent behaviour
The best SSL strategy depends on the modality. Method rankings should agree more
strongly within a modality (Spearman rank correlation) than across modalities.
**Prediction rejected if** within-modality rank correlation is no higher than
across-modality, or if a single method wins all six datasets.

## Ablations

### A1 - Band-mask exposure (mechanism for H1)
Add random band masking to TemporalOnly's pretraining and re-run the H1 band-drop
sweep. A large reduction in degradation supports training-time mask exposure as the
causal driver of band robustness.

### A2 - Band-axis depth (mechanism for H1)
Replace SpectralOnly's 8-layer band-axis CNN with a 2-layer version. A large increase
in degradation supports band-axis architectural depth as a contributing mechanism,
independent of mask exposure.

### A3 - Projection-head removal
For each custom method, probe the pre-projection embedding (encoder output) versus the
post-projection embedding (after the SSL projection head). A consistent advantage for
pre-projection replicates the projection-head effect reported for visual SSL.

### A4 - MiniRocket capacity control
Refit MiniRocket with the kernel count chosen so its feature dimension is close to the
128-dim SSL embeddings, then re-run H2 and H3 for that variant. This separates whether
MiniRocket's advantage comes from feature *count* or feature *quality*.

## Analysis plan

Each hypothesis is examined at three depths: a headline outcome (does the predicted
effect occur), diagnostic probes (per-band importance, time-segment importance, linear
CKA, embedding geometry), and a mechanism discussion linking the evidence to three
candidate explanations: training-time mask exposure, architectural inductive bias, and
data-side channel redundancy. Results are reported as mean +/- standard deviation across
the three training seeds (and five corruption seeds where applicable).
