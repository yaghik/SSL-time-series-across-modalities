# H3 — Geometry (crowdsourced)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.8482 | 0.9222 | +0.0740 | 0.1080 | 0.0390 |
| MiniRocket | 0.9989 | 0.9957 | -0.0033 | 0.0495 | 0.0008 |
| SpecTemp-5A | 0.7821 | 0.9203 | +0.1382 | 0.0706 | 0.0285 |
| SpectralOnly | 0.7921 | 0.9515 | +0.1594 | 0.0643 | 0.0117 |
| TS2Vec | 0.8026 | 1.0000 | +0.1974 | 0.0382 | 0.0000 |
| TemporalOnly | 0.7730 | 0.8457 | +0.0727 | 0.0159 | 0.0745 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
