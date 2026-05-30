# H3 — Geometry (opportunity)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.8983 | 0.8750 | -0.0233 | -0.0021 | 0.1638 |
| MiniRocket | 0.9326 | 0.9036 | -0.0290 | -0.0419 | 0.1029 |
| SpecTemp-5A | 0.9132 | 0.9291 | +0.0159 | 0.0291 | 0.1036 |
| SpectralOnly | 0.9241 | 0.9255 | +0.0013 | 0.0760 | 0.0996 |
| TS2Vec | 0.8532 | 0.9216 | +0.0684 | 0.0007 | 0.1126 |
| TemporalOnly | 0.8795 | 0.9074 | +0.0278 | -0.0010 | 0.1192 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
