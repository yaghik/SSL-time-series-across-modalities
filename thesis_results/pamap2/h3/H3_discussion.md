# H3 — Geometry (pamap2)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.9424 | 0.9282 | -0.0142 | 0.0005 | 0.0546 |
| MiniRocket | 0.9841 | 0.9578 | -0.0263 | 0.0041 | 0.0344 |
| SpecTemp-5A | 0.9557 | 0.9794 | +0.0237 | 0.0451 | 0.0088 |
| SpectralOnly | 0.9762 | 0.9845 | +0.0083 | 0.1450 | 0.0057 |
| TS2Vec | 0.9041 | 0.9733 | +0.0693 | 0.0511 | 0.0146 |
| TemporalOnly | 0.9508 | 0.9664 | +0.0156 | 0.0111 | 0.0233 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
