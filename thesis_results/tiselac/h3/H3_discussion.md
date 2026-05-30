# H3 — Geometry (tiselac)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.7375 | 0.8097 | +0.0722 | 0.0171 | 0.1286 |
| MiniRocket | 0.8224 | 0.8503 | +0.0279 | 0.0030 | 0.0892 |
| SpecTemp-5A | 0.7309 | 0.8103 | +0.0794 | 0.0366 | 0.1274 |
| SpectralOnly | 0.7145 | 0.7598 | +0.0453 | 0.0707 | 0.1639 |
| TS2Vec | 0.7090 | 0.8414 | +0.1324 | 0.0238 | 0.0995 |
| TemporalOnly | 0.7445 | 0.8046 | +0.0601 | 0.0373 | 0.1377 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
