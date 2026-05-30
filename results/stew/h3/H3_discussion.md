# H3 — Geometry (stew)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.8228 | 0.7818 | -0.0410 | 0.0589 | 0.2526 |
| MiniRocket | 0.9625 | 0.9251 | -0.0374 | 0.0156 | 0.0541 |
| SpecTemp-5A | 0.8055 | 0.8321 | +0.0267 | 0.0386 | 0.1941 |
| SpectralOnly | 0.7952 | 0.8712 | +0.0760 | 0.0256 | 0.0992 |
| TS2Vec | 0.7898 | 0.9438 | +0.1540 | 0.0588 | 0.0061 |
| TemporalOnly | 0.7812 | 0.7699 | -0.0114 | 0.0163 | 0.2471 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
