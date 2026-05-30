# H3 — Geometry (timesen2crop)

## Level 1 — Does it happen?

| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |
|---|---|---|---|---|---|
| JointCNN | 0.5613 | 0.4591 | -0.1022 | -0.0298 | 0.4298 |
| MiniRocket | 0.8133 | 0.4697 | -0.3436 | -0.0830 | 0.4163 |
| SpecTemp-5A | 0.7782 | 0.5953 | -0.1830 | -0.0189 | 0.2739 |
| SpectralOnly | 0.6019 | 0.4719 | -0.1300 | -0.0644 | 0.3830 |
| TS2Vec | 0.4196 | 0.4988 | +0.0792 | -0.0143 | 0.3621 |
| TemporalOnly | 0.7451 | 0.5447 | -0.2005 | -0.0354 | 0.3279 |

## Level 2 — How does it happen?

Linear CKA between methods (`h3_cka.png`) shows which methods learn qualitatively similar representations. High off-diagonal CKA = similar geometries — typically expected between SpecTemp-5A and TemporalOnly because they share the temporal CNN backbone. Low CKA across all pairs would indicate idiosyncratic representation.

t-SNE plots (`h3_tsne.png`) show the same evidence visually: tight class clusters indicate strong local geometry; spread-out clusters with linear separators indicate strong global separability.

## Level 3 — Why does it happen?

A large positive KNN−LR gap means embeddings have clear local neighbourhoods but no clean global linear structure. This typically arises from contrastive objectives that pull positives close without organising the wider embedding space. A small or negative gap (LR > KNN) indicates linear separability dominates — common in objectives that disperse classes more uniformly.

The relative positions of methods on these axes reveal what each inductive bias buys: local cluster tightness vs global linear separability are not the same property and should not be conflated.
