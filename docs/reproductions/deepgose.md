# DeepGO-SE baselines (recipe `recipes/deepgose_baselines.yaml`)

Dataset `deepgo_se` (docs/datasets.md), targets from the bioRxiv text `txt/kulmanov2024_deepgose.txt`, Tables 1-3,
lines 320-321, 336-337, 378-379 (quoted in every target). Evaluation = `deepgo_eval` (deepgo2 `evaluate.py`).
Nothing was tuned and no tolerance changed. Training ran on IBEX GPUs, never on the workstation.

## Naive: 9 of 9 targets within tolerance
| aspect | Fmax obtained / paper | Smin | AUPR |
|---|---|---|---|
| MF | 0.321 / 0.321 | 14.559 / 14.568 | 0.179 / 0.180 |
| BP | 0.294 / 0.294 | 43.907 / 43.934 | 0.195 / 0.195 |
| CC | 0.620 / 0.620 | 11.877 / 11.879 | 0.490 / 0.490 |

Exact agreement also confirms the dataset (folds, labels, ontology, IC weights). Naive is `naive_deepgo`
(count / count of the most frequent term, as `naive.py`), not Eq. 5 of the paper (count / N_total).

## MLP on InterPro (the paper's "MLP" rows)
Single seed 0, deepgo2 `train_mlp.py` settings (Adam 1e-3, batch 37, 256 epochs, best validation BCE kept, no LR schedule,
LayerNorm, dropout 0.1). The no-schedule finding matters for the DeepGOZero MLP investigation (tasks/notes-mlp.md):
deepgo2's trainer has none and reaches the published MF numbers.

| aspect | Fmax obtained / paper | Smin | AUPR |
|---|---|---|---|
| MF | 0.480 / 0.484 (pass) | 12.667 / 12.650 (pass) | 0.421 / 0.441 (**miss 0.020**) |
| BP, CC | pending, see "Not finished" | | |

**AUPR miss.** Same cause as DeepGOZero (docs/reproductions.md): `evaluate.py` scores a dense vector, so threshold 0
predicts all 6,851 terms for every protein (precision 0.0016, recall 1.0); our sparse matrix starts at precision 0.093,
recall 0.753. `tests/integration/probe_aupr_deepgose.py` substitutes that one point: AUPR 0.4325, remaining miss
0.0085 (> 0.005). The rest is not explained yet; a seed check (`recipes/deepgose_mlp_seeds.yaml`, seeds 1 and 2) is
queued to show how large the training noise is.

## MLP on ESM2 (no paper target), `mlp_esm2`
| aspect | Fmax | Smin | AUPR | for scale: DeepGO-SE in the paper (Fmax) |
|---|---|---|---|---|
| MF | 0.542 | 11.963 | 0.517 | 0.554 |
| BP | 0.421 | 39.864 | 0.383 | 0.432 |
| CC | 0.714 | 9.675 | 0.707 | 0.721 |

## DiamondScore (no paper target: the paper excludes similarity methods, Methods 3.7)
DIAMOND 2.1.11 `--more-sensitive`, test vs train+valid; Fmax with e-value <= 1e-3: 0.007 / 0.017 / 0.050 (MF/BP/CC);
with e-value <= 10: 0.169 / 0.120 / 0.231. Test proteins with a hit at e <= 1e-3: 21 of 2,845, 73 of 3,275, 123 of 4,221
(the authors grouped with DIAMOND 2.0.9, so `--more-sensitive` finds a few more); some pairs are 100 % identical
(identical sequences in different groups). The split does what the paper says: similarity transfer fails.

## Not finished
Table 6 resolved in docs/datasets.md. neXtProt (Tables 4-5) not converted (pickles contain torch tensors).
