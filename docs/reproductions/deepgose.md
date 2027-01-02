# DeepGO-SE

The [training recipe](../methods.md#fit-a-new-ensemble) now covers member training and validation-based selection. The [validation record](../../reports/recipe-validation.md) distinguishes a new build, a training check and scoring with the released ensemble.

## Swiss-Prot ensemble

The [released-weight recipe](../methods.md#deepgo-se) reproduces all 12 selected [journal](https://www.nature.com/articles/s42256-024-00795-w) scores within the library's absolute tolerances of 0.05 for minimum semantic distance and 0.005 for the three bounded scores. The [full results](../../reports/deepgose-ensemble.json) preserve unrounded values. Each pair below gives the library score followed by the published value.

| Measure | Molecular function | Biological process | Cellular component |
|---|---:|---:|---:|
| Best F1 | 0.55486 / 0.554 | 0.42852 / 0.432 | 0.72026 / 0.721 |
| Minimum semantic distance | 11.65022 / 11.681 | 39.38686 / 39.419 | 9.50883 / 9.499 |
| Precision–recall area | 0.55404 / 0.552 | 0.39929 / 0.401 | 0.72947 / 0.730 |
| Mean term ROC area | 0.87627 / 0.874 | 0.86539 / 0.864 | 0.91348 / 0.914 |

The [published predictor](https://github.com/bio-ontology-research-group/deepgo2/blob/58bb521c4199119f5410c55e6bd643077b85cfad/predict.py) fixes six members per branch. The model takes 2,560-dimensional ESM2 vectors from the Swiss-Prot release. The library imports the residual network, supervised class centres and radii, and the final relation. It propagates each member's scores to ancestor terms before averaging. Ranking uses the entire matrix for terms with positive and negative examples. Protein metrics use the 101 original thresholds including the dense zero point.

The [ensemble evaluation script](https://github.com/bio-ontology-research-group/deepgo2/blob/58bb521c4199119f5410c55e6bd643077b85cfad/evaluate_entailment.py#L35-L89) reads neXtProt member files even when the user asks for the Swiss-Prot test set. The recipe runs inference on the explicit Swiss-Prot test split throughout. The [archive correction](../../reports/score-discrepancies.md#deepgo-se-released-ensemble) is necessary for cellular component. Fresh ensemble training and neXtProt evaluation remain unverified.

## Independent checks

With the data directory from the [recipe instructions](../methods.md#deepgo-se), run the following from the source checkout. The comparison executes reference code from a pinned upstream commit. Use a trusted checkout containing both revisions.

```bash
repo="$root/deepgo2"
git clone https://github.com/bio-ontology-research-group/deepgo2.git "$repo"
for aspect in mf bp cc; do
  OMP_NUM_THREADS=2 python benchmarks/deepgose_parity.py "$repo" "$root" "$aspect"
done
git -C "$repo" show 46f346fd6f7f1b6f35f91917fe3c2e1de4dc2c34:deepgo/data.py > "$root/historical.py"
git -C "$repo" show 58bb521c4199119f5410c55e6bd643077b85cfad:deepgo/data.py > "$root/repaired.py"
python benchmarks/deepgose_interpro.py "$root/dataset" "$root/historical.py" "$root/repaired.py"
```

All 18 members had [zero maximum absolute difference](../../reports/deepgose-archive.json) across all terms on the first 32 test proteins per branch. The InterPro check reconstructs lists of known domains from the library view and compares how the two upstream loaders encode those lists. It tests the assignment step independently of vocabulary construction. The historical version returned empty vectors on every test row. This affects the separate domain baseline. The ensemble uses ESM2.

## Preprint baselines (`recipes/deepgose_baselines.yaml`)

The journal article changed the InterPro baseline and added ESM2. See the [version comparison](../../reports/score-discrepancies.md) for results against the journal tables.

Dataset `deepgo_se` (docs/datasets.md), targets from the bioRxiv text `txt/kulmanov2024_deepgose.txt`, Tables 1-3,
lines 320-321, 336-337, 378-379 (quoted in every target). Evaluation = `deepgo_eval` (deepgo2 `evaluate.py`).
Nothing was tuned and no tolerance changed. Training ran on IBEX GPUs, never on the workstation.

## Naive: 9 of 9 targets within tolerance
| aspect | Fmax obtained / paper | Smin | AUPR |
|---|---|---|---|
| MF | 0.321 / 0.321 | 14.559 / 14.568 | 0.180 / 0.180 |
| BP | 0.294 / 0.294 | 43.907 / 43.934 | 0.195 / 0.195 |
| CC | 0.620 / 0.620 | 11.877 / 11.879 | 0.490 / 0.490 |

Naive is `naive_deepgo`
(count / count of the most frequent term, as `naive.py`), not Eq. 5 of the paper (count / N_total).

## MLP on InterPro (the paper's "MLP" rows)
The authors' dense threshold-zero rule is active. The InterPro baseline matches four of
nine targets with seed 0. The Naive scores bring the total to 13 of 18.

| Category | Fmax, ours / paper | Smin, ours / paper | AUPR, ours / paper |
|---|---|---|---|
| MF | 0.480 / 0.484 | 12.667 / 12.650 | **0.433 / 0.441** |
| BP | **0.336 / 0.350** | **42.631 / 42.059** | **0.289 / 0.303** |
| CC | 0.621 / 0.623 | **11.731 / 11.584** | 0.627 / 0.622 |

Bold pairs miss the original tolerance. Correcting the zero point moved MF AUPR from 0.421
to 0.433. Two additional training seeds produced MF Fmax of 0.476 and 0.473 against 0.484.
The BP discrepancy remains unexplained. The authors' code averages validation loss across batches,
whereas these earlier baseline fits weighted each batch by its number of examples. The ensemble recipe explicitly selects per-batch averaging. Both choices selected epoch 1 in each of the three ORIX runs.

## MLP on ESM2 (no preprint target), `mlp_esm2`

These exploratory numbers used the earlier sparse convention.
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
