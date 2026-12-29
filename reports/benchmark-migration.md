# Benchmark migration checks, 29 December 2026

All 58 experiment and supporting recipe files now reference shared benchmark definitions. The comparison against commit `466469f` found no changes in model or scoring settings. The [machine-readable report](benchmark-migration.json) lists the datasets, input checks, target values and measured scores.

## What was rebuilt

- The 24 standard recipes expand to their previous configurations. They share 17 benchmark definitions, plus a separate DeepFRI EC definition. All 18 builds passed verification. The six underlying builders use the existing resource snapshots.
- Nine dataset configurations were regenerated from the pinned resources. Eight matched the earlier caches directly. For the ninth, DeepFRI with the default search worker count, the comparison used the existing eight-worker cache. Protein IDs, label matrices, vocabularies, ontology hashes, folds and view comparisons all matched. Embedding comparisons checked encoder and sequence keys. They did not recompute the vectors.
- The 30 method recipes and four supporting files differ only by a benchmark reference. All 23 specialized definitions built from the local published or previously prepared inputs. The [source locks](../benchmarks/datasets/sources.json) cover 436 file references, counting shared files once per definition.
- Fifteen specialized definitions perform extra preparation or checks, ranging from reading input dimensions to recreating a search. Eight preserve ready-made files by checksum. These are the DeepEC example, two DeepFRI GearNet inputs, PFresGO, ProtNote, PU-GO, DeepGO-SE and DeepGOZero. They require those files to remain available. The example and sample sets have narrower coverage than the corresponding papers.

## What was compared again

| Check | Scope | Result |
|---|---|---|
| DeepGOPlus baselines | 27 published targets | All passed |
| DeepGOZero sequence transfer | 9 published targets | All passed |
| [goPredSim](gopredsim-cafa3.json) | Fresh search, 3,328 queries | Identical score file |
| [ProtNote](protnote-released.json) | Five saved runs | Identical score file, both targets passed |
| Blast2GO and Wei2GO | 490 validation queries, molecular function | Both prediction files identical |
| DeepGO | Nine prepared arrays | All values identical |
| FastSinkSource | Five files from the original archive | Byte-identical |
| TALE | Filtered training rows for three branches | All identical |
| DeepFRI 2 | Three training, validation and test sets | All nine lists and the GO graph extracted |

The 36 baseline targets passed both from the rebuilt dataset cache and from separately frozen benchmark directories. Maximum absolute score differences were 1.78 × 10⁻¹⁵ for DeepGOPlus and 1.11 × 10⁻¹⁶ for DeepGOZero. Equality to the last bit would have failed because of floating-point rounding.

TALE shares 7 molecular-function, 15 biological-process and 14 cellular-component accessions between its folds, with zero identical sequences across the folds. The original and filtered protocols remain separate. DeepGO retains the archived labels even where graph propagation yields different ancestors. The DeepFRI 2 check covers identifiers and the graph. Its original held-out structures remain a separate requirement.

The regular test suite passed 799 tests with 47 slow or GPU tests excluded. Seven additional real-data checks passed, including the published DeepGOPlus outputs, its historical checkpoint and metric discrepancies, and the CLEAN, TALE and PFresGO controls. No fresh neural training was performed in this migration. Consult the [library status](library-status.md) for previous training results and unresolved discrepancies.

## Repeat the checks

See the [benchmark guide](../docs/benchmarks.md) for build and run commands. To compare two complete standard dataset caches, run the following from the repository root. Both directories must use the same snapshot and library cache version. A missing or differing entry fails the comparison.

```bash
python benchmarks/compare_datasets.py "$PREVIOUS_CACHE" "$REBUILT_CACHE"
python -m pytest -q -m 'not slow and not gpu'
```

The three upstream controls need the corresponding Git objects in local repositories. Point `CLEAN_REPO`, `TALE_REPO` and `PFRESGO_REPO` at those checkouts. Set `PROTFUNC_DATA` to the snapshot and prediction cache. The historical DeepGOPlus check needs the existing CNN predictions.

```bash
PROTFUNC_NO_TRAIN=1 python -m pytest -q -m slow tests/integration/test_benchmark_controls.py tests/integration/test_real_recipes.py
```
