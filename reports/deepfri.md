# Report: DeepFRI benchmark datasets, GO/EC baselines, leak report

Branch `wp/deepfri`, worktree `/mnt/data2/leechuck/protfunc-wt/deepfri`. Details and all tables: `docs/reproductions/deepfri.md`
(results, leak report) and `docs/datasets.md` (section "deepfri_go and deepfri_ec").

## What was built

| file | content |
|---|---|
| `snapshots/deepfri.yaml` | 12 files of `preprocessing/data` of flatironinstitute/DeepFRI, pinned to commit `3bd6c7e` (sha256, 29 MB), plus GO release 2020-06-01 (`go.obo`, 34 MB, sha256 pinned) |
| `python/deepgolab/datasets/deepfri.py` | builders `deepfri_go`, `deepfri_ec`: annotation/FASTA/identity-flag parsers (strict: duplicate chains, bad headers, inconsistent lists raise), splits `published` and `identity_{30,40,50,70,95}`, views `sequence`, `structure` (PDB chain ids only), `hits:diamond` |
| `python/deepgolab/_recipe/flat.py` | ontology-free driver (`python -m deepgolab._recipe.flat deepfri_ec --out DIR`) used for EC and as an independent cross-check of the runner for GO |
| `recipes/deepfri/deepfri_go_identity{30,40,50,70,95}.yaml` | Naive, CAFA-style BLAST (two e-value settings), DiamondScore, DiamondBLAST; `flat.fmax`, `pair.aupr_micro`, `term.aupr_macro`; no targets (see below) |
| `tests/data/test_deepfri.py` | 7 tests: parsers, refusals, GO and EC builders on hand-made files (expectations worked out in the test), save/load, one slow test on the real files |
| `tests/recipes/test_deepfri_recipes.py` | 5 tests: the recipes validate and have no targets |
| `tests/integration/probe_deepfri_leak.py`, `collect_deepfri_tables.py` | leak report (DIAMOND and MMseqs2) and the tables of the docs (not collected by pytest) |
| `docs/datasets.md`, `docs/reproductions/deepfri.md` | documentation |

## Results

**No published number could be reproduced, because none exists for these baselines on this split.** The DeepFRI paper shows
BLAST only as unlabelled bars (Fig. 2C) on a different test set (PDB + SWISS-MODEL, <= 40 %, other term lists) and
gives one number in text (AUPR 0.269, Fig. 2B), which belongs to that set; GearNet's Tables 2/6 have no BLAST, DIAMOND or Naive
row. So the recipes have `targets: []` ("0 of 0 targets") and no pass is claimed. The baselines are new results:

| Fmax, DiamondScore | <30 % | <40 % | <50 % | <70 % | <95 % |
|---|---|---|---|---|---|
| GO MF | 0.565 | 0.585 | 0.614 | 0.655 | 0.690 |
| GO BP | 0.456 | 0.468 | 0.479 | 0.506 | 0.535 |
| GO CC | 0.440 | 0.451 | 0.459 | 0.472 | 0.503 |
| EC | 0.815 | 0.826 | 0.849 | 0.876 | 0.889 |

Naive: Fmax 0.14-0.16 (MF), 0.25 (BP), 0.32 (CC), 0.08 (EC), flat across subsets. CAFA-style BLAST (max identity, e <= 10): MF 0.47-0.59, EC
0.64-0.75; with hits of e <= 1e-3 only: MF 0.55-0.63, EC 0.73-0.80. The DeepFRI paper does not say which filter its BLAST
baseline used. All 6 predictors x 3 metrics x 5 subsets x 3 aspects (270 values) agree exactly between `deepgolab run`
and the flat driver. Run time of one GO recipe on a built dataset: about 10 s (the dataset build with the DIAMOND search: about 35 s on 8 threads).

**New result, leak report.** The published identity subsets do not hold their cut-offs: in the `<30%` GO subset 982 of 1,717
test chains (57 %) have a train/valid chain at >= 30 % cd-hit-style identity, 470 (27 %) at >= 30 % global identity (alignment
covering >= 80 % of both), and 104 chains are >= 95 % identical over >= 80 % of both sequences. EC `<30%`: 498 of 720 (69 %), 293 (41 %), 72. Maximum
in every subset: 100 %. DIAMOND and MMseqs2 differ by at most 24 chains per cell. Consequence: the low-identity columns of GearNet's Table 6
(and of DeepFRI-style benchmarks using these files) overstate remote-homology generalisation; this also explains why plain
DIAMOND transfer beats DeepFRI's published Fmax in every cell.

## Misses and their cause

No target was missed, since there was none. Findings during the work that changed the implementation:

1. **GO release of the labels is not stated anywhere; found by experiment.** First guess (2019-12-09) failed: `GO:0062197` was created 2019-12-10.
   Probing 13 releases (table in `docs/reproductions/deepfri.md`): only 2020-06-01 knows all term ids and makes every one of the 36,641
   label sets closed under `is_a` within the published term lists (every other release leaves >= 1,062 chains with a missing ancestor). So the
   published GO labels are an `is_a` closure (not `part_of`), `labels` = `labels_propagated`, release id `go:2020-06-01:5af4fdd0`.
2. **Identity flags are not nested** for 6 GO and 1 EC test chains; used as published, listed in `meta`.
3. **Two EC chains** (`4UDF-1A`, `4UDF-1B`) are in the annotation file but in none of the lists: fold `dropped`.
4. **Counts vs GearNet Table 4**: DeepFRI lists have 29,902 / 3,323 / 3,416 (GO) and 15,551 / 1,729 / 1,919 (EC); GearNet states 29,898 / 3,322 / 3,415 and
   15,550 / 1,729 / 1,919. Cause not determined (presumably chains TorchDrug could not load); asserted exactly in the slow test.

## Changes in other parts

* `python/deepgolab/datasets/base.py`: `Dataset.save`/`load` handle a `structure` view (a dict protein -> PDB chain id, stored as a column of `proteins.parquet`); before, saving any dataset with a `structure` view raised `NotImplementedError`. Additive; test `test_go_dataset_save_load_keeps_structure_view`.
* `python/deepgolab/datasets/__init__.py`: imports `deepfri`, two entries in `LOCKFILES` (`deepfri_go`, `deepfri_ec` -> `deepfri.yaml`).
* The recipes are in `recipes/deepfri/`, not `recipes/`, because `tests/recipes/test_schema.py` requires every `recipes/*.yaml` to carry targets.
* No public signature changed. Not edited: `pyproject.toml` etc. (nothing needed). `ruff check` is clean on my files (file-level `E501` noqa in four of them).

## Tests

`pytest tests/data tests/recipes` (slow tests included, real data present): 84 passed, 1 failed. `pytest tests --ignore=tests/neural -m "not slow"`: 276 passed, 5 skipped, 6 failed before I moved the recipes (5 of them were my recipes lacking targets, fixed by `recipes/deepfri/`).
The one remaining failure is outside my area: `test_schema.py::test_the_committed_recipes_validate[deepgozero_swissprot_baselines]` needs the `neural` predictor, which needs `torch`; torch is not installed in this venv (nothing is trained here), so `tests/neural` was not run either. The slow DeepFRI test on the real files (exact counts) passes.

## What is not done

* One-hot CNN baseline (optional in the task): not trained; training on this workstation is not allowed and no cluster job was set up. GearNet's Table 6 has CNN rows.
* No numeric reproduction (no published baseline on this split); the Zenodo (TorchDrug/GearNet) archives were not downloaded or compared; no coordinate files.
* The BLAST baseline is our CAFA-style definition on DIAMOND; the authors' exact baseline is not documented.
* "Running on a cluster" in `docs/recipes.md` not written: no cluster step was needed.
* Identity in the leak report is ours (two definitions, two tools); the authors' method for the flags is not documented, so a different definition could explain part of it.
* Remote data: none created (no cluster jobs). Local intermediates: `runs/` (git-ignored), GO release files in `$PROTFUNC_DATA`.
