# Report: official CAFA3 reproduction (branch wp/cafa3official)

## Result
Official Naive and BLAST baselines, scored with `cafa_eval` in CAFA3 conventions: **NK 10/24 and LK 5/24 cells
within tolerance** (0.005 Fmax, 0.05 Smin; nothing loosened). Full table, misses and causes:
`docs/reproductions/cafa3official.md`. Protocol comparison (task 3) is in the same file.

## Built
* Dataset `cafa3_official` (`python/deepgolab/datasets/cafa3_official.py`, `snapshots/cafa3_official.yaml`: figshare
  supplement, training data, `go_cafa3.obo`, BLAST+ 2.2.29, all pinned with sha256). NK/LK/NK+LK splits, per-aspect
  leaf-only truth, `hits:blast` and `hits:diamond` views. Compared with the DeepGOPlus copy: truth and Swiss-Prot file are
  identical; its 3,328 targets equal the union of the official lists up to one id swap (T2089630000462 /
  T2089630003090). Params `blast_self_hits` (self hits removed as in the authors' `pfp_importblastp.m`).
* `python/deepgolab/tools/blast.py`: BLAST+ wrapper (not in `tools.__all__`).
* Recipes `cafa3official_baselines_{nk,lk}.yaml` (24 sourced targets each), `comparisons/cafa3official_deepgoplus_baselines_{nk,lk,nklk}.yaml` (in a subdirectory because they carry no published targets and the schema test requires targets in every top-level recipe).
* Docs: `docs/datasets.md` section, `docs/reproductions/cafa3official.md`.
* Tests: `tests/cafa3official/` (4 fast, 4 slow, one needs `PROTFUNC_BLAST_BIN`).

## Changes in other parts
* `run.py`: `mode: partial` for `cafa_eval` blocks (helper `_covered_only`), `cafa_eia` weights branch. Additive.
* `recipe.py`: `WeightSpec.kind` gained `"cafa_eia"`. `_recipe/weights.py`: `cafa2_eia` (port of `pfp_eia`, natural log).
* `datasets/__init__.py`: import and lockfile entry.
* No edits to the forbidden files. None needed there.

## Misses (cause in the write-up)
Naive full Fmax (unexplained official coverage 93-97 %); MF Smin (IA estimated from a larger annotation set,
unverified); BLAST MF Fmax -0.03 (cause not found); small BP/CC Smin and LK BLAST differences (0.005-0.01).

## Hazards found
* Prediction cache key of the runner does not contain the hit-table content or dataset params. After changing
  `blast_self_hits` a rerun returned stale numbers until `--force`. Not changed (in `run.py` `run_predictor`
  `key_common`); suggestion: add the hit view's meta/hash.
* `tests/neural` cannot be collected here: `torch` is not installed in `.venv` (not my change). Excluded from the run.

## Not done
Official Naive coverage subsets, 2017 training data and the larger IA annotation set (not published/too large); species rows
of the sheets as targets; the meaning of `U` in BN7U/BB7U; the 1,137 vs 1,101 MF count of DeepGOPlus.

## Deviations and decisions
* Self hits removed by identical sequence, not by id (benchmark ids differ from accessions). Principled from the authors' code,
  not tuned; it raised LK BP BLAST Fmax from 0.352 to 0.254 (sheet 0.248).
* Float32 threshold grid in the recipes so identity exactly at a threshold counts as in MATLAB.
* Targets from the sheets, since the paper prints the baselines only in figures.

## Cost
Dataset build ~16 s; BLAST+ of 3,328 queries against 66,841 sequences 34 min at 8 threads (cached).

## Test output
Full run (`pytest -q tests --ignore=tests/neural`, with PROTFUNC_DATA and PROTFUNC_BLAST_BIN set), first pass:
`7 failed, 293 passed, 5 skipped in 659.81s`. Then I fixed what was mine (target sources now name
`txt/zhou2019_cafa3.txt`; the three target-less comparison recipes moved to `recipes/comparisons/`) and reran
`tests/cafa3official tests/recipes tests/integration`: `2 failed, 63 passed in 119.06s`.
The 2 remaining failures are not mine: `test_the_committed_recipes_validate[path3]` and
`test_deepgozero_baselines_match_except_the_documented_differences` need predictor `neural`, which needs `torch`
(not installed in `.venv`; `tests/neural` also cannot be collected). The whole suite is therefore NOT green here.
`ruff check` on my files: all checks passed (the repo as a whole has 143 findings in other files).
