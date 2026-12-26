# Report: DeepGOCNN / DeepGOPlus on CAFA3, and the InterPro MLP of DeepGOZero

Branch `wp/deepgoplus`, worktree `/mnt/data2/leechuck/protfunc-wt/deepgoplus`.

Two jobs were asked for: find out why the InterPro MLP of
`recipes/deepgozero_swissprot_baselines.yaml` missed all nine of its targets, and add a recipe
that reproduces the DeepGOCNN and DeepGOPlus rows of Table 2 of the DeepGOPlus preprint.  All
training was done on IBEX GPUs; this workstation only built data, evaluated predictions and ran
tests.

## What was built

| file | content |
|---|---|
| `recipes/deepgoplus_cafa3.yaml` | DeepGOCNN and DeepGOPlus on CAFA3; 18 targets from Table 2, lines 349-350 of the preprint text. One network over all 5,220 terms of all three aspects, DeepGOPlus as a per-aspect weighted sum tuned on the validation fold over the grid of `alphas.py`. |
| `tests/integration/probe_published_deepgoplus.py` | scores the authors' own `predictions.pkl` with our metric. Reproduces Table 2 line 349 exactly in all nine cells, which separates "our evaluation is right" from "our training is right". |
| `tests/integration/probe_keras_weights_deepgoplus.py` | loads the authors' trained Keras weights (`model.h5`, read as plain HDF5) into our PyTorch DeepGOCNN and reproduces their predictions to 1.7e-6, which separates "our model is right" from "our training run is right". |
| `tests/integration/test_real_recipes.py` (3 new tests) | the probe's nine numbers, the weight transplant, and DiamondScore on CAFA3 unchanged under full-ontology propagation. |
| `tests/integration/mini_neural.py`, `tests/integration/test_neural_recipes.py` | a 60-protein three-aspect synthetic dataset and 7 fast tests for the three new schema options (joint fitting, cross-namespace propagation, honest validation scores for a component fitted on train+valid). |
| `tests/recipes/test_published_hyperparameters.py` | 4 tests that pin the committed recipes to the constants in the authors' code (dropout, schedule, batch size, epochs, Adam epsilon, alpha grid, propagation mode). |
| `scripts/cluster/protfunc_run.sbatch`, `scripts/cluster/README.md` | the sbatch wrapper and the once-per-cluster setup for running a recipe's training step on IBEX. |
| `docs/recipes.md` section "Running on a cluster" | how a recipe is trained remotely and evaluated here: the cache is content-addressed and machine-independent, so copying `cache/prediction/` back is enough. |

## Reproductions

Full tables and the investigations are in `docs/reproductions.md`.

RESULTS_PLACEHOLDER

## Changes in other parts

| part | change | test |
|---|---|---|
| `python/protfunc/metrics.py` | `_Aligned` and `_align_flat` aligned the ground truth onto the union of both term spaces with `missing="error"`, so a prediction holding a term the truth does not have raised `KeyError`. Full-ontology propagation always produces such terms. Both call sites now use `missing="empty"` for truth, prediction and `known`: a column missing from the truth is a label 0 (a false positive), a column missing from the prediction is a score 0. | `tests/metrics/test_prediction_subspace.py::test_prediction_on_more_terms_than_the_truth`, precision, recall and F computed by hand in the docstring |
| `python/protfunc/postprocess.py` | `Propagate` gained `full: bool = False`; with it the prediction is propagated into the whole ontology instead of into its own term space. Needed because `get_anchestors` crosses namespaces. | `tests/integration/test_neural_recipes.py`, both directions |
| `python/protfunc/combine.py` | `_Combiner.needs_validation`, `False` for a `weighted_sum` with a fixed `alpha`, so a recipe can combine without a validation fold. | `tests/integration/test_neural_recipes.py` |
| `python/protfunc/recipe.py` | three new `PredictorSpec` fields: `fit_scope` (`aspect` or `dataset`), `valid_fit_folds`, `terms` (`all` or `paper`). Each is documented with the line of the authors' code that makes it necessary. No public signature changed. | `tests/recipes/test_schema.py`, `tests/recipes/test_published_hyperparameters.py` |
| `python/protfunc/run.py` | joint (all-aspect) fitting behind `fit_scope: dataset`; a second fit of a predictor on `valid_fit_folds` so a combiner tuned on the validation fold sees honest component scores; per-predictor term source; the evaluation now keeps the row of the current aspect when a metric returns all three. | `tests/integration/test_neural_recipes.py` (7 tests) |
| `python/protfunc/nn/trainer.py` | `scheduler: multistep` with `scheduler_params`; `eps` on the Adam/AdamW optimiser (Keras uses 1e-7, torch 1e-8), default unchanged. | `tests/recipes/test_published_hyperparameters.py`, `tests/neural/test_predictor.py::test_adam_epsilon_is_configurable_and_defaults_to_torch` |
| `python/protfunc/nn/scorers.py` | `FlatScorer` gained `init: glorot_uniform`, the Keras `Dense` default; `nn.Linear`'s Kaiming-uniform weights and uniform bias are about twice the scale. | `tests/recipes/test_published_hyperparameters.py` |
| `python/protfunc/nn/predictor.py` | `describe()` now carries `fit_info`, so the per-epoch train and validation loss reach the run manifest and can be held against the authors' own `training.csv`. | `tests/neural/test_predictor.py::test_describe_carries_the_training_history` |
| `snapshots/cafa3_deepgoplus.yaml` | `predictions.pkl` added to the extracted members of `data-cafa.tar.gz`. | the probe fetches it |
| `recipes/deepgozero_swissprot_baselines.yaml` | the four MLP corrections below. | `tests/recipes/test_published_hyperparameters.py` |

## What is not done

NOTDONE_PLACEHOLDER
