# Report: protein language model embeddings and embedding-based transfer

Branch `wp/embed`, worktree `/mnt/data2/leechuck/protfunc-wt/embed`.
Reproduction write-up: `docs/reproductions/embed.md`.  The workstation has no usable GPU, so every
embedding extraction and every training run was done on IBEX (`ssh ibex`, account `pi-hohndor`,
A100 nodes, scratch `/ibex/scratch/projects/c2014/protfunc_embed`).

## 1. What was built

| file | content |
|---|---|
| `python/protfunc/features/extract.py` | **new.** Bulk embedding extraction from a FASTA into an `EmbeddingStore`: resumable (`store.missing`, chunked flush), length-sorted, truncation counted, `--sample`/`--limit`, a `stats.json` with the model, its hub revision, throughput and the truncation written while the job runs.  Imports no Rust core, so a plain virtualenv on a cluster is enough. |
| `python/protfunc/features/plm.py` | `PLMEmbedding.model_revision()` (the hub commit the checkpoint resolved to) for the manifest. |
| `python/protfunc/recipe.py` | **new `features:` section** (`FeatureSpec`): a registered featurizer whose output is attached to the dataset as a named view before the run, with `precomputed: true` = "this run may not compute anything". |
| `python/protfunc/run.py` | `attach_features()` + manifest record per view; `run_recipe(..., predictions_from=DIR)` which takes a predictor's score matrices from another run directory instead of fitting it. |
| `python/protfunc/cli.py` | `protfunc run --predictions-from DIR`. |
| `recipes/embedding_knn_cafa3.yaml` | goPredSim (k=1, Euclidean, reliability index) with ESM-2 650M and ProtT5-XL-U50 embeddings on CAFA3, next to DiamondScore.  No targets (see below). |
| `recipes/embedding_mlp_cafa3.yaml` | the DeepGOZero MLP network on the same two embeddings on CAFA3.  No targets. |
| `tests/embed/` | `conftest.py` (tiny local ESM-2), `mini_seq_dataset.py` (the synthetic dataset with distinct sequences), `test_recipe_features.py` (4), `test_extract.py` (5). |
| `docs/recipes.md` | new sections **Features** and **Running on a cluster**. |
| `docs/neural.md` | new section **Bulk extraction**. |
| `docs/reproductions/embed.md` | why no published goPredSim number is comparable, and the results. |

## 2. Embeddings

PLACEHOLDER_EMBEDDINGS

## 3. Results

PLACEHOLDER_RESULTS

## 4. Decisions

1. **One store for both datasets.**  `EmbeddingStore` rows are keyed by the sha1 of the sequence, so
   the two datasets were merged into one FASTA of **78,727 distinct sequences** (CAFA3 67,371,
   DeepGOZero Swiss-Prot 76,548; 65,192 of them shared).  Both models were run once over that file.
2. **Truncation at 1,022 residues for both models.**  ESM-2's learned rotary positions and the
   `max_position_embeddings` of 1,026 make 1,022 residues its architectural limit.  ProtT5 has
   relative position encodings and no such limit, but it is truncated at the same 1,022 so that the
   two embedding spaces see exactly the same input.  7,394 of the 78,727 sequences (9.4 %) are
   longer and are cut; 37.0 M of 41.8 M residues (88.6 %) are embedded.  `long="window"` exists in
   `PLMEmbedding` and would avoid the cut; it was not used (it multiplies the cost and the paper
   conventions truncate).
3. **float16 store, fp16 compute on the GPU.**  The store dtype is `float16`
   (`EmbeddingStore` rows are read back as float32).  The `encoder_id` carries the dtype, so a
   float32 store of the same model is a different directory and is never silently mixed in.
4. **No published goPredSim target.**  The recipe carries `targets: []` and says why in its
   description; the five reasons are listed with paper line numbers in `docs/reproductions/embed.md`.
   Nothing was tuned and no tolerance was loosened, because there is nothing to hit.
5. **`features:` instead of per-predictor featurizers.**  A view is produced once and shared by
   every predictor and every aspect; the view name is written out in the recipe so that validating
   a recipe never touches the hub.
6. **`--predictions-from` rather than a remote-execution mode in the runner.**  The runner stays a
   pure local function; "run the same recipe on the cluster and copy the run directory back" needs
   no new concepts and keeps the manifest honest (`fitted_in_this_run`, `imported_from`,
   `predictions_from`).

## 5. Changes in other parts

1. `python/protfunc/recipe.py`, `run.py`, `cli.py` — the `features:` section and
   `--predictions-from`, described above.  No public signature changed: `run_recipe` gained a
   keyword-only argument with a default, `Recipe` an optional field.
2. `tests/recipes/test_schema.py::test_the_committed_recipes_validate` — the test required *every*
   committed recipe to carry published targets.  A recipe that reports new results has none, so the
   assertion now accepts an empty `targets` only if the description says `NO TARGETS` or
   `NEW RESULTS`, which keeps an accidentally empty `targets` an error.  This is the regression test
   for the change (it fails if a target-free recipe does not say so).

## 6. Needed but not made

* `pyproject.toml`: the `nn` extra needs `sentencepiece` and `protobuf` for the ProtT5 tokenizer
  (`nn = ["torch>=2.3", "transformers>=4.44", "safetensors", "sentencepiece", "protobuf"]`), and
  `huggingface_hub` is used by `PLMEmbedding.model_revision()` (it is a transitive dependency of
  `transformers`, so nothing breaks today).
* `ruff check python tests` is still not clean repository-wide: 247 pre-existing findings in other
  parts' files (mostly E501).  Every file of this work package is clean.

## 7. Tests and benchmarks

PLACEHOLDER_TESTS

## 8. What is not done / not verified

PLACEHOLDER_OPEN
