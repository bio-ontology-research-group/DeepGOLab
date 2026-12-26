# Report: protein language model embeddings and embedding-based transfer

Branch `wp/embed`, worktree `/mnt/data2/leechuck/protfunc-wt/embed`.
Reproduction write-up: `docs/reproductions/embed.md`.

The workstation has no usable GPU and nothing may be trained on it, so **every embedding
extraction ran on ORIX** (`ssh orix`, H200, `freecycle` partition, scratch
`/mnt/data/u/hohndor/protfunc-embed`) and **every network was trained on a cluster**
(IBEX `pi-hohndor`, `/ibex/scratch/projects/c2014/protfunc_embed`). The workstation only built
datasets, ran the nearest-neighbour recipe (no training) and evaluated.

## 1. What was built

| file | content |
|---|---|
| `python/protfunc/features/extract.py` | Bulk embedding extraction from a FASTA into an `EmbeddingStore`: resumable, length-sorted, truncation counted, `--sample`/`--limit`, a `stats.json` with model, hub revision, throughput and truncation written while the job runs. Imports no Rust core, so a plain virtualenv on a cluster is enough. |
| `python/protfunc/features/package.py` | **new.** Makes a store a downloadable resource: `pack` writes `pooled.npy` + `index.parquet` + `manifest.json` and one `.tar.gz`; `install` verifies the sha256 and installs it as a normal writable store; `fetch_store` resolves a resource of `snapshots/embeddings.yaml`. |
| `python/protfunc/features/plm.py` | `model_revision()`; `_forward_pooled()` (mean pooling on the device); ESM-1b/ESM-1v hub prefixes. |
| `python/protfunc/recipe.py` | `features:` section (`FeatureSpec`), with `precomputed:` and the new `fetch:` field. |
| `python/protfunc/run.py` | `attach_features()` (including `fetch:`) and `run_recipe(..., predictions_from=DIR)`. |
| `snapshots/embeddings.yaml` | **new lockfile**, one resource per model, sha256-pinned. The download URLs are placeholders (section 5). |
| `recipes/embedding_knn_cafa3.yaml` | goPredSim (k=1 and k=10, Euclidean, reliability index) with ESM-2 650M and ProtT5-XL-U50 on CAFA3, next to DiamondScore. No targets. |
| `recipes/embedding_mlp_cafa3.yaml` | the DeepGOZero MLP on the same two embeddings on CAFA3. No targets. |
| `tests/embed/` | `test_recipe_features.py`, `test_extract.py`, `test_prot_t5_path.py`, `test_pooled_fastpath.py`, `test_package.py`. |
| `docs/neural.md`, `docs/recipes.md` | **Bulk extraction**, **Packaged embeddings**, **Features** (incl. `fetch:`), **Running on a cluster**. |

## 2. Embeddings

### 2.1 What was computed

One FASTA of the **116,400 distinct sequences** of all six datasets of the library, written with
the store key (sha1 of the upper-cased sequence) as the id, embedded once per model. Each model:
mean over the residue positions only, truncation at 1,022 residues.

| dataset | proteins | distinct sequences | > 1,022 residues |
|---|---|---|---|
| cafa3_deepgoplus | 70,169 | 67,371 | 6,401 |
| deepgozero_swissprot | 77,638 | 76,548 | 7,163 |
| deepgo_se | 77,638 | 76,548 | 7,163 |
| deepfri_go | 36,641 | 36,641 | 0 |
| deepfri_ec | 19,201 | 19,201 | 0 |
| cafa3_official | 70,170 | 67,372 | 6,401 |
| **union (what was embedded)** | — | **116,400** | **7,394 (6.4 %)** |

52,295,673 residues in total, 47,564,264 (91.0 %) of them embedded; the rest is cut by the
1,022-residue truncation.

### 2.2 The four stores

PLACEHOLDER_STORES

**Truncation.** 7,394 of 116,400 sequences (6.4 %) are longer than 1,022 residues and are cut.
ESM-2's and ESM-1b's learned positions make 1,022 their architectural limit (`max_position_embeddings`
1,026 and 1,024); ProtT5 has relative positions and no such limit but is truncated at the same
length so that all four embedding spaces see exactly the same input. `PLMEmbedding(long="window")`
exists and would avoid the cut; it was not used (it multiplies the cost, and the paper conventions
truncate).

### 2.3 Throughput and GPU utilisation on ORIX

PLACEHOLDER_THROUGHPUT

### 2.4 Defects found in `features/plm.py` on a cluster

1. **`model_revision()` returned `None` in a Slurm job.** With `HF_HUB_OFFLINE=1` (and in
   transformers 5.27 even without it) `AutoConfig` does not set `_commit_hash` and the hub cannot
   be asked, so the manifest recorded no model version — exactly where it matters most. Fixed: the
   revision is read from the name of the `snapshots/<sha>/` directory of the cached `config.json`,
   with the hub only as a last resort. Regression test
   `tests/embed/test_prot_t5_path.py::test_model_revision_is_found_offline_from_the_cache`.
2. **ProtT5 needs `protobuf`, not only `sentencepiece`.** Without it transformers 5.27 cannot read
   `spiece.model`, falls back to a tiktoken converter and dies with "`tiktoken` is required to read
   a `tiktoken` file" — a message that hides a missing dependency.
3. **The whole hidden-state tensor crossed the device boundary.** `_forward` moved `[B, T, D]`
   float32 to the CPU and pooled there; with a 32k-token batch that is 160 MB per batch and the GPU
   waits. `_forward_pooled()` now does the mean on the device for the common case
   (`pooling="mean"`, `long="truncate"`), accumulating in float32 as the CPU path does, so only
   `[B, D]` is copied. Regression test `tests/embed/test_pooled_fastpath.py`: the fast path equals
   the old per-residue path exactly (same model, same batch, atol 0) and is still correct for a
   padded batch of unequal lengths.
4. **ESM-1b was not reachable by short name.** `_hub_name` knew only `esm2`, `prot_t5`, `prot_bert`,
   so `esm1b_t33_650M_UR50S` was passed to the hub unqualified. Added `esm1b` and `esm1v`.
5. The CUDA and half-precision paths themselves needed no further change: fp16 weights on the GPU,
   the float32 cast of the pooled vector, the length-sorted token-budget batching and the store
   writes all worked. (Two cluster-side problems were environment, not code: the PyTorch cu128 wheel
   has no kernels for IBEX's V100/P100 generation, and `pyarrow` was missing from the first ORIX
   virtualenv.)
6. The ProtT5 branch had never been executed (`reports/neural.md`). It is now covered by
   `tests/embed/test_prot_t5_path.py`: family detection, `prefix == 0`, the spacing and
   U/Z/O/B → X substitution, `pooling="cls"` refused, and mean pooling equal to a direct
   `T5EncoderModel` forward pass without the `</s>` column.

### 2.5 Embeddings taken from other people's runs

Both candidates were checked by recomputing on the GPU, never accepted on their label; the
evidence is in `docs/reproductions/embed.md` section 3.

* **DeepGO-SE's shipped ESM-2 3B vectors: reused.** 200 random sequences re-embedded on an H200
  agree with the shipped vectors at cos_min 0.99948, median 1.000000, none below 0.999 (ORIX job
  586122). So 76,548 of the 116,400 rows of the ESM-2 3B store are the shipped ones and only
  39,852 were computed.
* **IBEX `asaad/swissprot_proteomes_folds/esm2_embeddings`: not used.** It covers 62,853 of our
  188,696 dataset protein ids (33.3 %) and is the same ESM-2 3B space (200 proteins, cos_min
  0.99988, median 1.000000; IBEX jobs 58586391, 58587145) — but it is keyed by UniProt accession
  with no sequence stored, so rows could only be matched by trusting the accession, and it covers
  a third of the proteins. Computing all of them ourselves took well under an hour on one H200.
* Shaheen was not logged into (the task forbids it); its two `esm2_3b` `.npz` files belong to a
  different protein set.

## 3. Results

All numbers from `runs/embedding_knn_cafa3/` and `runs/embedding_mlp_cafa3/`; the CAFA3 dataset,
split, labels, propagation and ontology closure are identical to
`recipes/deepgoplus_cafa3_baselines.yaml`, so the rows can be compared directly.
**None of these is a reproduction target** — `docs/reproductions/embed.md` says why no published
goPredSim number is comparable, with the paper's table and line numbers.

### 3.1 goPredSim on CAFA3 (`deepgo_eval`, the DeepGO scripts' conventions)

| predictor | Fmax MF | BP | CC | Smin MF | BP | CC | AUPR MF | BP | CC |
|---|---|---|---|---|---|---|---|---|---|
| goPredSim ESM-2 650M, k=1 | 0.246 | 0.353 | 0.480 | 10.367 | 24.111 | 8.684 | 0.075 | 0.085 | 0.167 |
| goPredSim ProtT5-XL-U50, k=1 | 0.256 | 0.358 | 0.490 | 10.240 | 24.158 | 8.691 | 0.081 | 0.087 | 0.174 |
| goPredSim ESM-2 650M, k=10 | 0.488 | 0.463 | 0.611 | 9.203 | 22.720 | 8.108 | 0.411 | 0.365 | 0.557 |
| goPredSim ProtT5-XL-U50, k=10 | **0.516** | **0.472** | **0.627** | **9.021** | **22.563** | **7.783** | **0.439** | **0.370** | **0.582** |
| DiamondScore (same run) | 0.509 | 0.427 | 0.557 | 9.031 | 22.860 | 8.198 | 0.340 | 0.267 | 0.335 |

DiamondScore reproduces its published Table 2 numbers exactly (0.509 / 0.427 / 0.557), which is the
check that the four new rows sit in the right frame. Under `cafa_eval` (CAFA conventions,
information accretion from the training labels) Fmax is identical and the weighted Fmax is
0.223 / 0.324 / 0.395 (ESM-2 k=1), 0.237 / 0.329 / 0.410 (ProtT5 k=1), 0.452 / 0.414 / 0.507
(ESM-2 k=10), 0.475 / 0.422 / 0.526 (ProtT5 k=10), 0.483 / 0.391 / 0.472 (DiamondScore).

**k=1 loses on coverage, not on quality.** With one neighbour only 349 of the 1,137 MF benchmark
proteins get any prediction (BP 1,309 of 2,392, CC 783 of 1,265), because most CAFA3 training
proteins carry experimental annotations in one or two aspects only; precision at Fmax is 0.498 but
recall is capped at 0.163. DiamondScore reaches 844 of 1,137 because it sums over all hits.
goPredSim's own GOA2017 database (307,287 proteins, all evidence codes) does not have this problem,
which is why the paper reports a prediction for every protein. k=10 raises coverage to 0.84-0.91
and, with ProtT5, Fmax above DiamondScore in all three aspects. Full derivation in
`docs/reproductions/embed.md`.

### 3.2 MLP on embeddings (CAFA3, new results)

The DeepGOZero/DeepGO-SE MLP head (hidden 1,024, LayerNorm, dropout 0.1, Adam 1e-3, batch 37, early
stopping on the validation loss) on the mean-pooled vectors, trained on IBEX GPUs and imported with
`protfunc run --predictions-from`.

PLACEHOLDER_MLP

## 4. Decisions

1. **One store per model for all six datasets.** `EmbeddingStore` rows are keyed by the sha1 of the
   sequence, so the six datasets were merged into one FASTA of 116,400 distinct sequences and each
   model was run once over it. A new dataset reuses every sequence it shares with an existing one.
2. **Truncation at 1,022 residues for all four models** (section 2.2).
3. **float16 for the three 1,024/1,280-dim models, float32 for ESM-2 3B.** float32 for the 3B model
   because DeepGO-SE ships its vectors in float32 and they are reused bit for bit; a float16 store
   of the same model would be a different `encoder_id` and is never silently mixed in.
4. **No published goPredSim target.** The recipe carries `targets: []` and says why; the five
   reasons are listed with paper line numbers in `docs/reproductions/embed.md`. Nothing was tuned
   and no tolerance was loosened, because there is nothing to hit.
5. **`features:` instead of per-predictor featurizers**, with `fetch:` for a published store: a view
   is produced once and shared by every predictor and every aspect, and validating a recipe never
   touches the hub.
6. **`--predictions-from` rather than a remote-execution mode in the runner.** The runner stays a
   pure local function; "run the same recipe on the cluster and copy the run directory back" needs
   no new concepts and keeps the manifest honest (`fitted_in_this_run`, `predictions_from`).
7. **ORIX `freecycle` rather than `batch` or `pi-hohndor`.** `batch` had 8 of 24 GPUs allocated and
   `pi-hohndor` 4 of 4 when the work started, `freecycle` 1 of 128; every extraction job is
   resumable chunk by chunk, so preemption costs at most one chunk. No job was preempted.

## 5. The embedding resource and what the user must decide

PLACEHOLDER_RESOURCE

## 6. Changes in other parts

1. `python/protfunc/recipe.py`, `run.py`, `cli.py` — the `features:` section (with `fetch:`) and
   `--predictions-from`. No public signature changed: `run_recipe` gained a keyword-only argument
   with a default, `Recipe` and `FeatureSpec` optional fields.
2. `python/protfunc/features/plm.py` — `model_revision()`, `_forward_pooled()`, the ESM-1b/ESM-1v
   hub prefixes (section 2.4). `_forward` keeps its signature and behaviour; the fast path is a new
   method, covered by `tests/embed/test_pooled_fastpath.py`.
3. `tests/recipes/test_schema.py::test_the_committed_recipes_validate` — the test required *every*
   committed recipe to carry published targets. A recipe that reports new results has none, so the
   assertion now accepts an empty `targets` only if the description says `NO TARGETS` or
   `NEW RESULTS`, which keeps an accidentally empty `targets` an error. That test is itself the
   regression test for the change.

## 7. Tests and benchmarks

PLACEHOLDER_TESTS

## 8. What is not done / not verified

PLACEHOLDER_NOTDONE
