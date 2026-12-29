# Report: neural part (branch wp/neural)

Status: done, with the gaps listed under "Not done / not verified". 46 neural tests + 4 shared = 50 passed
(`.venv/bin/python -m pytest -q tests`, 27-33 s), `ruff check` clean for my files. No Rust.
Environment tested: Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, CPU only (56 cores, torch uses 28 threads).

## Files
`python/deepgolab/features/{__init__,store,onehot,plm}.py`, `python/deepgolab/nn/{__init__,encoders,scorers,losses,trainer,predictor,data}.py`,
`tests/neural/{conftest,test_store,test_features,test_encoders_losses,test_predictor}.py`, `tests/neural/bench_neural.py` (not collected),
`tests/fixtures/neural/esm_vocab.txt` (the 33-token ESM-2 vocabulary, checked equal to the tokenizer of facebook/esm2_t6_8M_UR50D),
`docs/neural.md`, this report.

## Deviations from DESIGN.md and decisions
* `EmbeddingStore` methods take **sequence-hash keys** (`seq_key`), not protein ids; `EmbeddingView` maps ids -> keys. Reason: identical sequences must share a row.
* The index is a directory of immutable Parquet parts (one per `put`, atomic rename; `compact()` merges), not one `index.parquet`: appending to a single Parquet file means rewriting it on every `put`.
* Encoder constructors take `input_shape` first, scorers `(in_dim, terms, ontology=None)`; the NeuralPredictor passes them. Featurizers expose `output_shape`, `id`, `view_name` (`embedding:<id>`).
* One-hot is computed on the fly and not stored (21 x 2000 floats per protein). `OneHot` is channels-first [C, L].
* Added `featurizer:precomputed` (features given as the ProteinSet view `embedding:<id>`), used for InterPro/other features and in tests.
* Sources disagree on DeepGOPlus input and head (paper 21 x 2000; code at 2019-03-06 same; current master 22 x 1000 and internally inconsistent; deepgo2 adds a 1024-unit hidden layer). Two named presets, `deepgoplus` and `deepgo2`; table with citations in docs/neural.md. Code was read from GitHub (commits dddf4dd, 696efc2, 8e8dcb1 of deepgoplus; 58bb521 of deepgo2); the txt in `TXT/*_code.txt` contains only the READMEs.
* DeepGOZero paper Eq. 2 says BatchNorm in the MLP block, code says LayerNorm: `norm` option, default = code.
* `weighted_bce` "auto" weight = max(1, n_neg/n_pos) (a term with all positives would otherwise get weight 0).
* ASL defaults gamma+ = 0, gamma- = 4, m = 0.05; mean reduction (authors' code sums; `reduction="sum"`).
* Early stopping with a metric: `NeuralPredictor(metric=callable)`; sets `early_stopping.metric="custom"`, higher is better. Predictor.fit signature unchanged.
* `weights` hub loading forces fp32 on CPU; fp16 only on CUDA. `PROTFUNC_DATA/embeddings` is the default store root.
* Window pooling `max` = max of per-window maxima (approximation); `mean` and `cls` exact (see plm.py docstring).

## Needed in files I may not edit
* `pyproject.toml`, extra `nn`: `nn = ["torch>=2.3", "transformers>=4.44", "safetensors", "sentencepiece"]` (ProtT5 tokenizer needs sentencepiece). I tested only with transformers 5.27.1; the code falls back to `torch_dtype` for transformers < 4.56 but that path is untested.
* Optional: pytest `-m "not slow"` in CI; `test_esm2_t6_mean_pooling_matches_transformers_forward` is marked slow, needs the hub (first run downloads ~30 MB) and is not skipped automatically offline.

## Not done / not verified
* No GPU: CUDA path, AMP (fp16 + GradScaler), `.half()` extraction, pin_memory untested. bf16 autocast on CPU untested.
* ProtT5 and ProtBERT: code paths written (spacing, UZOB -> X, no `<cls>` for T5) but never run against their checkpoints. Only esm2_t6_8M_UR50D (real) and a random tiny ESM (offline tests) were verified.
* DeepGOPlus paper's "split long sequences into chunks" at prediction time is not implemented (both code versions truncate).
* Training hyperparameters of published models are quoted (docs/neural.md), but no published number was reproduced (no data here).
* No `el_embedding` scorer or other ontology-aware scorers (the interface passes `ontology`, `regularizer()` exists).
* DataLoader `num_workers=2` checked once by hand (identical predictions to 0 workers); not in the test suite. Store read from forked workers only; spawn untested for the predictor path (the store itself is tested with spawn).

## Test highlights (real output)
```
planted-motif test accuracy 0.9767, fit 3.1 s, epochs 39      (DeepGOCNN [onehot 21x100, kernels 8,16, 32 filters] + flat + bce, 600 train seqs; bar >= 0.95, chance 0.5)
planted-linear MLP test accuracy 0.9644, epochs 55            (MLP hidden 128 on 32-d random embeddings, 12 labels; bar >= 0.93)
46 passed in 32.58s   (tests/neural);   50 passed in 27.18s   (tests)
```
Checked against hand/reference values: DeepGOCNN parameter count 11,706,368 (21*512*1088 + 16*512) and deepgo2 variant; one-hot channels of both conventions; mean/cls/max pooling and layer choice against a direct `transformers` forward pass on a tiny random ESM (5 sequences, atol 2e-5, forced multi-sequence padded batches) and for esm2_t6_8M_UR50D against `AutoModel(...).last_hidden_state[1:-1].mean(0)` (5 sequences, float32 store, atol 1e-5; shape 5 x 320); sliding windows against manual per-window forwards; BCE/weighted/focal/ASL by hand (math module); store round trip, dedup, crash recovery, two spawned reader processes while a writer appends (no torn reads); save/load identical predictions; seed determinism; best-state restoration.

## Benchmarks (CPU, 28 torch threads, `tests/neural/bench_neural.py`)
```
extract: 1000 sequences, 249658 residues, 19.5 s -> 51.3 seq/s, 12807 residues/s     (esm2_t6_8M_UR50D, fp32 compute, random sequences of length 100-400)
train: 100000 x 1280 -> 5000 labels, 1 epoch, batch 256: 19.5 s = 5119 proteins/s    (mlp hidden 1024 + residual block, flat, bce, Adam; includes sparse->dense label batches)
```
