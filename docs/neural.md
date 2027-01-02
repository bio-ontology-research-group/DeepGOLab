# Neural part: embeddings, encoders, scorers, losses, NeuralPredictor

To use an existing PyTorch module or a graph batch, start with [your own model in Python](pfp.md#bring-an-ordinary-pytorch-model).

Install: `pip install deepgolab[nn]` (torch, transformers, safetensors). Everything runs on CPU; CUDA is used
when present (`device="auto"`), nothing calls `.cuda()` explicitly.

```python
from deepgolab.features import PLMEmbedding
from deepgolab.nn import NeuralPredictor, TrainerConfig

pred = NeuralPredictor(
    featurizer=PLMEmbedding("esm2_t36_3B_UR50D", layer=-1, pooling="mean"),
    encoder={"name": "mlp", "hidden": 2560},      # DeepGOZero/DeepGO-SE MLP block + residual block
    scorer="flat", loss="bce",
    trainer=TrainerConfig(epochs=100, batch_size=37, lr=1e-3, early_stopping={"patience": 6}))
pred.fit(train_set, train_labels, valid_set, valid_labels)
scores = pred.predict(test_set)        # sparse ProteinTermMatrix, scores >= floor (default 0.01)
pred.save("model_dir");  NeuralPredictor.load("model_dir")
```

## Parts

| part | module | registry name(s) |
|---|---|---|
| embedding cache | `features/store.py` `EmbeddingStore` | (class) |
| one-hot | `features/onehot.py` | `featurizer:onehot` |
| language-model embeddings | `features/plm.py` | `featurizer:plm` |
| features supplied by the caller | `features/store.py` | `featurizer:precomputed` |
| bulk extraction from a FASTA | `features/extract.py` | (module, `python -m deepgolab.features.extract`) |
| encoders | `nn/encoders.py` | `encoder:mlp`, `encoder:deepgocnn` |
| scorers | `nn/scorers.py`, `nn/el.py`, `nn/mowl_el.py` | `flat`, `el_embedding`, [`mowl_elem`](tutorial.md#5-build-deepgozero-with-mowl) |
| losses | `nn/losses.py` | `loss:bce`, `weighted_bce`, `focal`, `asl` |
| trainer, predictor | `nn/trainer.py`, `nn/predictor.py` | `predictor:neural` |

### EmbeddingStore

`root/<encoder-id>/` with `meta.json`, `pooled.npy` (a valid `.npy`, float16/float32, grows by appending),
`index/part-*.parquet` (`key`, `row`; one immutable file per `put`), and for per-residue vectors
`residue/shard-*.npy` + `residue/index/part-*.parquet` (`key`, `shard`, `offset`, `length`).
The encoder id is `model.L<layer>.<pooling>.len<max_len>.<dtype>[.window]`. Rows are keyed by the sha1 of the
upper-cased sequence, so identical sequences share one row. A writer takes an exclusive `flock`, appends and
fsyncs the rows, rewrites the `.npy` header, and only then renames the new index part into place; readers
trust the index only, so they see a batch completely or not at all (tested with two reader processes while a
writer runs). A crashed `put` leaves unreferenced rows at the end of the file, which the next writer removes;
`missing(keys)` makes extraction resumable. The store pickles without its memmaps (DataLoader workers).

### Featurizers

* `onehot`: see below. Not stored: encoding on the fly is cheaper than reading 21 x 2000 floats per protein.
* `plm`: `PLMEmbedding(model, layer=-1, pooling="mean"|"cls"|"max"|"none", max_len=1022,
  long="truncate"|"window", stride=None, device="auto", dtype="float16", token_budget=8192)`.
  ESM-2 (`facebook/esm2_t6_8M_UR50D` ... `esm2_t36_3B_UR50D`), ProtT5 encoder
  (`Rostlab/prot_t5_xl_half_uniref50-enc`), ProtBERT (`Rostlab/prot_bert`). Mean pooling excludes `<cls>`,
  `<eos>` and padding. `layer` indexes `hidden_states` (0 = embeddings, -1 = last, after the final layer norm).
  Windows: see the module docstring (`mean` and `cls` are exact averages; `max` is the max of window maxima).
  Windows are sorted by length and batched under a token budget. fp16 compute only on CUDA; on CPU fp32,
  stored as `dtype`. `compute(proteins)` returns a view with `get(ids)`.
  Only ESM-2 was tested against a real checkpoint (esm2_t6_8M_UR50D); ProtT5 and ProtBERT code paths are
  exercised only through the shared code, not against their checkpoints.

### Bulk extraction (`deepgolab.features.extract`)

`python -m deepgolab.features.extract --fasta F --model M --store-root R` fills an `EmbeddingStore`
with the embeddings of every sequence of a FASTA file.  The FASTA ids are used as store keys, so
write the file with `seq_key(sequence)` as the id and one record per distinct sequence; the store is
then shared by every dataset that contains that sequence.  The module imports only
`numpy`, `pyarrow`, `torch` and `transformers` (not the Rust core), so a plain virtualenv on a GPU
cluster is enough.

* **resumable** -- only `store.missing(keys)` is computed and each chunk of `--flush-every`
  sequences is appended and indexed before the next one starts, so a crash or a Slurm time limit
  costs at most one chunk.
* **length-sorted** -- the remaining sequences are processed shortest first, so a chunk holds
  sequences of similar length and few padded tokens are computed.
* **truncation** -- `--max-len` residues are kept (`long=truncate`); the number of truncated
  sequences is reported.
* `--sample N` takes N sequences spread evenly over the length-sorted list (a representative test
  run that also contains the longest sequences); `--limit N` takes the N shortest.
* `--stats FILE` writes a JSON record (model, hub revision, dtype, device, truncation, wall time,
  proteins/s, residues/s) while the job runs, so progress can be read without parsing the log.

### Packaged embeddings (`deepgolab.features.package`)

An `EmbeddingStore` becomes a downloadable part of the library as **three files** -- no thousands
of small ones:

    <encoder-id>/pooled.npy       [n, dim] float16 (or float32), rows renumbered 0..n-1
    <encoder-id>/index.parquet    key (sha1 of the sequence), row, length, truncated
    <encoder-id>/manifest.json    model, hub revision, layer, pooling, max_len, long, dtype, dim,
                                  n_proteins, n_truncated, residues, tool versions, extraction
                                  throughput, and the sha256 and size of the two files above

packed into one `<encoder-id>.tar.gz`.

    python -m deepgolab.features.package pack --store $PROTFUNC_DATA/embeddings/<id> --out dist \
        --fasta all.fasta --stats stats.json
    python -m deepgolab.features.package install dist/<id>          # or the unpacked archive

`install` verifies both files against the manifest's sha256 and writes a normal, writable store
under `$PROTFUNC_DATA/embeddings/<encoder-id>/`, so a featurizer afterwards computes only the
sequences the download does not contain.  An existing store at that path is kept unless `--force`
(it may hold more rows than the download).

`snapshots/embeddings.yaml` pins one archive per model (sha256, size, `as_of`, the model revision
in `release`). Four resources exist, each covering the **116,400 distinct sequences of every
dataset of the library** (cafa3_deepgoplus, deepgozero_swissprot, deepgo_se, deepfri_go,
deepfri_ec, cafa3_official), mean-pooled, truncated at 1,022 residues:

| resource | model | layer | dim | dtype | archive |
|---|---|---|---|---|---|
| `esm2_t33_650M` | `facebook/esm2_t33_650M_UR50D` | last | 1,280 | float16 | 279 MB |
| `prot_t5_xl_u50` | `Rostlab/prot_t5_xl_half_uniref50-enc` | last | 1,024 | float16 | 224 MB |
| `esm1b_t33_650M` | `facebook/esm1b_t33_650M_UR50S` | last | 1,280 | float16 | 279 MB |
| `esm2_t36_3B` | `facebook/esm2_t36_3B_UR50D` | 36 | 2,560 | float32 | 1,111 MB |

ESM-2 3B is float32 because DeepGO-SE ships its vectors in that dtype and they are reused
unchanged for the 76,548 sequences it covers (checked by recomputation, see
`docs/reproductions/embed.md`).  `deepgolab.features.package.fetch_store(name)` -- and `fetch: <name>` in a recipe's
`features:` -- fetches, verifies and installs it.  The archives are hosted at
`https://bio2vec.net/data/deepgo/protfunc/embeddings/` (since 2026-12-26; sha256 in `snapshots/embeddings.yaml`).

## Mapping of published models

### DeepGOPlus CNN ("DeepGOCNN")

Sources: paper, Kulmanov & Hoehndorf, Bioinformatics 2020 (`txt/kulmanov2020_deepgoplus.txt`, section
"DeepGOPlus Learning Model") and the code `bio-ontology-research-group/deepgoplus` (Keras; commits dddf4dd
2019-03-06 and 8e8dcb1 master) and `bio-ontology-research-group/deepgo2` (`train_cnn.py`, `DGCNNModel`, commit
58bb521, PyTorch).

| quantity | paper | deepgoplus.py (master) | deepgo2 `DGCNNModel` |
|---|---|---|---|
| input | one-hot 21 x 2000, shorter padded with zeros, longer "split into chunks" | `Input(MAXLEN, 21)`, `aminoacids.py` MAXLEN = 1000 and returns [22, MAXLEN] (inconsistent in the repo) | 22 x 1000 (`to_onehot` of deepgo2 `aminoacids.py`) |
| kernels | 8, 16, ..., 128 | `range(8, max_kernel=129, 8)` = 8..128 | same |
| filters per kernel | 512 | `nb_filters` 512 | 512 |
| conv | not stated | Conv1D, valid, linear activation, `glorot_normal` | `nn.Conv1d(22, 512, k)`, linear, PyTorch default init |
| pooling | max over positions, 16 x 512 = 8192 features | MaxPooling1D(MAXLEN - k + 1) | `MaxPool1d(MAXLEN - k + 1)` |
| head | "fully connected classification layer" | `dense_depth` 0: Dense(n_terms, sigmoid) | Linear(8192, 1024) + ReLU, Linear(1024, n_terms), sigmoid |
| loss / optimiser | | binary cross-entropy, Adam lr 3e-4, batch 32, 12 epochs, EarlyStopping(val_loss, patience 6), 10 % validation | BCE, Adam lr 1e-3, batch 37, 256 epochs max, MultiStepLR milestones [1, 3] gamma 0.1 |

The paper (21 channels, 2000) and the 2019-03-06 code (alphabet `ARNDCQEGHILKMFPSTWYV` + channel 0 for padding
and for any other letter, MAXLEN = 2000, truncation of longer sequences) agree. The present repository
disagrees with both. We therefore provide two named presets:

* `OneHot("deepgoplus")` = 21 x 2000, 2019 alphabet; `DeepGOCNN(preset="deepgoplus")` = 16 convs x 512, no
  hidden layer, glorot_normal init. With `flat` scorer + `bce` this is the published DeepGOCNN:
  11,706,368 conv parameters (21 x 512 x 1088 + 16 x 512) plus 8192 x n_terms + n_terms.
* `OneHot("deepgo2")` = 22 x 1000 (X is channel 21), `DeepGOCNN(preset="deepgo2")` = the same convs plus a
  1024-unit ReLU layer.

Sequences longer than the input length are truncated (what both code versions do); the paper's "split into
chunks" at prediction time is not implemented. Training: `TrainerConfig(optimizer="adam", lr=3e-4,
batch_size=32, epochs=12, early_stopping={"patience": 6})` for the Keras settings.

### MLP on ESM-2 (DeepGOZero "MLP" baseline, DeepGO-SE inputs)

Sources: DeepGOZero paper (`txt/kulmanov2022_deepgozero.txt`, section 2.2.2), DeepGO-SE paper
(`txt/kulmanov2024_deepgose.txt`, section 3.3), `deepgo2/deepgo/base.py` (`MLPBlock`, `Residual`) and
`deepgo/models.py` (`MLPModel`), `train_mlp.py`.

* Embedding: ESM-2 3B (`esm2_t36_3B_UR50D`), last layer, mean over residues, 2560-d:
  `PLMEmbedding("esm2_t36_3B_UR50D", layer=-1, pooling="mean")` (DeepGO-SE paper, 3.3). The paper does not
  say how sequences longer than 1022 residues were handled (not stated; we default to truncation).
* Network: `MLPBlock(in, h) -> Residual(MLPBlock(h, h)) -> Linear(h, n_terms) -> sigmoid` with
  `MLPBlock(x) = Dropout(0.1)(LayerNorm(ReLU(Linear(x))))` (code). The DeepGOZero paper (Eq. 2) writes
  `DropOut(BatchNorm(ReLU(Wx + b)))`; the code uses LayerNorm. `MLPEncoder(norm="layer"|"batch")` offers both,
  the default follows the code. `h = 1024` in `MLPModel` (`nodes=[1024]`, DeepGOZero paper: "1,024"); the
  `deepgozero_esm` model (not part of this package) uses `embed_dim` 2560.
  `{"name": "mlp", "hidden": 1024}` + `flat` + `bce` is this baseline.
* Training in `train_mlp.py`: Adam lr 1e-3, batch 37, up to 256 epochs, BCE, validation loss every epoch.
  The DeepGOZero paper states only "Adam". The original MLP baseline on InterPro features is the same
  network with 26,406-d binary input (`Precomputed` featurizer).

## Losses

`bce`, `weighted_bce` (`pos_weight` number, list or `"auto"` = max(1, n_neg/n_pos) per term), `focal`
(Lin et al. 2017; gamma = 2), `asl` (Ridnik et al. 2021, `txt/ridnik2021_asl.txt`, Eqs. 4-6: gamma+ = 0,
gamma- = 4, m = 0.05, the paper's multi-label setting). Means over all [B, n_terms] cells; the ASL authors'
code sums, use `reduction="sum"` to match.

## Trainer, predictor

`TrainerConfig`: epochs, batch_size, lr, weight_decay, optimizer (adam|adamw|sgd), scheduler
(cosine|step|plateau), early_stopping (`val_loss` or `custom` = metric callable passed to
`NeuralPredictor(metric=...)`, higher is better; patience, min_delta), seed, device, amp (fp16 + GradScaler on
CUDA, bf16 autocast on CPU), num_workers, grad_clip, valid_fraction. Dense label batches are cut from the
sparse CSR matrix per batch. The best state is restored at the end. Same seed on the same machine gives
identical predictions. `save` writes `model.safetensors` and `config.json` (component specs, trainer config,
TermSpace with ontology release id, fit history); `load(path, ontology=...)` refuses an ontology of a
different release. The featurizer and the Torch device/thread count are not part of the weights; ESM
checkpoints are fetched again by name when the featurizer is rebuilt.
