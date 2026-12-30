# Recipes and the command line

For a worked example, [build three predictors and assemble DeepGOPlus](tutorial.md).

Choose a starting point based on the question you want to answer.

| Question | Recipe | What to inspect |
|---|---|---|
| Can I recover a published number? | [Published benchmark](../recipes/deepgoplus_cafa3_baselines.yaml) with `benchmark` and `targets` | Per-target differences in `reproduction.md` |
| How well does a method generalise to other proteins or later annotations? | [Study](experiments.md) with `training` and `evaluation` | Held-out scores and label coverage in `metrics.json` |
| How do I run a protocol with its own data preparation or multiple stages? | [Method-specific recipe](methods.md) | Output of each `deepgolab method` stage |

Both studies and published benchmark recipes use `deepgolab run`. They can name built-in components or load [custom Python plugins](plugins.md). Review any plugin code before enabling it with `--trust-plugins`. The sections below describe published benchmark recipes. For folds, evidence filters, ensembles and temporal evaluation, follow the [study guide](experiments.md).

## Reproduce a published benchmark

A recipe specifies the dataset, ontology, split, predictors, optional combiner, post-processing, metrics and target scores. The run directory contains predictions, metrics, a manifest and the reproduction report.

    deepgolab run recipes/deepgoplus_cafa3_baselines.yaml

The runner refuses to produce a number it did not compute.  Any failing step aborts the run; a
target whose predictor was skipped (`--only`) is reported as a failure without a value, never as a
pass.  `deepgolab run` exits with status 1 if any target is outside its tolerance.

## The schema

The shipped experiments use a [shared benchmark](benchmarks.md) through a single `benchmark` key. It expands to the `snapshot`, `dataset`, `ontology` and `split` fields shown below. Keep those fields in one place. Older inline recipes still work.

`deepgolab.recipe.Recipe` is a pydantic model with `extra="forbid"` at every level: an unknown or
misspelled key is an error, not a silently ignored line.  `Recipe.load(path)` validates and
resolves every registry name at load time, so a typo in a predictor name fails before any data is
touched.

```yaml
name: deepgoplus_cafa3_baselines         # run directory name, required
description: ...                          # goes into reproduction.md
snapshot: cafa3_deepgoplus.yaml           # lockfile with the pinned resources
dataset:
  name: cafa3_deepgoplus                  # registered dataset builder
  params: {}
ontology:
  relations: [is_a, part_of, regulates, ...]   # the closure used for propagation and for the
                                               # metrics; `deepgo` is the DeepGO with_rels=True set
labels:
  which: propagated        # propagated | direct — which label matrix of the dataset to use
  terms: all               # all | paper — the fitted/evaluated term space
  predict_terms: same      # same | paper | all
  fit_proteins: fold       # fold: every protein of the fitting folds, also those without a label
                           # in this aspect; labelled: only those with one
  min_count: 0
  exclude_roots: false
split:
  name: time_cafa3         # or `spec:` to build a split on the fly; `{aspect}` is substituted
  fit_folds: [train, valid]
  valid_fold: valid
  test_fold: test
features:                                 # optional; see "Features" below
  - {view: "embedding:esm2_650m", name: plm, precomputed: true,
     params: {model: esm2_t33_650M_UR50D, pooling: mean, dtype: float16}}
predictors:
  - {id: naive, name: naive_deepgo}
  - {id: diamond_score, name: diamond_score, views: {hits: hits:diamond}}
postprocess:
  - {name: propagate, params: {how: max}}
metrics:
  - name: deepgo_eval                     # an evaluation block (deepgo_eval | cafa_eval) or any
    weights: {kind: deepgo_ic,            # registered metric name
              folds: [train, valid, test], scope: dataset}
    thresholds: {start: 0.0, stop: 1.005, step: 0.01}
  - name: cafa_eval
    weights: {kind: information_accretion, folds: [train, valid]}
targets:
  - predictor: naive
    metric: deepgo_eval
    column: fmax
    aspect: mf
    value: 0.290
    tolerance: 0.005        # default 0.005, or 0.05 for smin
    source: "Table 2, line 345 ... of txt/kulmanov2020_deepgoplus.txt [preprint]"
```

`{aspect}` is substituted everywhere in the recipe (split names, view names, parameters), so one
recipe covers `mf`, `bp` and `cc`.

Two details exist because the published scripts need them and because getting them wrong changes
the numbers by more than the tolerance:

* **`labels.fit_proteins: fold`** keeps training proteins that have no annotation in this aspect.
  DIAMOND transfer divides by the summed bitscore of *all* retrieved training proteins, as the
  published scripts do, so dropping the unannotated ones inflates the scores.
* **`weights.scope: dataset`** computes the information content from all three aspects' labels of
  the fold proteins, not only this aspect's.  DeepGO's `calculate_ic` sees whole-protein
  annotation lists, and a `part_of` parent can live in another aspect.

## The run directory

    runs/<name>/
      recipe.yaml          a copy of the recipe as it was validated
      predictions/         <predictor>__<aspect>__<fold>.npz, one score matrix each
      metrics.parquet      long format: predictor, metric, column, aspect, value, n_proteins
      metrics.md           the same table for reading
      manifest.json        see below
      reproduction.md      published vs obtained, absolute difference, pass/fail, and the source
                           line of every published number

`manifest.json` records the sha256 and release id of every snapshot resource, the ontology release
id and relation set, the dataset and its term counts, the split and its fold sizes, every
predictor with all its parameters and seeds, the views used, the weights, the dropped non-primary
terms, the library version and git commit (with a `dirty` flag), the versions of the external
tools (DIAMOND, MMseqs2, torch, ...), the per-step wall times, the total wall time and the peak
resident memory.  A number in `metrics.parquet` can be traced to it without reading any code.

## Features

A dataset brings its own views (`sequence`, `taxon`, `hits:diamond`, `domains`, ...).  Anything
that has to be *computed* from them -- a protein language model embedding, for instance -- is
declared in `features:`, one entry per view:

```yaml
features:
  - view: "embedding:esm2_650m"        # the name the predictors use; must contain a ':'
    name: plm                          # a registered featurizer (`deepgolab list featurizers`)
    precomputed: true                  # refuse to compute anything (see below)
    params: {model: esm2_t33_650M_UR50D, layer: -1, pooling: mean, max_len: 1022, dtype: float16}
```

Before any aspect runs, the runner builds the featurizer, calls `compute(dataset.proteins)` and
attaches the resulting view under `view:`.  The view name is written out instead of being taken
from the featurizer so that validating a recipe needs no model download.  `manifest.json` records
the featurizer, its parameters, the resolved encoder id, the output shape, the wall time and -- for
`plm` -- the hub revision of the checkpoint (`features` section).

`precomputed: true` means **this run may not compute embeddings**.  Every sequence of the dataset
must already be in the featurizer's `EmbeddingStore`; otherwise the run stops with the number of
missing rows and the directory they are missing from.  That is how a recipe that needs a GPU model
stays runnable on a machine without a GPU.

`fetch: <resource>` names a resource of `snapshots/embeddings.yaml`: before the featurizer is
built, that packaged embedding store is downloaded, verified against the lockfile's sha256 and
installed under `$PROTFUNC_DATA/embeddings/<encoder-id>/` as a normal store.

```yaml
features:
  - view: "embedding:esm2_650m"
    name: plm
    fetch: esm2_t33_650M                 # one resource per model in snapshots/embeddings.yaml
    precomputed: true                    # ... and then nothing may be computed on top of it
    params: {model: esm2_t33_650M_UR50D, layer: -1, pooling: mean, max_len: 1022, dtype: float16}
```

With `precomputed: false` the featurizer computes exactly the sequences the downloaded store does
not contain (it asks `store.missing`), which is what a new dataset needs.  The archives are hosted at
`https://bio2vec.net/data/deepgo/protfunc/embeddings/` (since 2026-12-26); a local copy can also be installed with
`python -m deepgolab.features.package install <dir>` (see "Embeddings" in `docs/neural.md`).

## Embeddings from a cluster, predictions from another run

(See also "Running on a cluster" below, which does the same for trained predictors through the
prediction cache.)  The workstation has no usable GPU, so the two expensive steps -- language-model embedding
extraction and neural-network training -- run on a Slurm cluster and only their *results* come
back.  Two mechanisms, both of which keep the numbers reproducible because the manifest records
where every part came from.

**1. Embeddings: copy the store.**  The `EmbeddingStore` is keyed by the sha1 of the sequence, not
by a protein id or a dataset, so it is portable.  On the cluster:

    PYTHONPATH=<worktree>/python python -m deepgolab.features.extract \
        --fasta union.fasta --model esm2_t33_650M_UR50D --dtype float16 --device cuda \
        --max-len 1022 --token-budget 16384 --store-root $SCRATCH/store --stats stats.json

(`deepgolab.features.extract` needs only numpy, pyarrow, torch and transformers -- not the Rust
core -- so a plain virtualenv on the cluster is enough.  The FASTA ids are store keys; write it
with `seq_key(sequence)` as the id.  The job is resumable: it computes `store.missing(keys)` only
and flushes every `--flush-every` sequences, so a time limit costs at most one chunk.)

Then `rsync` the store directory into `$PROTFUNC_DATA/embeddings/` on the workstation and run the
recipe with `precomputed: true`.

**2. Training: copy the run directory.**  Run the same recipe on the cluster for the predictors
that need the GPU and copy the run directory back:

    # cluster
    deepgolab run recipes/embedding_mlp_cafa3.yaml --out runs/mlp_remote --only mlp_esm2
    # workstation
    rsync -a cluster:.../runs/mlp_remote runs/
    deepgolab run recipes/embedding_mlp_cafa3.yaml --out runs/mlp --predictions-from runs/mlp_remote

`--predictions-from DIR` reads `DIR/predictions/<predictor-id>__<aspect>__<fold>.npz` and uses
those score matrices instead of fitting the predictor; everything else (labels, weights, metrics,
targets, manifest) is computed locally.  The imported matrices are checked: same ontology release,
every protein of the fold present, all folds of the predictor present or none.  An imported
predictor needs neither its model nor its views, so the recipe runs even where the embeddings are
absent (a `precomputed` feature that cannot be satisfied is then a warning and its view is left
off; a predictor that still needs it fails with "needs view").  `manifest.json` records
`predictions_from` and marks each predictor with `fitted_in_this_run` and `imported_from`.

## Caching

Expensive intermediates (the built dataset, each predictor's per-fold scores) are cached under
`$PROTFUNC_DATA/cache/<kind>/` under the sha256 of a canonical JSON description of everything that
went into them.  A changed parameter therefore misses the cache by construction.  `--force`
recomputes and overwrites; `--no-cache` neither reads nor writes.

## The command line

| command | what it does |
|---|---|
| `deepgolab benchmark build RECIPE --out DIR` | Freeze the benchmark for reuse |
| `deepgolab benchmark verify DIR` | Check the frozen files |
| `deepgolab run RECIPE --benchmark-dir DIR --out RUN` | Run a study or published recipe against its frozen benchmark |
| `deepgolab run RECIPE [--out DIR] [--only P] [--aspect A] [--predictions-from DIR] [--force] [--no-cache] [--quiet]` | execute a recipe |
| `deepgolab data fetch NAME` | download and verify the resources of a snapshot lockfile |
| `deepgolab data build NAME [--out DIR]` | build a registered dataset and print its shape |
| `deepgolab eval --pred X.npz --truth Y.npz --ontology go.obo --metric cafa\|deepgo` | score one prediction |
| `deepgolab list KIND` | the registered parts of a kind |
| `deepgolab split FASTA --out DIR --identity 50` | identity split with DIAMOND or MMseqs2 plus a leak report |
| `deepgolab rebase OLD.obo NEW.obo [--annotations A.npz] [--lift]` | what moving between two GO releases does |

`deepgolab eval` takes the metric weights either ready-made (`--ia FILE.npy`, one weight per truth
column) or computed from a label matrix (`--ia-from LABELS.npz`): information accretion for
`--metric cafa`, DeepGO's information content for `--metric deepgo`.  `--relations deepgo`
selects the relation set that DeepGO's `Ontology(..., with_rels=True)` uses.

`deepgolab rebase` prints, and with `--out` writes, how many terms of the old release are unchanged
(`same`), became an alternative id (`alt_id`), have a single `replaced_by` (`replaced_by`), have
several replacements or only a `consider` (`dropped_ambiguous`), are obsolete without a
replacement (`dropped_obsolete`) or have vanished (`dropped_missing`).  With `--annotations` it
also moves a label or score matrix into the new release and reports the fate of every entry.

## Running on a cluster

Prefer ORIX for GPU training. Follow the [short utilisation test](../scripts/cluster/README.md) before
long jobs. The examples below use IBEX, the fallback for workloads that cannot sustain 75% on each GPU.

Training does not run on the workstation.  A recipe is run in two steps that need no new machinery,
because every predictor's scores are cached under the sha256 of everything that went into them
(dataset, aspect, terms, fit proteins, predictor parameters, seed, library version; **not** the device or the
machine): the predictor is trained on the cluster with `--only`, the cache entries are copied back, and the full
recipe is then run where the data and the evaluation live; the trained predictor is a cache hit.

    # once: code, the built dataset and the files it points to, and the Python environment
    ROOT=/ibex/scratch/projects/c2014/protfunc/<area>
    rsync -a --exclude __pycache__ python recipes snapshots  ibex:$ROOT/code/
    rsync -a $PROTFUNC_DATA/cache/dataset/<xx>/<key>          ibex:$ROOT/data/cache/dataset/<xx>/
    rsync -aR $PROTFUNC_DATA/./resources/<sha>/unpacked/data/go.obo  ibex:$ROOT/data/    # ontology of the dataset
    rsync -a $PROTFUNC_DATA/axioms                            ibex:$ROOT/data/             # recipe-specific files
    sbatch scripts/cluster/ibex_setup_env.sbatch $ROOT                                     # uv venv + torch

    # one job per aspect (GPU); the job writes ROOT/data/cache/prediction/... and ROOT/runs/<recipe>-<aspect>
    sbatch --job-name=dgz-mf scripts/cluster/ibex_run_recipe.sbatch $ROOT recipes/<recipe>.yaml <predictor-id> mf

    # collect: the new cache entries and the run directories (manifest.json holds the fit history)
    rsync -a ibex:$ROOT/data/cache/prediction/ $PROTFUNC_DATA/cache/prediction/
    rsync -a ibex:$ROOT/runs/                  runs/cluster/
    PROTFUNC_NO_TRAIN=1 deepgolab run recipes/<recipe>.yaml  # trained predictor = cache hit; evaluates everything

What makes this work, and what to watch:

* `PROTFUNC_NO_TRAIN=1` turns a cache miss of a `neural` predictor into an error instead of a training run;
  set it wherever training is not allowed.  If the error appears, the cache key differs from the cluster's.
* `deepgolab run --only <predictor> --aspect <mf|bp|cc>` fits and predicts one predictor for one aspect and
  evaluates it; targets of other predictors/aspects are not part of that run.  Its exit status is 1 when a
  published target of the selected part is missed; the job script accepts that.
* The recipe must give the same cache key on both machines: no machine-specific paths in predictor parameters
  (`$PROTFUNC_DATA` is expanded by the part that reads the file, as the `axioms` of the `el_embedding` scorer does)
  and `device: auto`.  The code must be the same commit; the library version string is part of the key, the
  commit is not, so rsync the committed tree.
* A `Dataset` records the absolute path of its ontology file; on another machine it is looked up under that
  machine's `$PROTFUNC_DATA/resources/<sha>/...`.
* The compiled extension `_core.abi3.so` is built on the workstation and is rsynced with `python/`; it needs
  glibc 2.34 at most (IBEX runs RHEL 9).  Rebuild it with `maturin develop --release` after Rust changes.

Nothing in a recipe knows about a cluster, and nothing has to: the runner caches every per-fold
score matrix under the sha256 of a canonical description of everything that went into it
(`$PROTFUNC_DATA/cache/prediction/`), and that description contains no machine-specific value.  A
step that needs a GPU is therefore run **where the GPU is**, and only the cache entry travels back.

1. Copy the code and the built dataset to the cluster (the dataset cache entry, the `go.obo` it
   points at, and nothing else; the raw archives are not needed):

        R=/ibex/scratch/projects/c2014/protfunc/<area>
        rsync -a --exclude .venv --exclude target --exclude runs --exclude .git ./ ibex:$R/repo/
        rsync -a --relative $PROTFUNC_DATA/./cache/dataset/<xx>/<hash> \
                            $PROTFUNC_DATA/./resources/<...>/go.obo   ibex:$R/data/

   `dataset.json` stores the absolute `ontology_path`, so rewrite that one string after copying
   (`sed -i "s#<local data root>#$R/data#" $R/data/cache/dataset/*/*/dataset.json`).

2. Build the environment there once (`scripts/cluster/README.md` has the exact commands: a venv,
   the CUDA torch wheel, and `maturin develop --release`, which needs Rust on the cluster).

3. Submit the expensive predictor alone:

        sbatch --job-name=cafa3_cnn --export=ALL,RECIPE=recipes/deepgoplus_cafa3.yaml,\
               ONLY=deepgocnn,OUT=runs/cafa3_cnn scripts/cluster/protfunc_run.sbatch

   `--only` runs that predictor and reports every target of the others as a failure without a
   value, so a partial run can never look like a reproduction.  What matters is the side effect:
   the prediction cache entries.

4. Bring the cache back and run the whole recipe locally, where the cheap steps (DIAMOND transfer,
   the combiner, the metrics) run in minutes and the trained predictor is a cache hit:

        rsync -a ibex:$R/data/cache/prediction/ $PROTFUNC_DATA/cache/prediction/
        deepgolab run recipes/deepgoplus_cafa3.yaml --out runs/cafa3

   The `manifest.json` of the local run records `cache.hits` for those entries, so the report says
   which numbers were computed here and which were imported.  A changed recipe (another seed, other
   hyper-parameters, a different term space) misses the cache by construction and has to be rerun on
   the cluster -- the cache cannot silently serve a stale model.


## Writing a new recipe

1. `deepgolab list datasets` and `deepgolab list predictors` for the names that exist.
2. Copy one of `recipes/*.yaml` and change the dataset, split and predictors.
3. Put the published numbers in `targets` with a `source` that quotes the table and the line of
   the paper text; never type a number from memory.
4. `deepgolab run recipes/your.yaml`.  Investigate every target that misses its tolerance; do not
   change the tolerance to make it pass.

## Running on a cluster

Training does not run on the workstation.  The runner needs nothing new for that: its cache is
content-addressed (`$PROTFUNC_DATA/cache/prediction/<sha256>/matrix.npz`, keyed by dataset, labels, split,
fitting proteins, predictor parameters and library version, not by machine or path), so a predictor can be
trained anywhere, its cache entries copied back, and the recipe re-run on the workstation, where those
predictors are then cache hits and only the post-processing and the metrics are computed.

1. **Code and data to the cluster** (once per change of code): `rsync -a python recipes snapshots scripts
   ROOT/code/` (the `_core` extension is built on the workstation; it needs glibc <= 2.34) and, for the dataset,
   the cache entry of the built dataset (`cache/dataset/<xx>/<key>/`), the resource directory the snapshot
   unpacked (`resources/<xx>/<sha256>/unpacked*`, no archive needed) and any embedding store the dataset refers
   to (`embeddings/<encoder>/`) into `ROOT/data/` (= `$PROTFUNC_DATA` there).  A saved dataset finds its ontology
   file and its embedding store under `$PROTFUNC_DATA` when the recorded absolute paths do not exist.
2. **Environment** (once): `sbatch scripts/cluster/deepgose_setup_env.sbatch ROOT` (uv, Python 3.12, torch), then
   `sbatch scripts/cluster/deepgose_fix_torch.sbatch ROOT`: IBEX's GPU drivers speak CUDA 12.8 at most, so the default
   torch wheel (CUDA 13) silently trains on the CPU ("driver too old" warning in the job log, 5x slower); the fix
   installs the CUDA 12.6 build.  The wheels are several GB and the compute nodes download slowly (about an hour for
   the first install; pass an existing uv cache as 2nd argument to skip that).  IBEX rejects `--partition=gpu`;
   `--gres=gpu:1` alone selects a GPU node.
3. **One job per predictor and aspect**: `sbatch scripts/cluster/deepgose_run.sbatch ROOT recipes/X.yaml PREDICTOR
   ASPECT [EPOCHS]`.  The job runs `run_recipe` for that aspect and predictor only (`--only` semantics), so the
   fit history and the metrics of that predictor are in `ROOT/runs/<recipe>-<predictor>-<aspect>/`, and the score matrices in
   `ROOT/data/cache/prediction/`.  `EPOCHS` replaces `epochs: N` for a timing test (a different cache key, the
   run directory gets `-test`).  On GPU partitions of ORIX the job must keep 75 % GPU utilisation; measure with a
   short test job first.
4. **Collect**: `scripts/cluster/deepgose_collect.sh ibex:ROOT recipes/X.yaml runs/X`.  It copies
   `ROOT/data/cache/prediction/` into `$PROTFUNC_DATA/cache/prediction/` and runs
   `PROTFUNC_NO_TRAIN=1 deepgolab run recipes/X.yaml --out runs/X` on the workstation.  With that variable the runner
   stops with an error that names the predictor (and aspect) instead of training it when a cache entry is missing.
   `manifest.json` lists every cache entry as `hit` or `computed`; a trainable predictor that shows `computed` was
   trained locally and must not be.

## Original method protocols

Use the [method guide](methods.md) for recipes that need different training and scoring environments, paired runs, or ensembles. Their command is `deepgolab method`. The [shared residue comparison](../recipes/comparisons/residue_models_deepfri.yaml) uses the standard `deepgolab run` command described here.
