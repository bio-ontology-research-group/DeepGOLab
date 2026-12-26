# recipes and the command line

A **recipe** is a YAML file that names a dataset, an ontology closure, a split, one or more
predictors, an optional combiner and post-processing, the metrics, and the published numbers it
claims to reproduce.  `protfunc run` executes it and writes a run directory that contains the
predictions, the metrics, a manifest of everything that went into the numbers, and a reproduction
report.  Nothing in a recipe is Python: a recipe can only name parts that are in the registry
(`protfunc list predictors|metrics|splits|datasets|...`).

    protfunc run recipes/deepgoplus_cafa3_baselines.yaml

The runner refuses to produce a number it did not compute.  Any failing step aborts the run; a
target whose predictor was skipped (`--only`) is reported as a failure without a value, never as a
pass.  `protfunc run` exits with status 1 if any target is outside its tolerance.

## The schema

`protfunc.recipe.Recipe` is a pydantic model with `extra="forbid"` at every level: an unknown or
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

## Caching

Expensive intermediates (the built dataset, each predictor's per-fold scores) are cached under
`$PROTFUNC_DATA/cache/<kind>/` under the sha256 of a canonical JSON description of everything that
went into them.  A changed parameter therefore misses the cache by construction.  `--force`
recomputes and overwrites; `--no-cache` neither reads nor writes.

## The command line

| command | what it does |
|---|---|
| `protfunc run RECIPE [--out DIR] [--only P] [--force] [--no-cache] [--quiet]` | execute a recipe |
| `protfunc data fetch NAME` | download and verify the resources of a snapshot lockfile |
| `protfunc data build NAME [--out DIR]` | build a registered dataset and print its shape |
| `protfunc eval --pred X.npz --truth Y.npz --ontology go.obo --metric cafa\|deepgo` | score one prediction |
| `protfunc list KIND` | the registered parts of a kind |
| `protfunc split FASTA --out DIR --identity 50` | identity split with DIAMOND or MMseqs2 plus a leak report |
| `protfunc rebase OLD.obo NEW.obo [--annotations A.npz] [--lift]` | what moving between two GO releases does |

`protfunc eval` takes the metric weights either ready-made (`--ia FILE.npy`, one weight per truth
column) or computed from a label matrix (`--ia-from LABELS.npz`): information accretion for
`--metric cafa`, DeepGO's information content for `--metric deepgo`.  `--relations deepgo`
selects the relation set that DeepGO's `Ontology(..., with_rels=True)` uses.

`protfunc rebase` prints, and with `--out` writes, how many terms of the old release are unchanged
(`same`), became an alternative id (`alt_id`), have a single `replaced_by` (`replaced_by`), have
several replacements or only a `consider` (`dropped_ambiguous`), are obsolete without a
replacement (`dropped_obsolete`) or have vanished (`dropped_missing`).  With `--annotations` it
also moves a label or score matrix into the new release and reports the fate of every entry.

## Running on a cluster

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
        protfunc run recipes/deepgoplus_cafa3.yaml --out runs/cafa3

   The `manifest.json` of the local run records `cache.hits` for those entries, so the report says
   which numbers were computed here and which were imported.  A changed recipe (another seed, other
   hyper-parameters, a different term space) misses the cache by construction and has to be rerun on
   the cluster -- the cache cannot silently serve a stale model.


## Writing a new recipe

1. `protfunc list datasets` and `protfunc list predictors` for the names that exist.
2. Copy one of `recipes/*.yaml` and change the dataset, split and predictors.
3. Put the published numbers in `targets` with a `source` that quotes the table and the line of
   the paper text; never type a number from memory.
4. `protfunc run recipes/your.yaml`.  Investigate every target that misses its tolerance; do not
   change the tolerance to make it pass.
