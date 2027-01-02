# Writing a new prediction method

For a first experiment, [bring your own split and model in Python](pfp.md). Registration is optional.

A plugin is Python code that registers an implementation under a name. It can define a complete learning algorithm, change one part of an existing neural model or introduce a benchmark or evaluation function. DGL supplies the folds, historical labels, scoring panel and report.

## Run the example

The [example plugin](../examples/experiments/custom.py) transfers labels from neighbours in amino acid composition space. Its [recipe](../examples/experiments/custom.yaml) uses five folds and a fixed independent panel. Install the ML dependencies from the [installation guide](../README.md#install-from-source) first.

```bash
deepgolab run examples/experiments/custom.yaml --trust-plugins --out runs/neighbours
```

The recipe names the module, the predictor and its parameters.

```yaml
plugins: [custom.py]
predictors:
  - name: composition_neighbors
    params: {k: 3}
```

Point `plugins` at Python files relative to the recipe or installed modules such as `my_lab.methods`. Importing a plugin executes code with your account's permissions. Review the files before passing `--trust-plugins`. Use that flag for both `benchmark build` and `run` when a recipe declares plugins. Python callers pass `trust_plugins=True` to `run_study`, `build` or `Recipe.load`. Standard published recipes also support plugins. Use `run_recipe(Recipe.load(path, trust_plugins=True), out)` for those.

Plugin names must be unique within a Python process. Restart Python after editing a loaded plugin. The run records the hashes of the listed module files. Pin any packages, helper modules and external data used by that code separately.

## Implement a predictor

Subclass `deepgolab.predictors_base.Predictor` and register the class. Its constructor receives the recipe parameters. The runner also supplies `ontology` if your constructor declares that argument.

```python
from deepgolab.predictors_base import Predictor
from deepgolab.registry import register
from deepgolab.types import ProteinTermMatrix


@register("predictor", "my_model")
class MyModel(Predictor):
    trains = True
    needs_validation = True
    required_views = ("sequence",)

    def fit(self, train, labels, valid=None, valid_labels=None):
        self.terms = labels.terms
        self.model = fit_my_algorithm(
            train.view("sequence"), labels.matrix, valid, valid_labels
        )
        return self

    def predict(self, proteins):
        scores = self.model.predict(proteins.view("sequence"))
        return ProteinTermMatrix(proteins.ids, self.terms, scores, "scores")
```

Supply your own `fit_my_algorithm` and return a probability matrix with one row per query and one column per term. The [complete neighbour example](../examples/experiments/custom.py) needs no additional implementation. Use the IDs and `view` method of the supplied protein subset. Raw backing stores may include rows belonging to other folds.

DGL checks prediction IDs, ontology version, output vocabulary and finite probabilities in the range zero to one. Optional `save(path)` persists a fitted model. Mark algorithms that require training with `trains = True` so the training guard applies. A method with `needs_validation = True` must also handle the final refit without a validation set. For custom selection rules, retain the chosen settings in the plugin or implement a trainer hook. Each model is constructed afresh for refitting. The built-in neural predictor automatically carries forward the chosen epoch count.

## Register individual functions

The decorator accepts classes and functions. For instance, this function measures the mean number of calls per query at a configurable cutoff.

```python
from deepgolab.registry import register


@register("metric", "calls_per_query")
def calls(pred, truth, ontology, cutoff=0.5):
    return {"all": float((pred.matrix >= cutoff).nnz / len(pred.proteins))}
```

```yaml
evaluation:
  metrics:
    - fmax
    - {name: calls_per_query, params: {cutoff: 0.4}}
```

In a [study](experiments.md), these are the extension points used during benchmark preparation.

| Registry kind | Recipe setting | Contract |
|---|---|---|
| `source` | `training.dataset` or test dataset | `fn(spec, base)` returns the [release mapping](bench-sources.md) |
| `annotation_filter` | `annotations.filter` | `fn(rows, **params)` returns protein IDs mapped to term sets |
| `folds` | `training.split.method` | `fn(ids, sequences, taxa, *, fractions, seed, base, **params)` returns a `Split` |
| `view` | `features` with `kind: plugin` | `fn(sequences, *, base, cache, **params)` returns a supported dataset view |

Pass source-specific settings in `source_params` and split settings in `split.params`. A custom partition must use every key in the supplied fractions exactly as a group name and assign each eligible protein once. A custom method is responsible for its own similarity audit. A feature hook receives only the sequences from that release. Use a sparse matrix with a named column vocabulary or an embedding view backed by an embedding store.

```yaml
features:
  - name: domains
    kind: plugin
    plugin: my_domain_reader
    params: {path: signatures.tsv}
```

During fitting and scoring use these registry kinds.

| Registry kind | Recipe setting | Contract |
|---|---|---|
| `featurizer`, `encoder`, `scorer`, `loss` | Neural predictor parameters | [Neural component interfaces](neural.md) |
| `trainer` | `training.trainer` | `fn(model, train, labels, valid, valid_labels, **params)` returns a fitted predictor |
| `combiner` | `combiner` | Class with `from_scores(scores, truth, ontology=..., **params)` and `combine(scores)` |
| `postprocess` | `postprocess` list | Constructor returning a function from scores to scores |
| `metric` | `evaluation.metrics` | `fn(pred, truth, ontology, **params)` returns named scores or one scalar |
| `ensemble` | `evaluation.independent_test.ensemble` | `fn(members, **params)` returns a score matrix for the same query IDs |

Use `predictors` in place of `method` to supply one predictor or several in combination order. A combiner is required when there are multiple components. The combiner learns from inner validation predictions. The ensemble aggregates different folds only after model selection.

```yaml
plugins: [my_lab.methods]
predictors:
  - name: neural
    params:
      featurizer: {name: onehot, preset: deepgoplus}
      encoder: {name: my_graph_encoder, hidden_dim: 512}
      scorer: {name: flat}
      loss: {name: my_ontology_loss}
      trainer: {epochs: 20, batch_size: 32}
```

The encoder and loss in this fragment are user-defined. For algorithms that jointly consume several modalities or need a different training loop, register the complete predictor.
