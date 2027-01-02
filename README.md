# DeepGO Lab

DeepGO Lab is a Python library for building and evaluating protein function prediction methods. Supply a function that learns from labelled proteins and returns a scorer for new proteins. You can choose the split, inputs, model and evaluation independently. Recipes record repeatable experiments.

- [Design a new method in Python](docs/pfp.md) from the mathematical problem, with working examples for neighbour transfer, PyTorch, zero-shot term prediction and residue graphs.
- [Follow the hands-on tutorial](docs/tutorial.md) to build predictors, reproduce 27 CAFA3 scores and assemble DeepGOPlus. [Lesson 5](docs/tutorial.md#5-build-deepgozero-with-mowl) builds DeepGOZero with mOWL.
- [Download pretrained models](docs/models.md) and predict from FASTA or InterPro domains.
- [Use precomputed features](docs/precomputed-methods.md) with Domain-PFP, goPredSim, InterPro2GO, DPFunc and HiFi-NN.
- [Explore ten more methods](docs/reference-methods.md) and [check published scores against fresh training and archived outputs](docs/archive-benchmarks.md).
- [Build benchmarks](docs/benchmarks.md) from Swiss-Prot releases, FASTA or your own annotations and ontologies.
- [Run cross-validation and temporal tests](docs/experiments.md) or [register your own Python method](docs/plugins.md).
- [Build a predictor](docs/methods.md) with sequence, structure, domain or interaction data.
- [Compare results](reports/library-status.md) from fresh training, released weights and saved predictions.
- [Investigate score differences](reports/score-discrepancies.md) involving data releases, model settings and evaluation code.

[Reproduce a paper from its recipe](docs/reproduce.md) or [check the latest recipe audit](reports/recipe-runs.md).
The [catalogue](reproductions/catalog.yaml) separates training, released predictions and component checks.

## Install from source

Use Python 3.12, Rust and uv. Run these commands in the repository root.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[dev,nn,ml,replay]'
deepgolab --version
deepgolab list encoders
```

The Python package and command are both named `deepgolab`. If you used the working name `protfunc`, update Python imports to `deepgolab` and reinstall from this checkout. The old command remains an alias. Existing caches, `PROTFUNC_DATA` and downloaded datasets still work.

## Predict with our retrained models

Run these commands after installation. For prediction alone, the smaller install is `uv pip install -e '.[models]'`.

```bash
deepgolab models list
deepgolab models info tale
deepgolab predict tale proteins.fasta --out predictions.tsv
```

The first prediction downloads verified weights from [Bio2Vec](https://bio2vec.net/data/deepgolab/models-v1/) automatically. TALE takes FASTA and matched 1 of 6 published scores. DeepGOZero takes InterPro annotations and matched 8 of 25. See the [input examples and limitations](docs/models.md).

## Reproduce a method

Run `deepgolab reproduce deepgose --describe` to see the full DeepGO-SE network, split, training settings and ensemble rule without starting a job. The [recipe guide](docs/reproduce.md) distinguishes new fits, inference with released weights and checks on saved scores.

Try the [worked CAFA3 example](docs/tutorial.md#3-reproduce-a-table) with archived alignments, or use the [DeepGO-SE example](docs/methods.md#deepgo-se) for a comparison against published Swiss-Prot scores. The [recipe guide](docs/recipes.md) explains how to build new experiments. The [test instructions](docs/methods.md#install-and-test) cover optional tools and data requirements.
