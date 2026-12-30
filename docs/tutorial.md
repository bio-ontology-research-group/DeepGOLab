# Build and reproduce protein function predictors

Suppose a query protein has one strong sequence match annotated with one function and two weaker matches annotated with another. Should one strong match outweigh two weaker ones? Start with scores you can check by hand, then test the same rules against the original DeepGOPlus benchmark.

| Lesson | What you build | What you can check |
|---|---|---|
| [1. Transfer functions](#1-transfer-functions) | Naive, DiamondBLAST and DiamondScore | Six predictions by hand |
| [2. Add a method](#2-add-a-method) | A nearest-neighbour predictor | Five folds and later annotations |
| [3. Reproduce a table](#3-reproduce-a-table) | The CAFA3 baseline experiment | 27 published scores |
| [4. Assemble DeepGOPlus](#4-assemble-deepgoplus) | A neural network plus sequence transfer | Agreement with the reference recipe |
| [5. Build DeepGOZero](#5-build-deepgozero-with-mowl) | InterPro features and mOWL embeddings | Held-out GO classes |

Follow [Install from source](../README.md#install-from-source) with the listed extras and run the commands in the checkout root, in the same Bash shell. Use a fresh output directory each time. Lessons 1, 2 and 4 work offline after installation. Lesson 3 uses a 1.07 GB archive. Lesson 5 includes a small offline example and an optional archive check. All five run on CPU without training a neural network.

## 1. Transfer functions

Run the [complete Python example](../examples/tutorial/transfer.py).

```bash
python examples/tutorial/transfer.py
```

The training set has three proteins. A carries the label `red`. B and C carry `blue`. Query Q matches A, B and C with alignment bit scores of 60, 30 and 10 respectively. A larger bit score means a stronger match. The second query has no hits. These labels and alignments are synthetic.

| Rule | Q, red | Q, blue | No hit, red and blue |
|---|---|---|---|
| Naive | 1/3 | 2/3 | 1/3 and 2/3 |
| DiamondBLAST | 60/60 | 30/60 | 0 and 0 |
| DiamondScore | 60/100 | (30 + 10)/100 | 0 and 0 |

Naive counts labelled training proteins and ignores the query. DiamondBLAST takes the strongest match carrying each label and divides by the strongest match overall. DiamondScore sums the evidence from all matches carrying a label and divides by the total over **all** retained matches. A protein can have several functions, so the scores need not add up to one.

The example constructs a `ProteinSet` for each population, a sparse matrix of training labels and a `HitTable` attached to the queries as `hits:diamond`. These lines are the model itself.

```python
from deepgolab.registry import build

model = build("predictor", {"name": "alignment_transfer", "score": "bitscore_weighted"})
model.fit(train, labels)
scores = model.predict(queries)
```

Change the voting rule to `max_bitscore_norm` and you have DiamondBLAST. The example checks both against the hand calculations and the named presets. No sequence search is needed because the input already contains the alignments.

**Try a different cutoff.** In a copy of the example, change the E-value of Q's match to C from `1e-4` to `1e-2`. The default cutoff of 0.001 now excludes C. Predict which check will fail before running it. DiamondScore should give red 60/90 and blue 30/90. Change its expected row accordingly. The strongest matches and the frequency baseline stay the same.

## 2. Add a method

Can we transfer labels without alignments? Represent each protein by its amino acid composition, find the closest training proteins by cosine distance, then average their label rows. With three neighbours, a label found in two gets a score of 2/3.

The [predictor](../examples/experiments/custom.py) registers the name `composition_neighbors`. Its `fit` method stores only the current training rows. Its `predict` method retrieves the neighbours for each query and multiplies their weights by the training label matrix. This is where you can implement a new scoring rule.

### Write three comparable recipes

```bash
work=runs/tutorial
python examples/tutorial/prepare.py "$work"
cat "$work/three.yaml"
cat "$work/custom.py"
```

The [preparation script](../examples/tutorial/prepare.py) copies the small FASTA and two annotation tables, then writes three versions of the [same study](../examples/experiments/demo.yaml). Only `method` differs. In `prior.yaml` it is `naive`. In `one.yaml` and `three.yaml` the argument `k` sets the number of neighbours.

```yaml
method:
  name: composition_neighbors
  params: {k: 3}
```

All three recipes declare the same feature and plugin so the benchmark and code checksums agree. The baseline ignores the feature. Review the Python file before using `--trust-plugins`, which allows that code to execute.

### Freeze the split and run all three methods

```bash
deepgolab benchmark build "$work/prior.yaml" --trust-plugins --out "$work/data"
deepgolab benchmark verify "$work/data"
for method in prior one three; do
  deepgolab run "$work/$method.yaml" --trust-plugins \
    --benchmark-dir "$work/data" --out "$work/$method" --quiet
done
```

Each of the 20 historical proteins belongs to one of five folds. Each round uses 16 for fitting and four for testing. Each fitted model also scores the same three proteins that gained a label later. The ensemble averages the five scores for each protein and label. The later annotations never select the neighbours.

### Compare like with like

```bash
python - "$work" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
reports = {m: json.loads((work / m / "metrics.json").read_text())
           for m in ("prior", "one", "three")}
assert len({r["benchmark_sha256"] for r in reports.values()}) == 1
for name, report in reports.items():
    held = report["cross_validation"]["pooled"]
    later = report["independent_test"]["ensemble"]
    print(name, round(held["metrics"]["fmax"], 3), round(later["metrics"]["fmax"], 3),
          later["coverage"]["missing_terms"])
PY
```

Fmax is the best F1 score across a range of score thresholds. The first column of scores pools each protein's one held-out prediction. The second evaluates the averaged predictions on later gains.

```text
prior 0.497 0.333 ['future']
one 0.387 0.4 ['future']
three 0.474 0.333 ['future']
```

These toy scores illustrate the calculation. Three later proteins give little evidence for choosing a model. Choose settings on the historical data and reserve the later panel for the final comparison.

**Can folding recover missing labels?** Look at `data/folds.json` and `data/changes.json` under the tutorial directory. Only P1 originally carries `rare`. The model that holds P1 out cannot predict it, so the historical models cover 20 of 21 positive pairs. Four members can score `rare` for P20 later. None can learn `future` for P4. It stays in the recall denominator. P8's later annotation has evidence code IC and the later filter accepts only EXP.

**Try ten folds.** Change `folds: 5` to `folds: 10` in all three generated recipes and use new directories for the benchmark and results. Changing only the predictor's `k` lets you reuse the existing benchmark. For identity groups, separate evidence filters or different ensemble rules, see [experiment recipes](experiments.md).

## 3. Reproduce a table

The [CAFA3 recipe](../recipes/deepgoplus_cafa3_baselines.yaml) checks Table 2 of the DeepGOPlus **preprint**. It uses the authors' training examples, test proteins, Gene Ontology (GO) graph and DIAMOND alignments. DGL recomputes the predictions and metrics from those inputs. A fresh sequence search would introduce another variable.

The [snapshot](../snapshots/cafa3_deepgoplus.yaml) pins the archive checksum. It includes Python pickle files, so use a trusted source. Set `PROTFUNC_DATA` to your existing data directory if you already have the archive. The commands below use a new output directory.

```bash
recipe=recipes/deepgoplus_cafa3_baselines.yaml
paper=runs/tutorial-cafa3
deepgolab data fetch cafa3_deepgoplus
deepgolab benchmark build "$recipe" --out "$paper/data"
deepgolab benchmark verify "$paper/data"
deepgolab run "$recipe" --benchmark-dir "$paper/data" --out "$paper/scores" --no-cache
head -n 37 "$paper/scores/reproduction.md"
```

Check the build report for 60,156 training, 6,685 validation and 3,328 test proteins. The baselines use both training and validation labels, as in the authors' original training file. The test labels enter evaluation only. The historical Smin evaluation uses information content calculated from training **and test** annotations. The recipe also reports a separate CAFA evaluation with weights from training and validation only.

There are three methods, three GO branches and three metrics. Fmax measures the best balance of precision and recall. AUPR measures area under the precision–recall curve. Smin measures the smallest semantic error across thresholds, so lower is better. Inspect `reproduction.md` for the target and tolerance of each row. In the tutorial run, **27 of 27** passed and 22 matched to three decimal places.

| Method | Branch and metric | Target | Obtained |
|---|---|---|---|
| Naive | Molecular function AUPR | 0.130 | 0.130 |
| DiamondBLAST | Biological process Smin | 25.320 | 25.293 |
| DiamondScore | Molecular function Fmax | 0.509 | 0.509 |

The DiamondBLAST difference of 0.027 is below the Smin tolerance of 0.05. Fmax and AUPR each allow 0.005. Keep those tolerances fixed when investigating a discrepancy.

**Why are there four predictors for three methods?** Open `scores/metrics.md` under the CAFA3 directory and compare `naive` and `naive_paper` under `deepgo_eval`. The authors' script divides each non-root term count by the largest such count in the branch. The equation divides by the number of proteins, as in lesson 1. The recipe runs both versions. Molecular function AUPR changes from 0.130 to 0.158 on the fixed threshold grid. Only the script's version matches the target. See the [evaluation notes](reproductions.md) for details.

## 4. Assemble DeepGOPlus

What changes when we add a neural network to DiamondScore? The [assembly script](../examples/tutorial/hybrid.py) starts with the baseline recipe and keeps its benchmark. It writes a new YAML file and checks every setting against the [reference recipe](../recipes/deepgoplus_cafa3.yaml), apart from the name and description. It copies the 18 target values and their sources from the reference. This step requires no data download.

```bash
python examples/tutorial/hybrid.py runs/tutorial-hybrid.yaml
head -n 85 runs/tutorial-hybrid.yaml
```

Read the generated recipe in this order.

1. **Build the sequence predictor.** The one-hot featurizer represents each sequence in 21 channels over 2,000 positions. DeepGOCNN applies convolution filters of several widths and keeps the strongest response from each filter. A sigmoid output per term allows several functions per protein. Binary cross-entropy trains the outputs against the known labels.
2. **Fix the vocabulary.** `fit_scope: dataset` trains one network across all three GO branches. `terms: paper` selects the authors' 5,220 output terms. The network fits the training rows and uses validation loss to select the stopping epoch.
3. **Keep validation independent.** `valid_fit_folds: [train]` restricts DiamondScore to training labels when predicting validation proteins. For test queries it uses the original training and validation reference set.
4. **Combine predictions.** The first component is DiamondScore. Its weight is α. DeepGOCNN gets 1 − α. Search 0.40 through 0.69 in steps of 0.01 on validation data separately for each branch. At α = 0.60, component scores of 0.80 and 0.30 give 0.60.
5. **Apply the original evaluation.** Propagate the maximum score to GO ancestors, including those outside the current branch. `joint_zero_from` restores the joint CNN vocabulary for the zero threshold, where dropping tiny probabilities from a sparse file would otherwise change the result.

The 18 targets cover DeepGOCNN and the combined DeepGOPlus model. Validating the recipe checks the configuration only. For an actual retraining run, use the [cluster instructions](recipes.md#running-on-a-cluster) with the generated recipe and compare its report with [earlier training runs](../reports/library-status.md).

## 5. Build DeepGOZero with mOWL

How can a protein get a score for a GO term that never appeared as a training label? DeepGOZero learns a representation for each protein from its InterPro domains. It also learns a representation for each GO class from logical statements called axioms. A class can occur in the axioms even when its column is withheld from the protein labels. This is the **zero-shot** case.

### Build both recipes without training

Use the source checkout and a Java runtime. The example was tested with Python 3.12 and OpenJDK 21. The optional `owl` extra pins [mOWL's ELEm implementation](https://github.com/bio-ontology-research-group/mowl/blob/d80e160fbae90555a138cc17e0a9010ac09d515e/mowl/nn/el/elem/module.py) to the source revision used here. Its [dependency list](https://github.com/bio-ontology-research-group/mowl/blob/d80e160fbae90555a138cc17e0a9010ac09d515e/setup.py) also fixes the unavailable `temp` dependency in the 2.1.0 release. Use a separate environment so mOWL's SciPy requirements leave your other experiments unchanged.

```bash
uv venv --python 3.12 .venv-owl
source .venv-owl/bin/activate
uv pip install --torch-backend cpu -e '.[models,owl]'
uv pip check
python examples/tutorial/zero.py runs/tutorial-zero
```

The [builder](../examples/tutorial/zero.py) writes two editable Swiss-Prot recipes. The first combines DeepGOZero and DiamondScore with equal weights. The second withholds 16 GO classes across the three branches and scores them directly, without sequence transfer or propagation. Both use the original domain encoder. The quick check uses [five tiny axioms](../examples/tutorial/toy.norm) and two synthetic protein inputs. Expect these shapes.

```text
Domain inputs (2, 26406) -> protein vectors (2, 1024)
Supervised logits (2, 2), held-out logits (2, 1)
```

Each row belongs to a protein. The first two output columns correspond to supervised classes. The additional column is for a class that only appeared in the axioms. A logit is the raw score before applying the sigmoid function. The weights are random here, so there is no accuracy estimate.

### Connect the protein and GO embeddings

Open `runs/tutorial-zero/deepgozero_mowl.yaml`. These are the main components under the neural predictor's `params`. The generated file also pins the axiom checksum and carries the full training schedule.

```yaml
featurizer: {name: view, view: domains, shape: [26406]}
encoder: {name: mlp, hidden: 1024, residual: true, norm: layer, dropout: 0.1}
scorer:
  name: mowl_elem
  axioms: "$PROTFUNC_DATA/axioms/deepgozero_2021-11-16/go.norm"
  margin: 0.1
loss: bce
```

1. **Encode the protein.** Each of 26,406 indicators records whether a domain is present. The residual neural network maps this vector into 1,024 dimensions.
2. **Represent the ontology.** mOWL's `ELEmModule` represents each GO class by a centre and radius in the same number of dimensions. Relations have translation vectors. The [adapter](../python/deepgolab/nn/mowl_el.py) reserves one extra relation for `hasFunction`. The class table starts with the supervised vocabulary, followed by the additional classes from the axioms.
3. **Score a function.** For protein vector **p**, class centre **c**, relation vector **h** and radius **r**, the probability is `sigmoid(p · (c + h) + |r|)`. This is the custom part of the scorer. It reads mOWL's trainable parameters directly, so the protein loss and ontology loss update the same class embeddings.
4. **Combine the losses.** Binary cross-entropy measures agreement with the known labels. The scorer adds mOWL's unit-norm penalty and the mean loss of each nonempty axiom group. The adapter sends subclass, conjunction and disjointness statements to `gci0`, `gci1` and `gci1_bot`. An existential restriction on the left goes to `gci3`, one on the right to `gci2`.

To see the zero-shot step, follow these lines in the builder. The class index comes from the axiom table. Using the supervised column index here would miss the very class we want to score.

```python
index = head.axioms.class_index()
held_ids = torch.tensor([index[t] for t in held], dtype=torch.long)
unseen = head.score_classes(proteins, held_ids)
probabilities = torch.sigmoid(unseen)
```

**Try changing the axioms.** In a copy of `toy.norm`, remove the line ending in `Nothing` and point the toy scorer to your copy. The disjointness group disappears. The third class still occurs in the other statements and can still be scored.

### Check the original molecular function vocabulary

This optional check uses the [DeepGOZero archive](../snapshots/deepgozero_swissprot.yaml), about 8.32 GB before unpacking. Use a trusted archive because it contains Python pickles. Set `PROTFUNC_DATA` to your existing data root to reuse it. Otherwise the example below uses a directory inside `runs`.

```bash
export PROTFUNC_DATA="${PROTFUNC_DATA:-$PWD/runs/tutorial-data}"
deepgolab data fetch deepgozero_swissprot
python examples/tutorial/zero.py runs/tutorial-zero-archive --archive
```

The snapshot unpacks the tables. The builder reads `data/go.norm` from the archive if needed and checks its SHA-256 digest. The archive contains 6,868 molecular function identifiers. As in the published recipe runner, the example excludes 17 non-primary identifiers using the original GO graph. Of the 6,851 remaining terms, 6,846 are supervised and five are held out. The check uses the real ontology and the InterPro features of the first two molecular function test proteins. It reads no test labels into the model. It evaluates 80,942 subclass, 11,811 conjunction, 30 disjointness and 31,404 existential axioms.

### What counts as a reproduction?

The new recipes use mOWL's current geometry and losses. For example, mOWL includes a radius term in the conjunction loss and handles disjointness explicitly. The [historical implementation](reproductions.md) follows the original authors' code. The builder drops the original score targets for this variant. For a direct comparison to the publication use the [original DeepGOZero recipe](../recipes/deepgozero_swissprot.yaml) or its [zero-shot counterpart](../recipes/deepgozero_swissprot_zeroshot.yaml).

The lesson ends before fitting. To compare implementations later, keep the same benchmark and score the same held-out terms using the area under the ROC curve per term. Use the [cluster workflow](recipes.md#running-on-a-cluster) with the mOWL extra and a GPU build of PyTorch. Keep the data loader at zero worker processes to avoid forking the Java virtual machine.

## Design your own experiment

For a new Swiss-Prot question, start with the [85% sequence identity example](../examples/experiments/deepgoplus.yaml) and supply the release catalog and both GO files described in the [study guide](experiments.md). To test a new encoder, change just that component using the [plugin guide](plugins.md). Keep the same proteins, evidence rules, folds and metrics for the comparison. Remove published targets when changing the benchmark. Record the new result separately from the original reproduction.
