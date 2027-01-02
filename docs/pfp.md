# Building a protein function predictor in Python

## What are we trying to estimate?

Let $p$ be a protein, $t$ a function and $c$ the context in which the claim is made (for example, species, tissue or assay). A useful target is

$$
s(p,t,c) \approx P(Y_{ptc}=1 \mid X_p, Z_t, c, D_{\rm fit}).
$$

$X_p$ can include sequence, structure and neighbours in an interaction graph. $Z_t$ can include a description, a place in an ontology, or simply the identity of the term. The function set can be GO, EC or a private vocabulary. The library asks for bounded scores. A score trained to rank annotations need not be a calibrated probability of biological function.

What we observe is different. At release $r$ we have an annotation relation $A_r$ with evidence, an ontology $O_r$ and a set of available measurements $X_r$. A missing annotation is usually **unknown**. It can reflect missing experiments or curation lag. Predicting a later annotation and predicting a biological activity are different statistical targets. Choose the observation policy, evidence filters and time interval before choosing a network.

## The boundary between a benchmark and a method

A split $S(D)$ gives fitting, validation and test indices $I,V,Q$. For an inductive protein split these are disjoint protein IDs. For an annotation forecast a protein can recur, but future labels, future graph edges and future fitted transforms must stay out of training. For a term holdout, split the protein–term relation and specify which term descriptions and axioms are available. Splitting protein IDs alone cannot implement that experiment.

For any method, the two essential operations are

$$
h = \operatorname{fit}(D_I,D_V;\lambda), \qquad
h(X_Q) \in [0,1]^{|Q|\times |T_{\rm out}|}.
$$

Here $\lambda$ is the researcher's choice of functions and hyperparameters. A nearest-neighbour method can store $D_I$ and average neighbours' labels at query time. A supervised model can learn parameters $\theta$. A hybrid can combine both using weights chosen on $V$. They all return the same kind of labelled score matrix. The evaluator alone receives $Y_Q$.

A common neural special case is

$$
s_\theta(p,t) = g\big(d_\theta(f_\theta(X_p),e_\theta(Z_t))\big),
\qquad
\hat\theta \in \arg\min_\theta
\frac{\sum_{p\in I,t} w_{pt}\,\ell(s_\theta(p,t),y_{pt})}{\sum_{p\in I,t}w_{pt}}
+ \alpha R(\theta,O_r).
$$

The protein encoder $f$, term encoder $e$, interaction $d$, score transform $g$, loss $\ell$, weights $w$ and constraint $R$ are mathematical choices. For a linear head the rows of its weight matrix already serve as term embeddings. For a cross-attention model the two encoders can be a single joint computation. Write either in ordinary PyTorch. For a graph network, constructing the graph, assigning node and edge features, message passing and pooling are separate choices inside the input function and model.

Training with binary cross-entropy on the whole annotation matrix treats absent entries as negative training targets. If explicit negatives and unknowns are distinguished, weight unknowns by zero and supply the observed-pair mask in the training objective. Masking every missing pair in a positives-only dataset leaves no negative signal. Use a justified sampling scheme or a positive–unlabelled objective instead.

Evaluation is another function. Project scores to the evaluation release, apply any specified hierarchy rules, then compare with held-out annotations. Define the output vocabulary using training data or an independently supplied vocabulary. Keep test-only terms in the recall denominator. Report how many positives were reachable. For a fixed decision threshold, choose it on validation data. Fmax on the test set describes a curve and does not choose a deployment threshold.

## Try a method on your own split

The [working example](../examples/python/predict.py) creates 18 synthetic proteins in six families, a three-term vocabulary, per-residue measurements and custom annotations. Run `python examples/python/predict.py` after installing DeepGO Lab. It fits a frequency baseline and a nearest-neighbour predictor on the same four families, reserves one family for validation and evaluates on the sixth. The numbers are a wiring check.

Here is a complete Python experiment from the repository root. It uses just NumPy and DeepGO Lab.

```python
import numpy as np
from deepgolab import pfp
from examples.python.predict import by_family, data

proteins, labels = data()

def fit(train, valid):
    # Estimate term frequencies on the fitting rows only.
    prior = train.labels.matrix.mean(axis=0).A1
    return lambda query: np.tile(prior, (len(query), 1))

result = pfp.run(proteins, labels, split=by_family, fit=fit)
print(result.report)
print(result.scores.terms.terms)
```

Supply your own data with `ProteinSet(ids, views)`. Each view is an ID-keyed dictionary or a store with `get(ids)` returning rows in order. A view can return strings, variable-length structures or precomputed embeddings. Supply labels using `ProteinTermMatrix.from_triples(ids, terms, rows, kind="labels")` with rows of the form `(protein_id, term_id, 1)`. Give `TermSpace(release, term_ids)` a stable release ID and ordered columns. The [example data function](../examples/python/predict.py) also shows construction from a dense matrix. A prepared DGL dataset supplies `dataset.proteins` and `dataset.labels_propagated[aspect]` directly. Subset both to the population behind your split.

The split can be a `Split` object, a callable receiving the inputs, or an existing partition from [the split library](../python/deepgolab/splits.py). Every ID gets exactly one of `train`, `valid`, `test` or `dropped`. Only train and test are required. An optional validation set reaches `fit` separately. The returned scores must be probabilities in query order and training term order. A labelled `ProteinTermMatrix` also permits a different row order because DGL can check and align the IDs. Use `result.predict(new_proteins)` to score further queries with the same checks and postprocessing.

For a five-fold experiment, let scikit-learn partition whole families. The number of distinct groups must be at least the number of folds.

```python
from sklearn.model_selection import GroupKFold
from deepgolab.types import Split

def partitions(proteins, k):
    groups = proteins.view("family")
    for _, held in GroupKFold(k).split(proteins.ids, groups=groups):
        roles = np.full(len(proteins), "train", dtype=object)
        roles[held] = "test"
        yield Split(proteins.ids, roles)

scores, report = pfp.cross_validate(
    proteins, labels, splits=partitions(proteins, 5), fit=fit
)
print(report["mean"], report["std"])
```

This example has no inner validation set. Reserve one inside the training part of each fold when tuning. Cross-validation calls `fit` afresh each time and restores out-of-fold rows to input order. Compare per-fold coverage before pooling. A zero in a pooled column can mean a fold lacked that term. Each protein must appear as a test case exactly once. Similarity, family and other scientific independence constraints depend on the split function you provide.

## Move to a published benchmark

The [enzyme example](../examples/python/ec.py) accepts the same fitting function on a real benchmark. Fetch the [DeepFRI data](datasets.md#deepfri_go-and-deepfri_ec) with `deepgolab data fetch deepfri` if needed, then run `python examples/python/ec.py`. The benchmark provides sequences and chain IDs. Its structure view contains identifiers only. A residue graph method also needs aligned coordinates.

On the published split the frequency baseline counts annotations on 15,551 training chains, reserves 1,729 validation chains and scores 1,919 test chains across 538 EC labels. Two other chains are excluded. Flat Fmax was 0.07783 on the 0.01 to 1.00 threshold grid. This is a check of the data and baseline. It does not evaluate the DeepFRI network or use GearNet's structure-loading exclusions.

## Bring an ordinary PyTorch model

Install the `models` extra. This example uses the same data and split. Swap either function independently. Batch inputs can be tensors, dictionaries, tuples or objects with a `.to(device)` method. Pass structured inputs as a single argument to `forward`.

```python
from functools import partial
import torch
from torch import nn
from deepgolab.nn.functional import torch_fit
from examples.python.predict import composition

def inputs(batch):
    return torch.as_tensor(composition(batch), dtype=torch.float32)

def model(train):
    return nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, len(train.terms)))

learn = torch_fit(
    model, inputs,
    loss=nn.BCEWithLogitsLoss(),
    optimizer=partial(torch.optim.AdamW, lr=0.001),
    probabilities=torch.sigmoid,
    epochs=2, batch_size=4, device="cpu",
)
result = pfp.run(proteins, labels, split=by_family, fit=learn)
print(result.fitted.history["best_epoch"])
print(result.fitted.model)
```

`model(train)` constructs a fresh module for every fit. Its arguments include the fold's term IDs and any training ontology. Use PyTorch modules and buffers for learned parameters and term-level inputs. The existing trainer handles batching, optimizer steps and validation. Validation loss chooses the checkpoint when early stopping is enabled and a validation set exists. The history counts epochs from zero. Save the module's `state_dict()` along with its term order, feature choices and split. An in-memory call does not persist an experiment automatically.

For a fitted preprocessing function, wrap `torch_fit` inside your own `fit(train, valid)`. Estimate the transform on `train.proteins`, bind it to the input function and call `learn(train, valid)`. Keep the resulting state local to that fit. Python closures, external files and backing stores are under the researcher's control. Partition checks prevent accidental cross-fold view lookups but cannot protect against arbitrary Python code reading future data.

### Partial observations and alternative objectives

When explicit observed pairs are available, pass `targets` and `loss` to `torch_fit`. Here `observed` is a set of pairs independently marked positive or negative. Missing entries in the label matrix are negative only inside that set. Observation status is passed to the loss during training and validation and never requested during inference.

```python
def targets(ids, terms, y):
    mask = y.new_tensor([[(p, t) in observed for t in terms.terms] for p in ids])
    return torch.stack([y, mask], dim=-1)

def masked_loss(logits, target):
    y, mask = target.unbind(-1)
    losses = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (losses * mask).sum() / mask.sum().clamp_min(1)
```

The example normalizes within each minibatch. The default validation summary weights batch losses by protein count. If you need an exact global normalization over observed pairs, a contrastive sampler or a joint optimizer for several networks, write your own `fit` and return a scoring function. A model can also define `regularizer()` returning a scalar training penalty and set `regularizer_weight` in `torch_fit`.

### Predict a term with no training annotations

The [two-encoder example](../examples/python/terms.py) asks what changes when a test term has no training annotations. It supplies an independent descriptor $z_t$ for every term, including C, then trains a shared scoring function

$$
s(p,t) = \sigma\left((W_p x_p + b_p)^\top (W_t z_t + b_t)\right).
$$

Run `python examples/python/terms.py`. The example removes C annotations from fitting and validation and gives every C entry zero loss weight. Otherwise binary cross-entropy would train the network to reject C for every protein. It retains C in the test annotations and the independently specified output space. This is a combined holdout of proteins and one label. The reported Fmax covers all test labels. A claim about zero-shot accuracy would require a separate evaluation of the held-out labels.

The synthetic descriptors make a precise check possible. Since $z_C=(z_A+z_B)/2$, the model must produce the mean of the A and B logits for C. The test verifies that identity and a zero training gradient on the C logits. The graph example below changes the protein representation. The same label encoder could score its pooled protein vectors.

### A graph is an input choice

The [graph example](../examples/python/graph.py) makes all the choices explicit in ordinary Python. Install the optional `graph` extra in a separate environment with `uv pip install -e '.[graph]'`, then run `python examples/python/graph.py`. It was tested with CPU PyTorch 2.8.0 and PyTorch Geometric 2.8.1. The latter uses a TorchScript API missing in the local PyTorch 2.16 build.

| Function | Choice in the example | A possible change |
|---|---|---|
| `contacts` | Residue tokens and one position per residue | Precomputed per-residue embeddings |
| `contacts` | Pairs within 8 Å, weighted by exponential distance decay | Nearest spatial neighbours |
| `graphs` | PyTorch Geometric batches, no padding | Supply cached graphs |
| `ContactNet` | Learned embedding and two graph convolutions | Any compatible message-passing module |
| `forward` | Mean pooling and linear term scores | Attention pooling and term embeddings |

The graph is a new illustrative method. DeepFRI's original LSTM features, adjacency normalization, concatenation and sum pooling remain in its [historical implementation](deepfri-recipes.md). Replacing that implementation would require comparing intermediate tensors and final scores on identical inputs and weights.

## Choose the evaluation contract

- Pass `terms=TermSpace(...)` to declare a fixed output vocabulary, including zero-shot terms with no fitting examples. A label encoder still needs independent information about those terms. This option alone does not hide training annotations or define a term holdout.
- Pass `postprocess=fn` to transform an identified score matrix. Pass `metrics=("fmax", my_metric)` where `my_metric(pred, truth, ontology)` receives aligned matrices and returns a scalar or dictionary. The default uses flat Fmax without a GO ontology. With GO, provide the matching ontology and choose propagation explicitly.
- For an existing predictor use `fit=pfp.from_predictor(MyPredictor)`. For a release interval, evidence filtering, fold ensembles or a fixed independent panel, use the [study runner](experiments.md). Expose the same fitting function through a small [plugin](plugins.md).

```python
from deepgolab.registry import register

@register("predictor", "my_method")
class MyMethod(pfp.FunctionalPredictor):
    def __init__(self, ontology=None):
        super().__init__(fit, ontology)
```

Put the fitting function and this adapter in the plugin module. Choose `method: my_method` in the study. The adapter defaults to fixed training settings. Set `needs_validation = True` on the class to request an inner validation fold. The study runner can then refit on the full outer training set with `valid=None`. For a custom fit, explicitly handle the refit policy. The study runner transfers chosen epochs automatically only for its built-in neural predictor.

The single-split Python entry point uses one annotation release. A temporal experiment needs both release snapshots, a rule for previously known annotations and an explicit ontology mapping. The study runner performs that projection at evaluation time. A researcher's method should never have to guess which release supplied a label.
