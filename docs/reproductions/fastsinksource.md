# FastSinkSource

[Benchmark results, limitations and commands](../archive-benchmarks.md#fastsinksource)

## Sources and references

* **FastSinkSource paper (verified primary authors and DOI)**:
  Law, J. N., Kale, S. D. & Murali, T. M. (2021, advance access October 2020).
  *Accurate and efficient gene function prediction using a multi-bacterial network.*
  Bioinformatics, 37(6), 800–806.
  DOI: [10.1093/bioinformatics/btaa885](https://doi.org/10.1093/bioinformatics/btaa885)
  (bioRxiv preprint: [10.1101/646687](https://doi.org/10.1101/646687))
* **Original SinkSource and SinkSource+ paper**:
  Murali, T. M., Dyer, M. D., Badger, D., Tyler, B. M. & Katze, M. G. (2011).
  *Network-based prediction and analysis of HIV dependency factors.*
  PLoS Computational Biology, 7(9), e1002164.
  DOI: [10.1371/journal.pcbi.1002164](https://doi.org/10.1371/journal.pcbi.1002164)
* **Note on Youngs et al. (2013)**:
  Youngs, N., Penfold-Brown, D., Drew, K., Shasha, D. & Bonneau, R. (2013),
  *Parametric Bayesian priors and better choice of negative examples improve protein function prediction*,
  Bioinformatics, 29(9), 1190–1198, DOI: [10.1093/bioinformatics/btt110](https://doi.org/10.1093/bioinformatics/btt110),
  are **not** the authors of SinkSource or FastSinkSource; Law, Kale & Murali (2021) cite Youngs et al.
  (2013) for choosing non-ancestral negative GO examples when running negative-clamped algorithms
  (`SinkSource` / `FastSinkSource`), whereas positive-only `SinkSource+` / `FastSinkSource+` requires no
  negative examples. `deepgolab.fastsinksource.select_non_ancestral_negatives` provides this negative
  selection rule as an optional preprocessing helper.
* **Upstream repositories**:
  [https://github.com/Murali-group/FastSinkSource](https://github.com/Murali-group/FastSinkSource)
  (redirects to [https://github.com/Murali-group/annotation_prediction](https://github.com/Murali-group/annotation_prediction),
  licensed under GPL-3.0) and
  [https://github.com/Murali-group/multi-species-GOA-prediction](https://github.com/Murali-group/multi-species-GOA-prediction).

DeepGO Lab implements FastSinkSource and SinkSource(+) from scratch in `python/deepgolab/fastsinksource.py`
(Apache-2.0, derived purely from the published mathematical formulations without copying GPL-3.0 code) and
recipe `recipes/methods/fastsinksource.yaml`. **No published benchmark match is claimed**: the sequence-only network recovered the published evaluation population.
The full combined-network evaluation remains open.

## Algorithm implemented

Given an undirected non-negative graph $G = (V, E, W)$ with $W_{vv} = 0$, positive nodes $V^+$ clamped to
$r(v) = 1$, optional negative nodes $V^-$ clamped to $r(v) = 0$ (empty when `use_negatives: false`), an
artificial negative sink node $t$ ($r(t) = 0$) connected to every unknown node $v \in V^0 = V \setminus (V^+ \cup V^-)$
with edge weight $\lambda \ge 0$ (`lambda_sink`), and multiplicative damping $\alpha \in (0, 1]$:

$$r(v) = \alpha \frac{\sum_{u \in V^0} W_{vu} r(u) + \sum_{u \in V^+} W_{vu}}{\sum_{u \in V} W_{vu} + \lambda}
\qquad \forall v \in V^0.$$

In matrix form over $V^0$, $r_0 = \alpha P r_0 + f$ where $P_{vu} = W_{vu} / (d(v) + \lambda)$ and
$f_v = \alpha \sum_{u \in V^+} W_{vu} / (d(v) + \lambda)$.

* **FastSinkSource+** (`alpha < 1`, `use_negatives: false`, `lambda_sink >= 0`; recipe default
  `alpha: 0.95`, `lambda_sink: 1.0`): positive-unlabeled propagation with geometric contraction.
* **FastSinkSource** (`alpha < 1`, `use_negatives: true`): clamps negative examples $V^-$ to $0$.
* **SinkSource+** (`alpha: 1.0`, `use_negatives: false`, `lambda_sink > 0`): Murali et al. (2011)
  undamped positive-only harmonic flow with artificial sink $\lambda$.
* **SinkSource** (`alpha: 1.0`, `use_negatives: true`, `lambda_sink: 0.0`): Murali et al. (2011)
  Dirichlet energy minimizer $\min_{r_{V^0}} \frac{1}{2} \sum_{(u,v) \in E} W_{uv}(r(u) - r(v))^2$.

### Formal lower and upper error bounds

Starting monotone power iteration from $r_0^{(0)} = \mathbf{0}$, every iterate $r_0^{(k)} = \alpha P r_0^{(k-1)} + f$
satisfies $0 \le r_0^{(k-1)} \le r_0^{(k)} \le r_0^* = (I - \alpha P)^{-1} f$. Because $\|P\|_\infty \le 1$,
for $0 < \alpha < 1$ the remaining infinite tail is bounded uniformly in $\ell_\infty$ norm (Law, Kale &
Murali, 2021):

$$r_0^{(k)}(v) \;\le\; r_0^*(v) \;\le\; r_0^{(k)}(v) + \frac{\alpha}{1 - \alpha} \left\|r_0^{(k)} - r_0^{(k-1)}\right\|_\infty.$$

Iteration halts as soon as the guaranteed upper-bound error $\epsilon_k = \frac{\alpha}{1 - \alpha}\|r_0^{(k)} - r_0^{(k-1)}\|_\infty \le \text{tol}$
(or using `rho / (1 - rho)` with $\rho = \|P\|_\infty < 1$ when `alpha == 1.0` and `lambda_sink > 0`),
saving both lower-bound converged scores (`scores`) and upper bounds (`upper_bounds`).

## Required preprocessing

1. **Graph construction**: Build a single combined symmetric non-negative interaction graph (e.g.,
   within-species STRING edges combined with cross-species BLAST bit-score homology edges as in Law, Kale &
   Murali, 2021) or pass multiple networks with `network_weights` for linear combination.
2. **Evidence-code and ontology filtering**: Law, Kale & Murali (2021) restrict training positives to
   experimental GO evidence codes (`EXP`, `IDA`, `IPI`, `IMP`, `IGI`, `IEP`) propagated up the GO DAG via
   `is_a` and `part_of`. Perform ancestor closure on `train_labels` before running `fastsinksource`.
3. **Negative selection (only when `use_negatives: true`)**: Either supply explicit `-1` entries in
   `train_labels` (for example via `select_non_ancestral_negatives` following Youngs et al., 2013) or use
   `negative_mode: all_other_train`.

## File inputs and outputs (`allow_pickle=False`)

`fastsinksource` shares the exact `allow_pickle=False` NPZ input contract of
[GeneMANIA](genemania.md#file-inputs-and-outputs-allow_picklefalse) (`INPUT_DIR/<aspect>.npz` or shared
`INPUT_DIR/networks.npz` + `INPUT_DIR/<aspect>.npz`).

### Output directory (`OUTPUT_PARENT/<aspect>/`)

* `predictions.npz` (`allow_pickle=False`): `ids` `(N_test,)`, `terms` `(T,)`, `scores` `(N_test, T)`
  (`float32`, guaranteed lower bounds in `[0, 1]`), and `upper_bounds` `(N_test, T)` (`float32`,
  guaranteed upper bounds in `[0, 1]`).
* `convergence.npz` (`allow_pickle=False`): `terms` `(T,)`, `iterations` `(T,)` (`int32`),
  `max_upper_error` `(T,)` (`float64`), and `converged` `(T,)` (`bool`).
* `summary.json`: input counts, variant name (`FastSinkSource+`, `FastSinkSource`, `SinkSource+`, or
  `SinkSource`), iteration/error statistics, hardware/timing metadata, optional metrics, and limitations.

## Runnable example

CLI invocation (once integrated with `deepgolab method`):

```sh
deepgolab method recipes/methods/fastsinksource.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

Self-contained Python example using `$TMPDIR`:

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab import fastsinksource

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # 4-node path p1 -- q1 -- q2 -- p2
    np.savez_compressed(
        root / "mf.npz",
        nodes=np.array(["p1", "q1", "q2", "p2"], dtype=str),
        row=np.array([0, 1, 2], dtype=np.int64),
        col=np.array([1, 2, 3], dtype=np.int64),
        weight=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        train_ids=np.array(["p1", "p2"], dtype=str),
        test_ids=np.array(["q1", "q2"], dtype=str),
        terms=np.array(["GO:0003677"], dtype=str),
        train_labels=np.array([[1], [0]], dtype=np.int8),
    )

    summary = fastsinksource.run(
        root,
        out,
        "mf",
        config={"alpha": 0.8, "lambda_sink": 1.0, "use_negatives": False, "tol": 1e-9},
    )
    preds = np.load(out / "predictions.npz", allow_pickle=False)
    # Exact analytical values: q1 = 268/925, q2 = 16/185
    print("q1, q2:", preds["scores"][:, 0].tolist(), "variant:", summary["variant"])
```

Set `PROTFUNC_NO_TRAIN=1` to block fitting on evaluation-only machines.

## Shortcomings relative to the published papers

1. **Full-graph propagation vs two-stage core-to-target bacterial transfer**: For 200 bacterial species,
   Law, Kale & Murali (2021) found it fastest and slightly more accurate to run FastSinkSource first on the
   subnetwork of core species carrying experimental annotations and then transfer those scores in one weighted
   BLAST step to unannotated target organisms. This module propagates directly over whatever graph is
   supplied in `root`.
2. **Rank-squeezing early exit vs uniform $\ell_\infty$ score tolerance**: Law, Kale & Murali (2021) also
   study stopping once the lower/upper intervals $[L^{(k)}(u), U^{(k)}(u)]$ of the top-$K$ nodes become
   pairwise disjoint so rankings can no longer swap. Here stopping uses the uniform $\ell_\infty$ error
   bound $\epsilon_k \le \text{tol}$ (default `1e-6`), which guarantees both score accuracy to `tol` and
   rank stability for all pairs separated by more than `tol`.
3. **No supervised network-weight fitting**: Unlike GeneMANIA, FastSinkSource combines multiple networks
   only via user-supplied `network_weights` or uniform weights.
4. **Transductive graph coverage and flat term outputs**: Out-of-network proteins score `0.0`, and scores
   are not hierarchically post-processed across the GO DAG.
