# Recipe validation on 2 January 2027

[Per-measure results](recipe-validation.json) record the comparisons from the catalogue commands below. These runs used archived data, with no new full benchmark training. In total, 115 of 121 measures fell within the stated tolerances. The measures include multiple metrics for the same model and 64 values from one table. They do not count independently reproduced methods. For Fmax, ROC area, precision–recall area and weighted F1 the absolute tolerance is 0.005. For DeepGO-SE minimum semantic distance it is 0.05.

| Catalogue run | Evidence used | Within tolerance |
|---|---|---|
| deepgose-released | Corrected weights, rebuilt Swiss-Prot splits | 12 of 12 |
| deepgozero-table8 | Released ROC curves and test predictions | 64 of 64 |
| deepfri2-sequence-released | Published sequence predictions | 6 of 6 |
| deepgo-released | Published predictions with historical rounding | 15 of 15 |
| protnote | Five sets of archived logits | 2 of 2 |
| clean-replay | Saved distances | 1 of 1 |
| pfresgo-replay | Saved predictions | 1 of 3 |
| tale-released | TALE, TALE+ and DIAMOND scores | 14 of 18 |

The PFresGO misses were molecular function (0.7000 against 0.6917) and cellular component (0.6516 against 0.6737). TALE missed both molecular function measures. TALE+ missed both biological process measures. DIAMOND matched all six. These discrepancies also appear in the [earlier comparisons](library-status.md). See [the investigations](score-discrepancies.md) before attributing a discrepancy to a publication.

For each entry use `deepgolab reproduce NAME --inputs locations.yaml --out run-directory`. Start from [the input template](../reproductions/inputs.example.yaml). The [DeepGO-SE walkthrough](../docs/methods.md#deepgo-se) explains the corrected cellular component weights and frozen dataset. The separate frequency, diffusion, curve, InterPro mapping, DPFunc and HiFi-NN checks also ran against the available archives. A successful example run does not establish benchmark parity.

## Compatibility with earlier training runs

The new adapters [rescored 22 values from nine saved runs](recipe-rescoring.json). The largest absolute change from the earlier library report was 2.23 × 10⁻¹⁶ or less. This comparison measures compatibility across versions, independently of agreement with a paper.

| Family | Branches rescored | Values |
|---|---|---|
| DeepFRI PDB | Molecular function | 1 |
| DeepGraphGO | All three | 3 |
| PU-GO and BCE | All three | 6 |
| TALE and TALE+ with the DIAMOND baseline | Molecular function, original and filtered splits | 12 |

## DeepGO-SE training checks

Building the dataset from the pinned training archive produced a verified 17-file benchmark. Each branch instantiated a network with 225,344,737 parameters and checked a forward pass on training features. The respective supervised term counts for molecular function, biological process and cellular component were 6,851, 21,356 and 2,829.

| Branch | Train | Validation | Test |
|---|---|---|---|
| Molecular function | 38,533 | 1,901 | 2,845 |
| Biological process | 52,584 | 2,870 | 3,275 |
| Cellular component | 52,072 | 2,964 | 4,221 |

The [original DeepGO-SE reader](https://github.com/bio-ontology-research-group/deepgo2/blob/58bb521c4199119f5410c55e6bd643077b85cfad/deepgo/data.py) uses identifier-length filters. Comparing its arrays against the library for all three branches gave the same class and relation indexes and the same four sets of normalized axioms in order. The respective counts were 93,014, 15,254, 82,198 and 122,907. The general reader accepted 140,738 simple subclass axioms. This changes the loss during training and cannot be detected by checking inference weights. The effect on final scores remains unmeasured.

A small end-to-end test fits two models, selects one by validation loss, reloads weights and produces scores. Tests also cover changed inputs, parameter validation, non-default architectures and archive guards. Fresh ten-member fits on all three GO branches remain unverified. The [coverage guide](../docs/recipe-coverage.md) maps the other recipes to their input requirements.

## Yeast input checks

The original yeast archive produced six networks of 6,400 genes each. The three annotation levels contain 17, 74 and 154 terms. For each level, the GeneMANIA, Mashup and deepNF readers returned the same training and held-out identifiers. The test sets contain 889, 886 and 813 annotated genes, respectively. These checks cover alignment and partitioning only.

## Test coverage

All 92 catalogue entries resolved to a recipe and a sequence of stages. The catalogue labels 35 as fresh training. Other entries include inference, transfer, cross-validation, experiments with prepared features and archive checks. Inspect a plan with `deepgolab reproduce deepgose --describe`. Resolving a plan does not check that a user has the external inputs or optional dependencies to execute it.

The CPU suite (`python -m pytest -m 'not slow and not gpu'`) passed 1,040 tests and skipped 13. Seven additional slow tests passed separately, including small training runs and an independent evaluation comparison. The remaining 40 slow or GPU tests were outside this validation.
