# Ten additional prediction methods

Choose a method by the evidence you have. Each link explains the input files, model settings, tests and differences from the publication. A working implementation can produce scores on new inputs without establishing that it recovers a paper's benchmark.

| Method | Inputs | Approach | Citations |
|---|---|---|---:|
| [Blast2GO](reproductions/blast2go.md) | Sequence alignments, GO annotations | Evidence-weighted annotation rule | [12,023](https://openalex.org/W2164154943) |
| [GeneMANIA](reproductions/genemania.md) | Gene networks, known functions | Network integration and label propagation | [4,926](https://openalex.org/W1985213868) |
| [DeepGO](reproductions/deepgo.md) | Sequence, interactions, ontology | Hierarchical convolutional classifier | [632](https://openalex.org/W2615066396) |
| [DeepEC](reproductions/deepec.md) | Protein sequence | Enzyme classifier cascade | [347](https://openalex.org/W2953321375) |
| [Mashup](reproductions/mashup.md) | Multiple networks | Diffusion, low-dimensional vectors and SVMs | [282](https://openalex.org/W2556519015) |
| [deepNF](reproductions/deepnf.md) | Multiple networks | Autoencoder and SVMs | [250](https://openalex.org/W2951422523) |
| [GOLabeler](reproductions/golabeler.md) | Sequence and annotation features | Rank candidate GO terms | [220](https://openalex.org/W2951731136) |
| [NetGO](reproductions/netgo.md) | Sequence features and interactions | Rank with network evidence | [160](https://openalex.org/W2951282333) |
| [Wei2GO](reproductions/wei2go.md) | Sequence and domain hits | Weight transferred annotations | [19](https://openalex.org/W4225769528) |
| [FastSinkSource](reproductions/fastsinksource.md) | Interaction network, known functions | Iterative label propagation | [2](https://openalex.org/W3092795937) |

The last column records OpenAlex counts for the linked papers on 29 December 2026. A single record can miss citations to other versions. GeneMANIA uses the server paper. Eight records have more than 100 citations. Wei2GO and FastSinkSource add comparisons across two different prediction tasks. This is a selection across method families, not a citation ranking of the whole field.

## What has been checked

All ten worked examples ran on small inputs, both directly and through the recipe runner.
The [benchmark guide](archive-benchmarks.md) records fresh DeepGO and yeast training,
the FastSinkSource evaluation split, the NetGO frequency baseline and the official DeepEC example.
The [DeepGO scoring replay](#reproduce-original-deepgo-table-3) uses the authors' predictions.
Wei2GO's nine scores use the released precision–recall and distance curves.
The [transfer and graph checks](#checks-on-real-inputs-from-deepgraphgo) use another dataset.
GOLabeler and NetGO still lack historical inputs for the full rankers.
The rankers use the published XGBoost pairwise objective. For historical comparisons, supply
the original ProFET features instead of relying on the smaller fallback descriptor set.
None of these ten has every published benchmark reproduced from raw inputs.

## Run a method

Install the [method dependencies](methods.md#install-and-test) and work from the checkout. Use the input layout on the chosen method page. For example, after preparing the files for Blast2GO, run

```sh
deepgolab method recipes/methods/blast2go.yaml run --aspect mf --root inputs/blast2go --out runs/blast2go
```

Use `mf`, `bp` or `cc` for the three Gene Ontology branches and `ec` for DeepEC. Keep separate output directories for different methods and experiments. Each successful run writes a summary, the settings, recipe checksum, elapsed time and method-specific outputs under the requested branch. Some recipes fit a model. Check the method page before running on a login node. The [downloadable models](models.md) have a separate registry. Adding a recipe does not add trained weights.

## Reproduce original DeepGO Table 3

The [journal table](https://academic.oup.com/bioinformatics/article/34/4/660/4265461) evaluates the original DeepGO on CAFA3. Use the authors' archived predictions with the [DeepGO recipe](../recipes/methods/deepgo.yaml). This path needs pandas and scikit-learn and runs on a CPU. It does not train or load neural weights.

```sh
mkdir -p inputs/deepgo
curl -fL https://raw.githubusercontent.com/bio-ontology-research-group/deepgo/7bf22d73fd2ee6210512a0e359b63d0911e26f22/eval_data.tar.gz -o inputs/deepgo/eval_data.tar.gz
for aspect in mf bp cc
do
  deepgolab method recipes/methods/deepgo.yaml score --released \
    --aspect "$aspect" --root inputs/deepgo --out runs/deepgo-table3
done
```

The [scorer](../benchmarks/deepgo_table3.py) checks the archive checksum before reading any legacy pandas objects, verifies the protein and term counts and checks the label matrix against the full annotations. Each branch produces `comparison.md` and `scores.json`. To regenerate the [combined results](../reports/deepgo-table3.json), run

```sh
python benchmarks/deepgo_table3.py inputs/deepgo/eval_data.tar.gz
```

All 15 reported measures match at two decimal places under the historical threshold convention. The [rounding comparison](../reports/score-discrepancies.md#original-deepgo-and-score-rounding) shows which results change when that step is omitted. The [other archive checks](archive-benchmarks.md) include Wei2GO Tables 3 and 4 and the NetGO frequency baseline.

## Checks on real inputs from DeepGraphGO

These tests use the [DeepGraphGO data](methods.md#deepgraphgo) to check the implementations across methods. They do not use the original studies' evaluation cohorts.

### Transfer from sequence alignments

Both methods saw the same 7,755 DIAMOND alignments between 490 validation proteins and a training set of 51,549 proteins. Only 362 queries had a hit. The evaluation includes all 490. We restricted the training annotations to the FASTA roster, which excludes 8,721 extra identifiers in the annotation table. The data lack evidence codes and domain hits. We recorded unknown evidence as `NR`, so Blast2GO uses weight 0.5 and Wei2GO falls back to unit evidence weighting. Blast2GO uses percent identity. No domain hits or Annex links were added.

| Method | Molecular function Fmax | Coverage at best threshold |
|---|---:|---:|
| Blast2GO | 0.3413 | 57.35% |
| Wei2GO | 0.4455 | 56.53% |

Run with DIAMOND 2.1.11 and the July 26, 2026 GO basic release. The [run record](../reports/transfer-validation.json) includes hashes of the sequence, annotation, alignment and ontology files. Use a new output directory.

```sh
bash benchmarks/transfer_validation.sh inputs/deepgraphgo inputs/go-basic.obo runs/transfer-check
```

### Network equations

On the [prepared DeepGraphGO graph](../recipes/methods/deepgraphgo.yaml), keep only mapped training nodes, symmetrize by maximum weight and select the 512 highest-degree proteins. The induced graph has 5,214 edges. The check compares GeneMANIA and FastSinkSource with independent dense linear solves and verifies the FastSinkSource upper bounds. It also checks the Mashup equilibrium equation and both stages of deepNF preprocessing. The [largest absolute error](../reports/network-equations.json) was below 0.000000003. The test does not fit an autoencoder or classifier.

```sh
python benchmarks/network_equations.py runs/deepgraphgo/mf
```

On this graph the deepNF walk and positive pointwise mutual information matrices also matched the [authors' preprocessing functions](https://github.com/VGligorijevic/deepNF/blob/74702751238fcf2bec9b8f92e09e18ce64bc2f06/preprocessing/_preprocessing.py#L86-L130) exactly after replacing the obsolete NumPy `np.float` alias with `float`. The script above uses independent NumPy equations so it runs without the upstream repository.
