# Download and run pretrained models

The [first model release on Bio2Vec](https://bio2vec.net/data/deepgolab/models-v1/) contains **DeepGO Lab's independently trained weights**. Each method has separate downloads for molecular function (`mf`), biological process (`bp`) and cellular component (`cc`). All three branches run on CPU. The files contain SafeTensors and the ordered vocabularies needed for inference. They contain no training examples, optimizer state or third-party model weights.

| Model | Input | Download for all branches | Published scores matched |
|---|---|---:|---:|
| TALE | Protein FASTA | 140 MB | 1 of 6 |
| DeepGOZero | InterPro annotations | 466 MB | 8 of 25 |

These counts describe the original test sets. A score match means the absolute difference was at most 0.005, or 0.05 for minimum semantic distance (Smin). Both methods have partial matches. The separate [reproduction audit](../reports/library-status.md) also includes evaluations of files from the original authors. Those results do not describe these downloads.

## Install and inspect

Use Python 3.12, Rust and uv. Run the install commands from a source checkout.

```bash
git clone https://github.com/bio-ontology-research-group/DeepGOLab.git
cd DeepGOLab
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[models]'
deepgolab models list
deepgolab models info tale
deepgolab models info deepgozero
```

If your installation predates the move to Bio2Vec, update the checkout with `git pull --ff-only` and rerun the install command. Previously cached weights have identical hashes and can be reused.

Listing models and comparing scores work offline. Prediction automatically downloads the requested weights on first use. To prefetch one branch on a connected machine, run `deepgolab models download tale --aspect mf`. Omit `--aspect` to get all three. Files are cached under `$PROTFUNC_DATA/resources`, defaulting to `~/.cache/protfunc/resources`. Set `PROTFUNC_DATA` to the same data directory when reusing the cache. Add `--offline` to prediction to prohibit downloads.

Each download and subsequent cache hit must match the size and SHA-256 in the [installed catalog](../python/deepgolab/model_catalog.json). If verification fails, move the reported damaged file aside and repeat the download. The catalog fixes the release version independently of the current GitHub default branch.

## Predict from FASTA with TALE

```bash
deepgolab predict tale proteins.fasta --aspect mf --top-k 10 --out functions.tsv
```

Use plain FASTA with a unique first word after each `>`. Sequences can wrap across lines. Uppercase and lowercase letters are equivalent. The accepted alphabet is `ARNDCEQGHILKMFPSTWYVBOUXZ`. Remove gaps and stop symbols. The benchmark uses the **first 1,000 residues** and right-pads shorter inputs. Domains beyond that window cannot affect predictions.

The three models per branch use the [original training recipe](../recipes/tale/ours.yaml) and the [TALE data/ours split](https://github.com/Shen-Lab/TALE/tree/13c0638989b340d1bffce3d1dcd751bcd5d16215/data/ours). Scores are the mean of the three sigmoid probabilities. There is no similarity search. For TALE+ see the [separate recipe](methods.md#tale-and-tale). The [benchmark report](../reports/retrained-equation-606236.json) provides Fmax and precision–recall area for the TALE row of [Table 3](https://yiheng-zhu.github.io/Yiheng/papers/1/TALE_Bioinformatics_2021.pdf).

## Predict from InterPro domains with DeepGOZero

Provide a plain two-column file with a tab between the protein ID and each InterPro domain ID. Use one row per pair, without a header. The following example demonstrates the input layout.

```bash
printf 'example1\tIPR022379\nexample1\tIPR006044\nexample2\tIPR006045\n' > domains.tsv
deepgolab predict deepgozero domains.tsv --aspect cc --out functions.tsv
```

DeepGOZero requires a separate domain annotation step for new sequences. Repeat a protein identifier for each domain. Duplicate pairs count once. Unknown domains are ignored if a protein has at least one match in the 26,406-entry training vocabulary. A protein with no recognized domains stops the run. This avoids silently generating an empty-input prediction.

The [Swiss-Prot recipe](../recipes/deepgozero_swissprot.yaml) selected epochs 92, 19 and 16 for molecular function, biological process and cellular component. The download covers the supervised terms. It omits the extra ontology rows used for zero-shot classification. The [retraining results](../reports/retraining-results.md) cover nine protein-level metrics and 16 individual GO term ranking scores. The catalog uses [journal Table 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC9235501/) for all 16 rankings, including the seven biological process targets revised after the preprint.

## Interpret the output

Each tab-separated row contains the input protein ID, branch, GO identifier and raw model score. By default the command returns up to ten terms per protein per branch. Use `--min-score 0.1` to filter scores below 0.1, or `--top-k 25000` to retain all modeled terms. With no `--out`, output goes to standard output. Lower `--batch-size` to 1 for limited memory.

Scores are direct model outputs. They can include ontology roots and broad functions. Treat them as predictions. The benchmark's DeepGOZero evaluator additionally propagates scores to ancestors and applies its own threshold rules. Use the [evaluation procedure](../benchmarks/score_paired.py) for score comparisons. A top-ten file drops most ranking information.

## Python

```python
from deepgolab.pretrained import catalog, download, predict

print(list(catalog()))
download("tale", "mf")
for row in predict("tale", "proteins.fasta", aspect="mf", top_k=5, offline=True):
    print(row.protein, row.term, row.score)
```

## Release verification

The [exporter](../benchmarks/export_models.py) checked the training data hashes, run settings, validation checkpoints and label order. It reloaded each SafeTensors file and compared every output column with the stored test predictions for eight proteins per TALE member and 32 proteins per DeepGOZero branch. Across all 12 networks the largest absolute difference was below 0.000002. These spot checks verify conversion. The published score comparisons use the original full test predictions from our training runs.
