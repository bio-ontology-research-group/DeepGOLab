# Using precomputed protein features

Five recipes accept precomputed inputs. The [feature catalog](../python/deepgolab/features/feature_catalog.json) pins the six prepared files by SHA-256. They contain no GO or EC labels, predictions or trained weights. The distribution totals 97,674,348 bytes. The files have been tested locally and over a temporary HTTP mirror. Public Bio2Vec hosting is pending.

## What the tests establish

| Recipe | Real input | Evidence | Still open |
|---|---|---|---|
| [Domain-PFP](reproductions/domainpfp.md) | NetGO InterPro hits | [9/9 scores from weights](../reports/domainpfp-netgo-weights.json) | Training and fusion inference |
| [goPredSim](reproductions/gopredsim.md) | CAFA3 SeqVec | [Two of three rounded scores](../reports/gopredsim-cafa3.json) | Molecular function difference |
| [InterPro2GO](reproductions/interpro2go.md) | Swiss-Prot domains | [16,125 test rows](../reports/interpro2go-swiss.json) | No matching published split |
| [HiFi-NN](reproductions/hifinn.md) | ESM-2 layer 32 | [83 example proteins](../reports/hifinn-example.json) | Full paper evaluation |
| [DPFunc](reproductions/dpfunc.md) | ESM-2 layer 31, coordinates and domains | [32 proteins, one checkpoint](../reports/dpfunc-sample.json) | Full ensemble and splits |

The five checks use public inputs or released models. None establishes agreement after retraining. For training support and optional inputs, follow the recipe links above. The scripts below run from a [source installation](methods.md#install-and-test). Use recent PyTorch with restricted checkpoint loading for the neural examples.

## Load prepared files

Set `FEATURES` to the directory containing the six NPZ files. Use the installed checksums to verify the data before opening them.

```python
import os
from deepgolab.features.bundles import catalog, resolve
from deepgolab.features.domains import DomainStore
from deepgolab.domainpfp import load_domain_hits

directory = os.environ["FEATURES"]
name = "deepgozero-2021_04-interpro"
path = resolve(name, directory=directory)
store = DomainStore.load(path, catalog()[name]["sha256"])
print(store.matrix.shape)  # (77647, 26406)
hits = load_domain_hits(resolve("domainpfp-netgo-mf-interpro", directory=directory))
print(len(hits))  # 63110
```

For a hosted copy, pass `base_url=os.environ["FEATURE_MIRROR"]` instead of `directory`. Set that variable to the URL of the folder containing the files. The client downloads into DeepGO Lab's snapshot cache. It checks size and SHA-256 on access. The same directory can serve all six files. Include the adjacent JSON descriptions and preserve the filenames. Review the source terms and attribution before redistribution.

Rows belong to a specific dataset release. Use `store.rows(ids, sequences)` to reorder the Swiss-Prot matrix while verifying sequence identity, or `store.write_hits(path, ids, sequences)` to export two-column input. The three NetGO files contain identifier-to-domain pairs, including a dash for an empty hit list. Their alignment depends on the original NetGO identifiers. The neural samples include sequence hashes, model identifier, revision and layer. They store residue vectors in half precision and the readers promote them to float32. A newly computed file may be numerically equivalent while having a different checksum. Use a new version when distributing rebuilt inputs.

## Domain-PFP

Download [data.zip](https://kiharalab.org/domainpfp/data.zip) and [saved_models.zip](https://kiharalab.org/domainpfp/saved_models.zip). Set `WEIGHTS` to the extracted folder containing `netgo_mf`, `netgo_bp` and `netgo_cc`. Use a fresh output directory.

```sh
python benchmarks/domainpfp_netgo.py data.zip --from-weights "$WEIGHTS" --export-features "$OUTPUT"
python benchmarks/domainpfp_netgo.py data.zip
```

The first command builds and reloads the three domain files, checks all assignments against the source and makes fresh predictions on 505 molecular function, 491 biological process and 268 cellular component rows. It uses the test labels independently of the archived predictions. The recipe follows the reference implementation's zero-based distance cutoff, includes ties and weights neighbors by inverse distance. Fmax, area under the precision-recall curve and minimum semantic distance agree to three decimal places with [Table 1](https://www.nature.com/articles/s42003-023-05476-9/tables/1).

The second command [recalculates all 36 published values](../reports/domainpfp-netgo.json) from saved predictions, including BLAST and protein interaction combinations. The nine domain-only values overlap the first check. The scorer follows the paper's ontology and information-content conventions, including test annotations in frequency counts for evaluation only.

## goPredSim

Place the [upstream source ZIP](https://codeload.github.com/Rostlab/goPredSim/zip/refs/heads/master) as `gop.zip`, the [CAFA3 benchmark](../snapshots/cafa3_official.yaml) as `benchmark20171115.tar`, and `goPredSim/goa2017/seqvec_goa_2017.100.h5` from [Zenodo](https://zenodo.org/records/14260590) as `seqvec_goa_2017.100.h5` under `INPUTS`. The script checks the source archive digest from the tested revision `77476889b6b5d0bf4fdaf50024851c2a61ab513a`. A changed upstream archive will fail that check.

```sh
python benchmarks/gopredsim_cafa3.py "$INPUTS" --prepare
```

The search covers 3,328 queries and 303,975 reference proteins. It caches the union of nearest neighbors and ties for this fixed query set. Omit `--prepare` only when reusing your own unchanged search cache. It cannot serve new queries. The recipe uses a shared lookup across branches and rounds confidence to two decimals. The scorer propagates terms over is-a and part-of links, removes roots, averages precision over called proteins and recall over all eligible proteins, and tests thresholds 0.01 through 1.00. Seven branch rows had no resolvable non-root truth under the 2016 ontology.

For the no-knowledge test, Fmax was 0.371 for biological process and 0.573 for cellular component, rounding to the [published](https://doi.org/10.1038/s41598-020-80786-0) 0.37 and 0.57. Molecular function was 0.489 versus 0.50 ± 0.03. The reason for that residual difference remains unresolved. The upstream reference bank stays on Zenodo.

## InterPro2GO

Use the unpacked [DeepGOZero data directory](../snapshots/deepgozero_swissprot.yaml) and the [archived mapping](https://release.geneontology.org/2021-11-16/ontology/external2go/interpro2go) whose own version date is 2020-12-05.

```sh
python -m deepgolab.features.domains "$DATA/swissprot_exp.pkl" "$OUTPUT"
python benchmarks/interpro2go_swiss.py "$DATA" "$OUTPUT/deepgozero-2021_04-interpro.npz" interpro2go "$RUN" \
    --sha d0ed1a52c5fa40763205786d677fa6cf848cb2b9a0a92e91d2216f734b78eb13
```

All 317,557 memberships and 2,371 empty rows are retained. The check compares every test sequence and domain set with the original split. F1 was 0.531 for molecular function, 0.317 for biological process and 0.216 for cellular component. Proteins can appear in several branches.

## HiFi-NN

Set `MODEL` to the `HiFiNN/ModelData` folder inside [HiFiNN.zip](https://zenodo.org/records/15013616). Use the released example FASTA, checkpoint, vector index, ordered IDs and EC labels from that folder together. The similarly named iterative clustering file contains 207 proteins, all present in this index. It cannot provide an independent test of these weights.

```sh
python benchmarks/esm2_residues.py "$MODEL/cluster30_seqs_missing_ec_removed.fasta" "$OUTPUT/hifinn-83-esm2-t33-l32.npz" --layer 32
python benchmarks/hifinn_example.py "$MODEL" "$OUTPUT/hifinn-83-esm2-t33-l32.npz"
```

Skip the first command if using the staged features. The benchmark runs the released projection and searches 274,201 reference vectors. All 83 queries have distinct identifiers from the reference set. The recipe called 59 proteins, matching the full label set for 33. Micro F1 was 0.450 including partial EC identifiers. Layer 33 gave zero correct calls in a diagnostic run. Layer 32 is required for this checkpoint. The [article](https://doi.org/10.1016/j.isci.2025.112480) reports separate evaluations.

## DPFunc

In `DP`, put [LargeScaleData.zip](https://drive.google.com/file/d/1qrxbkk450GJzhVfqnAN9Ms798owrq96n/view), and copy these files directly from the [tested revision](https://github.com/CSUBioGroup/DPFunc/tree/c5faf4df4e29b7d264ccb14d88254a136b54f4b2) into the same directory, keeping their basenames.

- `DataProcess/data_dpfunc/id_map.pkl` and `DataProcess/data_dpfunc/all_protein_interpros.pkl`
- `data/inter_idx.pkl` and `mlb/mf_go.mlb`

Use the first molecular-function checkpoint from the [model archive](https://drive.google.com/file/d/1V0VTFTiB29ilbAIOZn0okBQWPlbOI3wN/view). The benchmark checks the pinned mappings, vocabulary and checkpoint. The sample takes the first 32 test1 sequences shorter than 500 residues with mapped domains and an accession, in FASTA order. These are selection restrictions. The resulting F1 cannot be compared with the full paper score.

```sh
python benchmarks/dpfunc_sample.py "$DP" --prepare
python benchmarks/esm2_residues.py "$DP/dp32.fasta" "$DP/dp32.npz" --layer 31
python benchmarks/dpfunc_sample.py "$DP" --residues "$DP/dp32.npz" --features "$OUTPUT/dpfunc-mf-test1-32.npz"
python benchmarks/dpfunc_sample.py "$DP" --features "$OUTPUT/dpfunc-mf-test1-32.npz" --weights "$DP/DPFunc_model_mf_0of3model.pt"
```

Only the last command is needed with prepared features. Preparation checks each AlphaFold DB v6 C-alpha sequence against the input, then packs coordinates, 9,206 residue vectors and domain indices in the original order. Evaluation uses the 12 Å contact cutoff. The single model produced 61 correct calls among 147 at threshold 0.5 for 228 in-vocabulary non-root labels, giving micro F1 of 0.325. This check uses the [upstream demo](https://github.com/CSUBioGroup/DPFunc/blob/c5faf4df4e29b7d264ccb14d88254a136b54f4b2/DPFunc_demo_pipeline/scripts/build_data_demo.py) feature choice. The [paper](https://doi.org/10.1038/s41467-024-54816-8) describes ESM-1b.
