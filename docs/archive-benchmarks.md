# Reproducing the ten additional methods

The experiments below distinguish three questions. Can the library recover numbers from archived outputs? Does it recover them when starting with a released model? Does fresh training recover them? A match in one experiment establishes only that result. The runs here use public inputs and report aggregate results. They add no model downloads.

| Method | Evidence | Limit |
|---|---|---|
| DeepGO | Table 3 replay matches 15/15. Fresh Table 1 training comes close. | Released models score lower. |
| Wei2GO | Nine saved-curve results match Tables 3 and 4. | No raw database rebuild. |
| NetGO | Table 1 frequency baseline matches three Fmax values. | Full ranker still open. |
| deepNF | Fresh yeast training and nested validation. | New splits, no human holdout. |
| Mashup | Yeast diffusion, SVD and classifier fit. | No iterative embedding run. |
| GeneMANIA | Yeast raw and calibrated scores. | Separate MouseFunc study still open. |
| FastSinkSource | Recovered all 355 evaluation pairs for one network. | Other network combinations still open. |
| DeepEC | Official example with three released networks. | No benchmark labels in example. |
| GOLabeler | Recipe and component tests. | Historical features missing. |
| Blast2GO | Sequence-transfer check on separate data. | Original evaluation inputs missing. |

Run the commands from the repository with [method dependencies](methods.md#install-and-test), h5py and the package installed. Use an empty workspace for each download. CPU steps can run separately from accelerator training. The historic labels BP, MF and CC denote biological process, molecular function and cellular component. Fmax is the highest harmonic mean of precision and recall over the thresholds tested.

## DeepGO on Swiss-Prot

[Table 1](https://academic.oup.com/bioinformatics/article/34/4/660/4265461) and the [CAFA3 Table 3 replay](reference-methods.md#reproduce-original-deepgo-table-3) use different proteins. The following Fmax values are for the DeepGO row of Table 1 only. The two fresh training columns use the same initialization, split and training order (seed 1).

| Branch | Paper | Fresh at 0.01 | Fresh at 0.001 |
|---|---:|---:|---:|
| BP | 0.395 | 0.205 | 0.397 |
| MF | 0.470 | 0.141 | 0.472 |
| CC | 0.633 | 0.342 | 0.637 |

The [complete results](../reports/deepgo-swiss.json) include precision, recall, area under the ROC curve, Matthews correlation, thresholds and validation losses. At 0.001, 10 of the 15 values are within 0.005, a descriptive distance chosen for this analysis. None of the 15 rounds to the exact printed value. At 0.001 a second complete run (seed 2) gave 0.401, 0.472 and 0.638. Seed 0 gave 0.465 for MF and 0.647 for CC. Seed variation matters when comparing a difference of a few thousandths.

The article specifies 0.01. The [August training code](https://github.com/bio-ontology-research-group/deepgo/blob/e1c7adf5ce8c0fb1b3b3ebd728f9bbf7bc1355f4/nn_hierarchical_network.py#L96-L107) and the optimizer metadata in all three [released models](https://bio2vec.net/data/deepgo/deepgo/models/) give RMSprop at 0.001. At 0.01, validation loss stayed constant in each of our three 20-epoch runs. The recipe now defaults to 0.001. This comparison establishes a failure in our implementation with the printed rate. It cannot tell us which run produced the published table.

The [historical code](https://github.com/bio-ontology-research-group/deepgo/blob/e1c7adf5ce8c0fb1b3b3ebd728f9bbf7bc1355f4/nn_hierarchical_network.py#L118-L127) also assigns test data to validation. We followed the paper and reserved 20% of training for checkpoint selection. The original code defaults to six epochs. The best validation epochs at 0.001 were 4, 4 and 3 for seed 1. The original training seeds are unknown.

**Checkpoint discrepancy.** The released models score 0.287, 0.326 and 0.536 on the archived test split. With interaction inputs set to zero, the respective areas under the ROC curve rise from 0.696, 0.749 and 0.862 to 0.777, 0.846 and 0.908. This points to a possible mismatch in the interaction features or converter. It does not establish which is responsible. We verified output order and used the exact saved max-merge graph. Reconstructing the labels from direct annotations and the bundled ontology disagreed with 146 of 9,096 BP rows, 39 of 6,306 MF rows and 16 of 8,887 CC rows. Scoring keeps archived labels and counts additional true terms outside the output vocabulary in the recall denominator.

### Run DeepGO

The [preparer](../benchmarks/deepgo_swiss.py) verifies all five file hashes before loading old pandas data. The training runner uses archived trigrams, interaction vectors, labels and **only the graph configuration** of the old models. It initializes fresh weights and uses the library network with a vectorized maximum over each saved merge group. This bypasses the generic FASTA preprocessing and generic hierarchy builder during scoring.

```bash
D="$PWD/inputs/swiss"
mkdir -p "$D/models"
for f in train.tar.gz go.obo models/model_{bp,mf,cc}.h5; do
  curl -fL "https://bio2vec.net/data/deepgo/deepgo/$f" -o "$D/$f"
done
python benchmarks/deepgo_swiss.py "$D" "$D/swiss" prepare
python benchmarks/deepgo_swiss.py "$D" "$D/swiss" released > "$D/dgreleased.json"
python benchmarks/deepgo_swiss.py "$D" "$D/swiss" released --zero-ppi > "$D/zero.json"
```

Run the training command on CUDA for each pair of branch and learning rate. Record every seed in a separate directory. Move scoring to a CPU allocation afterwards. For seed 2, use the 0.001 rate and change both the seed argument and output suffix. Run the same command with seed 0 to compare another initialization.

```bash
for a in bp mf cc; do
  for rate in 0.001 0.01; do
    python benchmarks/retrain_archives.py "$D/swiss" "$D/fits/$a-$rate-s1" \
      recipes/methods/deepgo.yaml --aspect "$a" --rate "$rate" --seed 1
  done
done
for d in "$D"/fits/*; do
  name=$(basename "$d")
  python benchmarks/deepgo_swiss.py "$D" "$D/swiss" score --aspect "${name%%-*}" \
    --scores "$d/scores.npy" > "$d/eval.json"
done
python benchmarks/summarize_archives.py "$D" swiss
```

## Wei2GO

[Wei2GO Tables 3 and 4](https://doi.org/10.7717/peerj.12931) report both maximum F-score and minimum semantic distance in Table 3 and CAFA3 maximum F-score in Table 4. All [nine results](../reports/wei2go-tables.json) match at the printed precision. The replay independently finds each optimum from the six released curves. It does not rerun similarity search or annotation transfer. That still requires matching GOA, Pfam and sequence database snapshots and resolving the [paper and script differences](reproductions/wei2go.md).

```bash
curl -fL https://gitlab.com/mreijnders/wei2go/-/raw/master/supplementary.tar.gz -o wei.tar.gz
python benchmarks/wei2go_tables.py wei.tar.gz
```

## NetGO and GOLabeler

Download `benchmark.zip` from the [NetGO authors' folder](https://drive.google.com/open?id=1HLH1aCDxlrVpu1zKvgfdQFEFnbT8gChm). It contains the November 2017 ontology, annotations and accession lists. The files ending in `.seq` list identifiers. The archive supplies neither amino acid sequences nor precomputed component scores.

```bash
python benchmarks/netgo_baseline.py benchmark.zip
```

For the [Naive row of NetGO Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6602452/), train the shared frequency component on the training annotations, propagate over is_a and part_of within each branch, omit its root and score the top 100 functions. The [split audit](../reports/netgo-naive.json) found no within-branch overlap between test proteins and either training or ranking proteins. On 1,758 BP, 662 MF and 1,852 CC proteins the Fmax scores on a 0.01 grid round to 0.255, 0.317 and 0.604. We checked that grid after observing a discrepancy on CC. Searching every distinct frequency gives 0.607 on CC. Neither of the two precision–recall integration conventions tested recovers all three published areas.

The full [NetGO](reproductions/netgo.md) and [GOLabeler](reproductions/golabeler.md) rankers still need time-matched sequence similarities, domains and original ProFET features. NetGO also needs the matching interaction network. The [GOLabeler study](https://pubmed.ncbi.nlm.nih.gov/29522145/) uses an earlier timeline. Reusing NetGO's split would change that experiment.

## Yeast network benchmarks

The [Mashup distribution](https://cb.csail.mit.edu/mashup/) supplies six STRING networks on 6,400 yeast proteins and three levels of MIPS functional categories. The three levels have 4,443, 4,428 and 4,061 annotated proteins with 17, 74 and 154 categories. We generated new random splits because the published trial assignments were unavailable. [Trial results](../reports/yeast-mips.json) include held-out sizes, parameters, means and population standard deviations. The [training summaries](../reports/deepnf-yeast-fits.json) include hardware, elapsed time and validation losses. The trials resample the supervised classifier data while keeping each unsupervised representation fixed.

| Mean micro area under the precision–recall curve | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|
| deepNF with Table S4 settings, 10 trials per level | 0.721 | 0.638 | 0.602 |
| Mashup SVD, 5 trials per level | 0.722 | 0.631 | 0.585 |
| GeneMANIA without calibration, 5 trials per level | 0.489 | 0.409 | 0.316 |
| GeneMANIA with calibration, 10 trials per level | 0.713 | 0.615 | 0.577 |

**deepNF.** The [paper and Figure 2](https://academic.oup.com/bioinformatics/article/34/22/3873/5026651) report 31.3% exact label-set accuracy at level 1. We obtained 30.0% and a top-one hit rate of 79.7%. Those metrics answer different questions. The [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC6223364.1/bty440_supplementary_material.pdf) specifies 10 epochs, learning rate 0.2, momentum 0.95, batch size 128, 10% validation and patience 2. The separate [yeast recipe](../recipes/benchmarks/deepnf_yeast.yaml) preserves those settings. The general recipe's 80 epochs and 0.01 rate gave the same level 1 accuracy to one decimal place. Across the three levels, changing to the supplement settings shifted mean micro area by less than 0.001 in every case. Changing these settings alone did not close the gap. On a single ORIX H100, fitting the autoencoder took 15.9 seconds at the paper settings and 72.5 seconds with the general recipe. These timings exclude network preparation and CPU classification. We retained the library's Gaussian corruption and the six 2,000-unit branches feeding a 600-unit bottleneck. The [released classifier](https://github.com/VGligorijevic/deepNF/blob/74702751238fcf2bec9b8f92e09e18ce64bc2f06/validation.py#L198-L302) uses shuffled 80/20 trials, five inner folds and median validation micro area for selection.

**Mashup.** The example uses the 500-dimensional singular value decomposition approximation. The authors recommend the iterative version for yeast. We followed the example's five repetitions and nested random holdouts with LIBSVM probabilities. Top-one accuracy was 80.9%, 77.3% and 71.0%. The [Mashup paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5225290/) plots comparisons, and the deepNF paper uses a different accuracy definition and grid. These numbers do not establish an exact match.

**GeneMANIA.** The deepNF supplement specifies sigmoid calibration of GeneMANIA scores before ranking predictions across functions. Across all five paired splits, mean micro area rose from 0.489 to 0.711, 0.409 to 0.611 and 0.316 to 0.577. We fitted a Platt sigmoid per term using predictions on five inner validation folds. The supplement does not give the exact calibration folds or the threshold for turning probabilities into label sets. We used 0.5. The full ten trials gave 26.9% level 1 exact accuracy versus 23.6% in the paper. This experiment checks the six-network comparison in deepNF. The [original MouseFunc work](https://doi.org/10.1186/gb-2008-9-s1-s4) requires different data.

### Run the yeast checks

Here `R` is the repository path. The current directory holds the data and results. Prepare on CPU with sufficient memory for dense diffusion matrices. Use CUDA for the two autoencoder fits, then CPU for classifier selection. Set `SLURM_CPUS_PER_TASK` to the allocated number of cores for parallel classifier fitting. Use one BLAS thread per worker.

```bash
R=$PWD
mkdir -p inputs/yeast
cd inputs/yeast
curl -fL https://cb.csail.mit.edu/mashup/mashup.tar.gz -o mashup.tar.gz
for m in networks mashup deepnf; do
  python "$R/benchmarks/yeast_mips.py" mashup.tar.gz "$m" "$m"
done

# Two independent GPU runs
python "$R/benchmarks/retrain_archives.py" deepnf deepnf "$R/recipes/methods/deepnf.yaml"
python "$R/benchmarks/retrain_archives.py" deepnf deepnf_s4 "$R/recipes/benchmarks/deepnf_yeast.yaml"
mv deepnf_s4/deepnf.npy deepnf_s4/deepnf_s4.npy

# CPU trials. Each method, level and trial can run independently.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for m in mashup genemania deepnf deepnf_s4 genemania_platt; do
  last=9
  if [[ "$m" == mashup || "$m" == genemania ]]; then last=4; fi
  for level in 1 2 3; do
    for trial in $(seq 0 "$last"); do
      python "$R/benchmarks/yeast_cv.py" "$m" "$level" "$trial"
    done
  done
done
python "$R/benchmarks/summarize_archives.py" . yeast
cd "$R"
```

## FastSinkSource

The [original archive](https://zenodo.org/records/4280990) provides a combined network with 4,110 distinct endpoints in the BP file. [Section 3](https://academic.oup.com/bioinformatics/article/37/6/800/5924545) describes a combined network of 96,107 nodes with weights refitted for each held-out species. Those files cannot simply replace the fold-specific graphs. We evaluated the separate sequence-only SSN-T + SSN-C condition using the raw similarity edges.

The [experiment configuration](https://github.com/Murali-group/multi-species-GOA-prediction/blob/c45c21b9c937c3372eae03248f49fb008d4cb0cf/config-files/expc/expc-loso-net-combinations-bp.yaml) calls for experimentally supported BP annotations, the [co-annotation exclusion](https://github.com/Murali-group/multi-species-GOA-prediction/blob/c45c21b9c937c3372eae03248f49fb008d4cb0cf/src/annotation_prediction/src/setup_sparse_networks.py#L742-L780), and only the most specific eligible terms within each species. It requires at least ten positives and one negative on each side of a fold. We retained mapped isolates, used 20 iterations with damping 0.99 and fixed negative labels, and set the extra sink weight to zero. The default positive-only example recipe describes another variant.

We recovered all 25 species, 242 terms and 355 species–term pairs in Figure 3a. [Median Fmax](../reports/fastsinksource-core.json) was 0.5143, including when equal scores were grouped. The paper gives a lower bound of 0.5 for this condition in prose. The figure does not supply a precise numerical target. The combined-network, additional evidence and MF experiments remain open.

```bash
curl -fL https://zenodo.org/api/records/4280990/files/2020-fastsinksource-data.zip/content \
  -o 2020-fastsinksource-data.zip
bash benchmarks/fastsinksource_prepare.sh
python benchmarks/fastsinksource_core.py core
```

## DeepEC and Blast2GO

With DIAMOND 2.1.11 and h5py installed, the [DeepEC example](../benchmarks/deepec_example.py) downloads pinned files from the [authors' repository](https://bitbucket.org/kaistsystemsbiology/deepec/src/adf79c9571d52218302c5323835f3508d88361aa/) and verifies hashes. It extracts label strings without executing the serialized encoders. We used the recipe's exact parent matching.

```bash
python benchmarks/deepec_example.py inputs/deepec
```

Of 152 example queries, 99 passed the enzyme classifier, 62 received a neural assignment and one more received a homology assignment. The [67 final enzyme code calls](../reports/deepec-example.json) include multiple codes for some queries. These are inference counts. The original training split and held-out labels are needed to measure accuracy.

For [Blast2GO](reproductions/blast2go.md), the [separate transfer check](reference-methods.md#checks-on-real-inputs-from-deepgraphgo) uses 490 proteins. We have not recovered a matched set of original queries, reference hits, dated annotation mappings and ground truth for the [2005 evaluation](https://doi.org/10.1093/bioinformatics/bti610). A change of reference database can change the transferred functions even when the scoring rule is identical.
