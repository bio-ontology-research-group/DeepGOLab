# Reproductions: protein language model embeddings and embedding-based transfer

This file belongs to the `embed` work package (branch `wp/embed`).  The CAFA3 and Swiss-Prot
baseline reproductions are in `docs/reproductions.md`; this one covers goPredSim (Littmann et al.
2021) and the two new embedding results on CAFA3.

## 1. goPredSim: which published numbers are comparable?

**None of them.**  goPredSim's CAFA3 numbers cannot be used as reproduction targets for a run on
the `cafa3_deepgoplus` dataset, and the recipe `recipes/embedding_knn_cafa3.yaml` therefore carries
no `targets:` at all.  The published table, copied from the paper text:

> Table 1: Performance for CAFA3 targets for simple GO annotation transfers.
> (`txt/littmann2021_gopredsim.txt`, line 186 ff.)
>
> | Dataset | Embeddings | BPO | MFO | CCO |
> |---|---|---|---|---|
> | GOA2017 | SeqVec | 37±2% | 50±3% | 57±2% |
> | GOA2017 | ProtBert | 36±2% | 49±3% | 59±2% |
> | GOA2017 | BLAST | 26% | 42% | 46% |
> | GOA2017X | SeqVec | 31±2% | 51±3% | 56±2% |
> | GOA2020 | SeqVec | 51±2% | 61±3% | 65±2% |
> | GOA2020 | ProtBert | 50±2% | 59±2% | 65±2% |
> | GOA2020 | BLAST | 31% | 53% | 58% |

Five differences, each of which alone moves Fmax by more than any reasonable tolerance:

1. **The transfer database.**  goPredSim transfers from GOA2017 (307,287 Swiss-Prot proteins,
   30,124 terms) or GOA2020 (295,558 proteins), with *all* evidence codes including IEA, minus the
   entries with 100 % identity to a CAFA3 target ("-100"); GOA2017X is the experimental-only
   variant (303,984 proteins).  Paper, Methods/Data set, lines 640-663.  Our dataset transfers from
   DeepGOPlus's 66,841 training proteins with experimental annotations only — about one fifth of
   the proteins.  The paper itself measures how much this matters: GOA2017 → GOA2020 moves BPO Fmax
   from 37 % to 51 % (Table 1) with the *same* method and queries.
2. **The query set and the ground truth.**  goPredSim scores all 3,328 official CAFA3 targets with
   the CAFA3 assessment tool, in NK (no-knowledge) and full evaluation mode, separately for the
   knowledge classes (Methods/Performance evaluation, lines 665-690).  Our test fold is
   DeepGOPlus's `test_data.pkl` with their propagated ground truth and their GO release
   (`go.obo` with `data-version 2016-01-16` in the tarball).
3. **The embeddings.**  SeqVec (ELMo, 1024-d, mean over residues) and ProtBert (1024-d).  We use
   ESM-2 650M (1280-d) and ProtT5-XL-U50 (1024-d).  Neither of the two published language models is
   in the deepgolab featurizer set, and the paper gives no number for ESM-2 or ProtT5.
4. **The evaluation.**  CAFA3's assessment tool with 10,000 bootstrap samples and 95 % confidence
   intervals, against `deepgolab.metrics.deepgo_eval` (the DeepGO scripts' conventions) and
   `cafa_eval` (the cafaeval conventions) here.  The paper's own discussion (lines 227-235) says
   that its difference to the official CAFA3 NK numbers "most likely" comes from how Fmax is
   computed.
5. **The ontology release and the propagation.**  goPredSim propagates GOA annotations to all
   parents in the GO release of 2017/2020; our labels are DeepGOPlus's published propagated
   annotations under their 2016 release and their relation set.

What *is* reproduced exactly is the method, not a number: the reliability index

    RI(p) = (1/k) * sum_{i=1..l} 0.5 / (0.5 + d(q, n_i))        (Eqn. 5, line 753; the symbols are explained on lines 756-757)

with `d` the Euclidean distance between mean-pooled embeddings (Eqn. 4, line 726), `k` the number
of hits (ties at the k-th distance included, lines 727-729: "When multiple pairs reached the same distance, all were considered"), `l` the number of hits annotated with
`p`, and *all* terms of *all* hits transferred ("instead of only the most frequent one", line 727).
`deepgolab.predictors.knn.EmbeddingKNN(weighting="gopredsim")` implements exactly this and is tested
against hand-computed values in `tests/transfer/test_embedding_knn.py`; the whole path from the
featurizer through the store to the scored matrix is checked against an independent numpy
computation in `tests/embed/test_recipe_features.py`.

The result is therefore reported as a **new number next to DiamondScore** on the same dataset,
split, labels, propagation and metric — which is the comparison that the recipe is for.

## 2. Results (new, no published counterpart)

CAFA3 of DeepGOPlus, test fold, `deepgo_eval` (the DeepGO scripts' conventions), Fmax:

| predictor | MF | BP | CC |
|---|---|---|---|
| goPredSim ESM-2 650M, k=1 | 0.247 | 0.353 | 0.480 |
| goPredSim ProtT5-XL-U50, k=1 | 0.256 | 0.358 | 0.490 |
| goPredSim ESM-2 650M, k=10 | 0.488 | 0.462 | 0.610 |
| goPredSim ProtT5-XL-U50, k=10 | 0.516 | 0.472 | 0.627 |
| DiamondScore (reproduced, published 0.509 / 0.427 / 0.557) | 0.509 | 0.427 | 0.557 |

ProtT5-XL-U50 is the better of the two embeddings in every aspect and at both k, which is the
direction the paper reports for its own two models (ProtBert within one standard error of SeqVec,
Table 1); with k=10 it is above DiamondScore in all three aspects.

### Why k=1 is so much worse here than in the paper

Not the embeddings and not the reliability index: **coverage**.  With k=1 only the single nearest
training protein is copied, and most training proteins of CAFA3 have experimental annotations in
one or two aspects only, so the neighbour often has nothing to say about this aspect.  Counted
from the run's own predictions (`runs/embedding_knn_cafa3/predictions/*__test.npz`):

| aspect | benchmark proteins | with >=1 goPredSim score (k=1) | with >=1 DiamondScore |
|---|---|---|---|
| MF | 1,137 | 351 (31 %) | 844 (74 %) |
| BP | 2,392 | 1,308 (55 %) | 1,849 (77 %) |
| CC | 1,265 | 783 (62 %) | 1,015 (80 %) |

Recall is therefore capped at those fractions (MF recall at Fmax is 0.164) while precision stays
high (0.498).  DiamondScore does not have the problem because it sums over all DIAMOND hits, not
over one.  goPredSim's own database does not have it either: GOA2017 has 307,287 proteins with
*all* evidence codes, and a nearest neighbour there almost always carries all three aspects --
which is why the paper can write "Our method predicted for every protein".  Raising k to 10 (which
the paper says leaves its Fmax inside the k=1 confidence interval) fixes it here: coverage rises
and Fmax goes from 0.247/0.353/0.480 to 0.488/0.462/0.610, above DiamondScore for BP and CC
(with ProtT5, 0.516/0.472/0.627, above it in all three aspects).

So the k=1 number is not a failed reproduction: it is the same method on a transfer database that
is 4.5 times smaller and experimental-only.  Nothing was tuned; k=10 is reported next to k=1, not
instead of it.

The metrics tables, manifests (ontology release, model revisions, parameters, seeds) and
predictions are in `runs/embedding_knn_cafa3/` and `runs/embedding_mlp_cafa3/`; `reports/embed.md`
has the full tables including `cafa_eval` and the MLP.


## 3. Embeddings reused from other people's runs: what was checked

Two existing collections of ESM-2 3B vectors were examined before anything was reused.  Neither was
accepted on its label: both were checked by recomputing vectors with our own featurizer on the GPU
and comparing cosine similarity per protein.

### 3.1 DeepGO-SE's shipped ESM-2 3B vectors (reused)

`deepgo_se` ships mean-pooled ESM-2 3B vectors for its 76,548 Swiss-Prot sequences.  200 of them
were picked at random (seed 0), their sequences were re-embedded on an ORIX H200 with
`PLMEmbedding("esm2_t36_3B_UR50D", layer=36, pooling="mean", max_len=1022, dtype="float32")`, and
the two vectors were compared (ORIX job 586122, `work/orix/check_3b.py`):

    n = 200   cos_min 0.99948   cos_median 1.000000   cos_mean 0.999992   below 0.999: 0

So the shipped vectors are layer 36, mean over residues, truncation at 1,022 — the same space our
featurizer produces.  They were kept unchanged as the first 76,548 rows of the store and only the
remaining 39,852 sequences of the other datasets were computed.  The worst five agreements are all
sequences of 1,040-1,308 residues, i.e. the truncated ones, which is where a different truncation
would show up first; they agree to 0.9995 and better, so the truncation matches too.

### 3.2 The IBEX `asaad/swissprot_proteomes_folds/esm2_embeddings` collection (not used)

63 GB, 568 pandas pickles (one per NCBI taxon id), columns `protein` (a UniProt FASTA header) and
`esm2` (2,560-dim float32), 6,480,900 proteins in total; no manifest, no documented layer or
pooling.  Two checks (IBEX jobs 58586391 and 58587145, `work/ibex/coverage_scan.py` and
`compare_3b.py`):

* **Coverage.**  62,853 of our 188,696 dataset protein ids (**33.3 %**) appear there by accession.
* **Same space?**  Yes.  200 proteins that are in both that collection and our verified ESM-2 3B
  store: cos_min 0.99988, cos_median 1.000000, none below 0.999.

It is nevertheless **not used**.  The rows are keyed by UniProt accession, not by sequence, and the
pickles carry no sequence, so a row could only be matched to one of our proteins by trusting that
the accession meant the same sequence on the day it was embedded -- exactly the assumption an
`EmbeddingStore` key exists to avoid.  It would also cover only a third of the proteins, and
reading it means unpickling 63 GB of another project's pickles.  Computing all 116,400 vectors
ourselves took 42 minutes on one H200, so there was nothing to gain.
