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
   in the protfunc featurizer set, and the paper gives no number for ESM-2 or ProtT5.
4. **The evaluation.**  CAFA3's assessment tool with 10,000 bootstrap samples and 95 % confidence
   intervals, against `protfunc.metrics.deepgo_eval` (the DeepGO scripts' conventions) and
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
`protfunc.predictors.knn.EmbeddingKNN(weighting="gopredsim")` implements exactly this and is tested
against hand-computed values in `tests/transfer/test_embedding_knn.py`; the whole path from the
featurizer through the store to the scored matrix is checked against an independent numpy
computation in `tests/embed/test_recipe_features.py`.

The result is therefore reported as a **new number next to DiamondScore** on the same dataset,
split, labels, propagation and metric — which is the comparison that the recipe is for.

## 2. Results (new, no published counterpart)

CAFA3 of DeepGOPlus, test fold, `deepgo_eval` (the DeepGO scripts' conventions), Fmax:

| predictor | MF | BP | CC |
|---|---|---|---|
| goPredSim ESM-2 650M, k=1 | 0.246 | 0.353 | 0.480 |
| goPredSim ESM-2 650M, k=10 | 0.488 | 0.463 | 0.611 |
| DiamondScore (reproduced, published 0.509 / 0.427 / 0.557) | 0.509 | 0.427 | 0.557 |

### Why k=1 is so much worse here than in the paper

Not the embeddings and not the reliability index: **coverage**.  With k=1 only the single nearest
training protein is copied, and most training proteins of CAFA3 have experimental annotations in
one or two aspects only, so the neighbour often has nothing to say about this aspect.  Counted
from the run's own predictions (`runs/embedding_knn_cafa3/predictions/*__test.npz`):

| aspect | benchmark proteins | with >=1 goPredSim score (k=1) | with >=1 DiamondScore |
|---|---|---|---|
| MF | 1,137 | 349 (31 %) | 844 (74 %) |
| BP | 2,392 | 1,309 (55 %) | 1,849 (77 %) |
| CC | 1,265 | 783 (62 %) | 1,015 (80 %) |

Recall is therefore capped at those fractions (MF recall at Fmax is 0.163) while precision stays
high (0.498).  DiamondScore does not have the problem because it sums over all DIAMOND hits, not
over one.  goPredSim's own database does not have it either: GOA2017 has 307,287 proteins with
*all* evidence codes, and a nearest neighbour there almost always carries all three aspects --
which is why the paper can write "Our method predicted for every protein".  Raising k to 10 (which
the paper says leaves its Fmax inside the k=1 confidence interval) fixes it here: coverage rises
and Fmax goes from 0.246/0.353/0.480 to 0.488/0.463/0.611, above DiamondScore for BP and CC.

So the k=1 number is not a failed reproduction: it is the same method on a transfer database that
is 4.5 times smaller and experimental-only.  Nothing was tuned; k=10 is reported next to k=1, not
instead of it.

The metrics tables, manifests (ontology release, model revisions, parameters, seeds) and
predictions are in `runs/embedding_knn_cafa3/` and `runs/embedding_mlp_cafa3/`; `reports/embed.md`
has the full tables including `cafa_eval` and the MLP.
