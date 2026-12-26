# Reproduction: the official CAFA3 baselines (Zhou et al. 2019)

Recipes `recipes/cafa3official_baselines_{nk,lk}.yaml`; dataset `cafa3_official` (see `docs/datasets.md`).
Targets are the values of the paper's official result sheets (supplement, figshare 10.6084/m9.figshare.8135393,
`cafa3/sheets/*_sheet.csv`): the `source` of every target in the recipes names the sheet, row and column.
The paper text prints these baselines only in figures, so the sheets are the only numeric source.
The baselines are `BN7U` (Naive) and `BB7U` (BLAST); what the `U` stands for is not documented.
`mode1` = full, `mode2` = partial (`cafa_eval_seq_curve.m`), `type1` = NK, `type2` = LK.  Fmax is column 3 (F1-max)
and Smin is column 3 (S2-min) of the sheets, over the "all species" row.  Tolerances are the recipe defaults
(0.005 for Fmax, 0.05 for Smin); none was loosened.  Result: NK 10/24 and LK 5/24 cells within tolerance.

Conventions (from the authors' MATLAB, github.com/yuxjiang/CAFA2, read in `work/`): thresholds 0:0.01:1 with
`score >= tau`; roots excluded; full mode averages recall over all benchmark proteins and precision over the
predicting ones; partial mode keeps only proteins with at least one non-root score > 0; Naive = frequency
divided by the maximum; BLAST = max over hits of identity/100 times the annotations, self hits removed; IA from
`pfp_eia` (natural log, `-ln((n_t+1)/(n_parent+1))`), implemented as weights `cafa_eia`.

## Results

#### NK

| baseline | mode | aspect | metric | published | ours | difference | within tolerance |
|---|---|---|---|---|---|---|---|
| naive | full | mf | fmax | 0.327 | 0.345 | +0.018 | **no** |
| naive | full | bp | fmax | 0.259 | 0.263 | +0.004 | yes |
| naive | full | cc | fmax | 0.542 | 0.553 | +0.011 | **no** |
| naive | full | mf | smin | 8.854 | 8.106 | -0.748 | **no** |
| naive | full | bp | smin | 16.205 | 16.283 | +0.078 | **no** |
| naive | full | cc | smin | 5.864 | 5.919 | +0.055 | **no** |
| naive | partial | mf | fmax | 0.343 | 0.345 | +0.002 | yes |
| naive | partial | bp | fmax | 0.263 | 0.263 | -0.000 | yes |
| naive | partial | cc | fmax | 0.552 | 0.553 | +0.001 | yes |
| naive | partial | mf | smin | 8.935 | 8.106 | -0.829 | **no** |
| naive | partial | bp | smin | 16.276 | 16.283 | +0.007 | yes |
| naive | partial | cc | smin | 5.863 | 5.919 | +0.056 | **no** |
| blast | full | mf | fmax | 0.416 | 0.398 | -0.018 | **no** |
| blast | full | bp | fmax | 0.263 | 0.268 | +0.005 | **no** |
| blast | full | cc | fmax | 0.458 | 0.462 | +0.004 | yes |
| blast | full | mf | smin | 8.093 | 7.802 | -0.291 | **no** |
| blast | full | bp | smin | 16.869 | 16.912 | +0.043 | yes |
| blast | full | cc | smin | 5.979 | 6.074 | +0.095 | **no** |
| blast | partial | mf | fmax | 0.432 | 0.399 | -0.033 | **no** |
| blast | partial | bp | fmax | 0.266 | 0.269 | +0.003 | yes |
| blast | partial | cc | fmax | 0.465 | 0.462 | -0.003 | yes |
| blast | partial | mf | smin | 8.063 | 7.778 | -0.285 | **no** |
| blast | partial | bp | smin | 16.933 | 16.884 | -0.049 | yes |
| blast | partial | cc | smin | 5.991 | 6.074 | +0.083 | **no** |

coverage of our predictions (full mode): naive mf 1.000, blast mf 0.594, naive bp 1.000, blast bp 0.654, naive cc 1.000, blast cc 0.779

#### LK

| baseline | mode | aspect | metric | published | ours | difference | within tolerance |
|---|---|---|---|---|---|---|---|
| naive | full | mf | fmax | 0.246 | 0.255 | +0.009 | **no** |
| naive | full | bp | fmax | 0.364 | 0.366 | +0.002 | yes |
| naive | full | cc | fmax | 0.504 | 0.521 | +0.017 | **no** |
| naive | full | mf | smin | 7.692 | 7.305 | -0.387 | **no** |
| naive | full | bp | smin | 11.563 | 11.647 | +0.084 | **no** |
| naive | full | cc | smin | 5.792 | 5.881 | +0.089 | **no** |
| naive | partial | mf | fmax | 0.250 | 0.255 | +0.005 | **no** |
| naive | partial | bp | fmax | 0.366 | 0.366 | -0.000 | yes |
| naive | partial | cc | fmax | 0.525 | 0.521 | -0.004 | yes |
| naive | partial | mf | smin | 7.644 | 7.305 | -0.339 | **no** |
| naive | partial | bp | smin | 11.548 | 11.647 | +0.099 | **no** |
| naive | partial | cc | smin | 5.887 | 5.881 | -0.006 | yes |
| blast | full | mf | fmax | 0.398 | 0.373 | -0.025 | **no** |
| blast | full | bp | fmax | 0.247 | 0.254 | +0.007 | **no** |
| blast | full | cc | fmax | 0.431 | 0.440 | +0.009 | **no** |
| blast | full | mf | smin | 7.579 | 7.247 | -0.332 | **no** |
| blast | full | bp | smin | 12.957 | 13.048 | +0.091 | **no** |
| blast | full | cc | smin | 6.257 | 6.349 | +0.092 | **no** |
| blast | partial | mf | fmax | 0.402 | 0.373 | -0.029 | **no** |
| blast | partial | bp | fmax | 0.248 | 0.254 | +0.006 | **no** |
| blast | partial | cc | fmax | 0.446 | 0.440 | -0.006 | **no** |
| blast | partial | mf | smin | 7.546 | 7.239 | -0.307 | **no** |
| blast | partial | bp | smin | 12.958 | 13.049 | +0.091 | **no** |
| blast | partial | cc | smin | 6.376 | 6.349 | -0.027 | yes |

coverage of our predictions (full mode): naive mf 1.000, blast mf 0.615, naive bp 1.000, blast bp 0.631, naive cc 1.000, blast cc 0.717


## Misses and what is known about them

1. **Naive, full mode, Fmax (MF +0.018, CC +0.011 NK).**  Cause found: the official Naive covers only 93/97/97 %
   (MF/BP/CC, NK) of the benchmark in the all-species cells, ours 100 %.  Partial mode, which ignores uncovered
   proteins, matches within 0.005 in five of six NK/LK cells (LK MF is +0.005, at the edge, and counted as a miss).  Experiment
   (`work/exp_cov.py`, 40 draws leaving out a random subset at the official coverage): MF 0.329 ± 0.003 (published
   0.327), BP 0.259 (0.259), CC 0.545 ± 0.002 (0.542).  Which proteins the authors left uncovered is unknown (not a
   taxon subset: exhaustive search over 20 taxa; not the species mapping files or the `too_few` lists), so we do not
   emulate it.
2. **Smin of MF (ours 0.3-0.8 too low, Naive and BLAST).**  BP/CC IA reproduces (Naive partial NK BP 16.283 vs
   16.276).  For MF our information accretion is smaller.  Tried and rejected: log2 scaled (8.30), IA from
   training + benchmark (8.13), dropping protein-binding-only proteins (none exist in the training set).  The
   CAFA2 paper (lines 1334-1335 of the text) says the probabilities come from the union of Swiss-Prot,
   UniProt-GOA and GO Consortium annotations, i.e. a much larger annotation set than the published Swiss-Prot
   file; we think this is the cause but could not verify it (GOA 2017 is about 8 GB).
3. **Smin of BP/CC (+0.05 to +0.1).**  Small, same sign, same likely cause (IA data); BP/CC Fmax of BLAST is in
   tolerance only in some cells.
4. **BLAST MF Fmax (-0.02 to -0.03 NK and LK).**  Cause not found.  The large BLAST miss in LK BP (0.352 vs
   0.248 published) was ours and is fixed: the authors' import drops self hits and 572/647 LK MF, 1127/1296 LK BP
   benchmark proteins have an exact-sequence copy in the training set under another id (`blast_self_hits`).
   After that fix BP/CC are within 0.01 of the sheets and MF is 0.03 low.  Tried for MF and rejected as no single
   rule reproduces all three aspects: e-value cut-offs 1e-10...10, top-k hits, identity x coverage, nident/qlen,
   a learning curve over 50-100 % of the training set (a 5-10 % larger training set moves Fmax at most 0.005, so the
   Sept 2016 vs Feb 2017 training date is unlikely to be the cause).  Remaining candidate: the baseline's training
   annotations (the same UniProt-wide set as in 2).
5. **LK Fmax of BLAST BP/CC (+0.006..+0.009)** just outside tolerance; BP is 0.254 vs 0.247.
6. Training data are the Sept 2016 Swiss-Prot set, the paper used Feb 2017 (the later set was not published).

## Protocol comparison (task 3)

Naive and DiamondScore of `recipes/deepgoplus_cafa3_baselines.yaml` against the official truth, with the
official conventions (`recipes/comparisons/cafa3official_deepgoplus_baselines_*.yaml`; same predictors, trained on the
official training set, DiamondScore hits from DeepGOPlus's `test_diamond.res`).  "DeepGOPlus protocol" is
`deepgo_eval` (`deepgo_ic`, all proteins, no root exclusion differences; coverage not penalised beyond recall).
Fmax/Smin; Smin values from `deepgo_eval` use the DeepGOPlus IC, the others the CAFA `cafa_eia`, so Smin columns
of the two families are not comparable with each other.

| predictor | aspect | metric | DeepGOPlus protocol, own truth | cafa_eval, own truth | DeepGOPlus protocol, official truth (NK+LK) | official full NK+LK | official partial NK+LK | official full NK | official partial NK | official full LK | official partial LK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | mf | fmax | 0.290 | 0.290 | 0.293 | 0.293 | 0.293 | 0.345 | 0.345 | 0.255 | 0.255 |
| naive | mf | smin | 10.733 | 11.294 | 11.535 | 7.644 | 7.644 | 8.076 | 8.076 | 7.305 | 7.305 |
| naive | bp | fmax | 0.357 | 0.357 | 0.318 | 0.318 | 0.318 | 0.263 | 0.263 | 0.366 | 0.366 |
| naive | bp | smin | 25.028 | 19.116 | 24.124 | 13.501 | 13.501 | 16.283 | 16.283 | 11.647 | 11.647 |
| naive | cc | fmax | 0.562 | 0.562 | 0.538 | 0.538 | 0.538 | 0.553 | 0.553 | 0.521 | 0.521 |
| naive | cc | smin | 8.465 | 7.486 | 9.775 | 5.902 | 5.902 | 5.919 | 5.919 | 5.881 | 5.881 |
| diamond_score | mf | fmax | 0.509 | 0.509 | 0.512 | 0.512 | 0.595 | 0.503 | 0.603 | 0.525 | 0.598 |
| diamond_score | mf | smin | 9.031 | 9.309 | 9.350 | 6.144 | 5.936 | 6.502 | 6.017 | 5.674 | 5.484 |
| diamond_score | bp | fmax | 0.427 | 0.427 | 0.380 | 0.380 | 0.455 | 0.366 | 0.428 | 0.397 | 0.480 |
| diamond_score | bp | smin | 22.860 | 17.565 | 22.544 | 12.717 | 12.783 | 15.222 | 14.785 | 10.908 | 10.964 |
| diamond_score | cc | fmax | 0.557 | 0.557 | 0.537 | 0.537 | 0.615 | 0.538 | 0.622 | 0.535 | 0.608 |
| diamond_score | cc | smin | 8.198 | 7.236 | 9.046 | 5.442 | 5.280 | 5.437 | 5.252 | 5.307 | 5.123 |


Reading: (a) Naive Fmax is the same under both protocols (it predicts everything); (b) on the official
truth, "partial" mode raises DiamondScore Fmax by 0.06-0.09 because only 70-91 % of proteins have a hit,
which `full` counts as zero recall; (c) the Smin differences between `deepgo_eval` and `cafa_*` come from
the IA weights (DeepGOPlus IC counts from all proteins' propagated labels, CAFA from the training annotations).
The NK/LK split matters as much as the protocol: Naive MF Fmax is 0.345 NK vs 0.255 LK.
The `deepgo_eval` run on the official truth uses scope `dataset`, i.e. the test counts of the DeepGOPlus IC come
from the per-aspect lists.  The DeepGOPlus test set (MF 1,137 proteins) is larger than the official ground truth
(MF 1,101); we did not find out why (a guess, cross-aspect propagation, is not verified).

## Not done
* The cells above that fail: no way found to move them without tuning; see the misses.
* Official coverage subsets of Naive, the 2017 training set and the 2017 annotation set for IA are not available.
* Species-specific, eukarya/prokarya rows of the sheets are not targets (only "all").
