# DeepFRI benchmark: baselines, comparison with the papers, leak report

See [DeepFRI 1 and deepFRI2](../../benchmarks/DeepFRI.md) for the model checks and shared test targets. The baselines below use the older split.

Branch `wp/deepfri`. Datasets `deepfri_go` and `deepfri_ec` (`docs/datasets.md`), recipes
`recipes/deepfri/deepfri_go_identity{30,40,50,70,95}.yaml` (GO, through `deepgolab run`), the flat driver
`python -m deepgolab._recipe.flat deepfri_ec` (EC: no ontology, so no runner), leak report
`tests/integration/probe_deepfri_leak.py`, tables `tests/integration/collect_deepfri_tables.py`.
All numbers below were produced by these commands on 2026-12-26 (DIAMOND 2.1.11, MMseqs2 15-6f452); nothing was
trained and nothing was tuned.

## What can be reproduced: nothing numeric, and why

The task asked for targets from the DeepFRI paper and from GearNet's table. There are none that fit this split:

* **DeepFRI paper** (`gligorijevic2021_deepfri.txt`): the BLAST baseline appears only in Figure 2 (bar charts
  without value labels) and in one sentence (line 554): "BLAST baseline (AUPR of 0.269 +- 0.004, Fig. 2B)".
  That number belongs to a different test set: PDB **and SWISS-MODEL** chains with <= 40 % identity (Fig. 2 caption,
  lines 488-490; Methods line 1662: "no more than 40% sequence identical, cd-hit"), a different term list (545 EC /
  603 MF / 3,784 BP / 507 CC terms) and bootstrapped averages. It is not comparable to any cell below, so it is no
  target. Read off the bars of Fig. 2C (page 9; approximate, +-0.02): BLAST F-max / AUPR = EC 0.63 / 0.53,
  MF 0.30 / 0.23, BP 0.25 / 0.19, CC 0.32 / 0.24. The paper does not define the baseline beyond "CAFA-like BLAST";
  the authors' repository has no evaluation or BLAST code (`gligorijevic2021_deepfri_code.txt`).
* **GearNet** (`zhang2023_gearnet.txt`, Table 2 and Table 6 on the 30/40/50/70/95 % subsets): rows CNN, ResNet, LSTM,
  Transformer, GCN, GearNet(-Edge), DeepFRI, ESM-1b, Multiview Contrast; **no BLAST, DIAMOND or Naive row**. Fmax
  of DeepFRI there (MF at 30 / 40 / 50 / 70 / 95 %: 0.374 / 0.383 / 0.409 / 0.446 / 0.465) is a trained
  model and not reproduced here. Context only: our DiamondScore MF Fmax is 0.565 / 0.585 / 0.614 / 0.655 / 0.690
  (same subsets), i.e. above DeepFRI's published row at every cut-off, which the leak report below explains.
* No other text of the library (`grep` over `txt/` for BLAST/Naive with the DeepFRI data) reports a baseline on
  this split.

Hence the recipes carry `targets: []` ("0 of 0 targets"), and **no pass/fail is claimed**.
Not done: the one-hot CNN baseline of DeepFRI/GearNet. It was optional ("only if it trains within about 2 hours on
8 threads"), training on this workstation is forbidden for this task, and no cluster run was set up; GearNet's own
CNN rows (Table 6) are the published numbers for it.

## Baselines

Predictors (`deepgolab list predictors`), all fitted on the published train+valid chains that have a label in the
aspect, scored on the labelled chains of the test subset, **flat labels, no propagation, no ontology**:

* `Naive (N_f/N)`: `S(f) = N_f / N_train` (Eq. 1 of the DeepGOPlus paper); `Naive (N_f/max N)`: `evaluate_naive.py`'s
  normalisation. Equal for every cell except BP/EC Fmax, where the grid of 0.01 thresholds sees the scale.
* `BLAST (max identity)`: the CAFA BLAST baseline = for every term the highest local identity (pident/100) among all
  hits that carry the term, with **DIAMOND `--ultra-sensitive`, e-value <= 10, all hits** standing in for BLAST (the
  `blast_knn` predictor, no e-value filter). `BLAST (max identity, e<=1e-3)`: the same with hits of e-value <= 1e-3.
  Which of the two is "the" DeepFRI baseline cannot be decided from the paper; both are shown and differ by up to 0.1
  Fmax (a protein with a spurious remote hit is predicted every term of that hit).
* `DiamondScore`, `DiamondBLAST`: the two DeepGOPlus transfer scores (sum / max of bitscores), extra rows.
* Metrics: `flat.fmax` (protein-centric, TorchDrug `f1_max`, thresholds 0.00-1.00 step 0.01), `pair.aupr_micro`
  (micro AUPR over all chain-term pairs = GearNet's AUPR) and `term.aupr_macro` (macro AUPR over terms, as the DeepFRI
  paper averages it; in the run directories, not in the tables below).

The runner's numbers were cross-checked against the flat driver (independent code path for fitting and scoring):
all 270 values (5 subsets x 3 aspects x 6 predictors x 3 metrics) are identical (largest absolute difference 0).

## GO

| MF fmax | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.143 | 0.146 | 0.148 | 0.155 | 0.156 |
| Naive (N_f/max N) | 0.143 | 0.146 | 0.148 | 0.155 | 0.156 |
| BLAST (max identity) | 0.468 | 0.486 | 0.514 | 0.553 | 0.589 |
| BLAST (max identity, e<=1e-3) | 0.545 | 0.563 | 0.583 | 0.608 | 0.631 |
| DiamondScore | 0.565 | 0.585 | 0.614 | 0.655 | 0.690 |
| DiamondBLAST | 0.568 | 0.590 | 0.615 | 0.656 | 0.687 | 

| MF aupr_micro | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.063 | 0.065 | 0.069 | 0.074 | 0.075 |
| Naive (N_f/max N) | 0.063 | 0.065 | 0.069 | 0.074 | 0.075 |
| BLAST (max identity) | 0.096 | 0.093 | 0.103 | 0.107 | 0.115 |
| BLAST (max identity, e<=1e-3) | 0.190 | 0.187 | 0.206 | 0.224 | 0.243 |
| DiamondScore | 0.451 | 0.475 | 0.508 | 0.555 | 0.594 |
| DiamondBLAST | 0.407 | 0.430 | 0.463 | 0.510 | 0.550 | 

| BP fmax | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.246 | 0.245 | 0.243 | 0.243 | 0.247 |
| Naive (N_f/max N) | 0.250 | 0.248 | 0.246 | 0.245 | 0.248 |
| BLAST (max identity) | 0.421 | 0.426 | 0.430 | 0.448 | 0.477 |
| BLAST (max identity, e<=1e-3) | 0.456 | 0.469 | 0.479 | 0.498 | 0.517 |
| DiamondScore | 0.456 | 0.468 | 0.479 | 0.506 | 0.535 |
| DiamondBLAST | 0.458 | 0.472 | 0.486 | 0.513 | 0.541 | 

| BP aupr_micro | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.131 | 0.130 | 0.128 | 0.128 | 0.131 |
| Naive (N_f/max N) | 0.131 | 0.130 | 0.128 | 0.128 | 0.131 |
| BLAST (max identity) | 0.088 | 0.085 | 0.091 | 0.093 | 0.111 |
| BLAST (max identity, e<=1e-3) | 0.130 | 0.127 | 0.137 | 0.145 | 0.179 |
| DiamondScore | 0.212 | 0.220 | 0.234 | 0.256 | 0.302 |
| DiamondBLAST | 0.192 | 0.198 | 0.208 | 0.228 | 0.274 | 

| CC fmax | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.323 | 0.320 | 0.318 | 0.317 | 0.318 |
| Naive (N_f/max N) | 0.323 | 0.320 | 0.318 | 0.317 | 0.318 |
| BLAST (max identity) | 0.443 | 0.446 | 0.449 | 0.452 | 0.470 |
| BLAST (max identity, e<=1e-3) | 0.440 | 0.451 | 0.459 | 0.470 | 0.493 |
| DiamondScore | 0.440 | 0.451 | 0.459 | 0.472 | 0.503 |
| DiamondBLAST | 0.441 | 0.451 | 0.459 | 0.470 | 0.496 | 

| CC aupr_micro | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.162 | 0.158 | 0.155 | 0.155 | 0.157 |
| Naive (N_f/max N) | 0.162 | 0.158 | 0.155 | 0.155 | 0.157 |
| BLAST (max identity) | 0.134 | 0.129 | 0.134 | 0.136 | 0.157 |
| BLAST (max identity, e<=1e-3) | 0.186 | 0.181 | 0.189 | 0.195 | 0.228 |
| DiamondScore | 0.265 | 0.267 | 0.274 | 0.288 | 0.331 |
| DiamondBLAST | 0.233 | 0.233 | 0.240 | 0.251 | 0.292 | 

## EC

| EC fmax | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.089 | 0.082 | 0.076 | 0.076 | 0.078 |
| Naive (N_f/max N) | 0.089 | 0.084 | 0.079 | 0.081 | 0.081 |
| BLAST (max identity) | 0.648 | 0.638 | 0.678 | 0.715 | 0.748 |
| BLAST (max identity, e<=1e-3) | 0.730 | 0.729 | 0.748 | 0.776 | 0.797 |
| DiamondScore | 0.815 | 0.826 | 0.849 | 0.876 | 0.889 |
| DiamondBLAST | 0.828 | 0.842 | 0.866 | 0.891 | 0.909 | 

| EC aupr_micro | <30% | <40% | <50% | <70% | <95% |
|---|---|---|---|---|---|
| Naive (N_f/N) | 0.035 | 0.033 | 0.030 | 0.031 | 0.031 |
| Naive (N_f/max N) | 0.035 | 0.033 | 0.030 | 0.031 | 0.031 |
| BLAST (max identity) | 0.065 | 0.059 | 0.061 | 0.065 | 0.078 |
| BLAST (max identity, e<=1e-3) | 0.181 | 0.157 | 0.157 | 0.170 | 0.202 |
| DiamondScore | 0.757 | 0.782 | 0.818 | 0.861 | 0.886 |
| DiamondBLAST | 0.721 | 0.745 | 0.781 | 0.828 | 0.855 |

Reading: the alignment baselines are strong on every subset (EC Fmax 0.82-0.91 for DiamondBLAST), and they fall only a
little from <95 % to <30 % (DiamondScore GO MF 0.690 -> 0.565; DiamondBLAST EC 0.909 -> 0.828). The Naive rows barely move (they depend only on label frequencies). The ordering `BLAST (e=10)` <
`BLAST (e<=1e-3)` < DiamondScore shows how much the choice of the hit filter and of the score matters; micro AUPR of the
raw max-identity score is as low as Naive's because its scores are not comparable across proteins.

## Leak report

Question: what is the maximum identity between a published test chain and the training chains in each published
subset? Hits: DIAMOND (`--ultra-sensitive -e 10 -k0`) and MMseqs2 (`-s 7.5 -e 10`) of every test chain against the
train+valid chains (against train alone the ">= cut-off" counts are up to 3 percentage points lower; `runs/deepfri_leak_*/leak.json`).
A chain without hit counts as identity 0. Two identities, both computed from the alignments: **cd-hit style** =
identical residues / length of the shorter sequence (the paper says cd-hit made the split), and **global** = DIAMOND/MMseqs2
`pident` of alignments that cover >= 80 % of both sequences (otherwise the chain counts as having no such hit).
"cut-off" is the X of the subset `<X%`.

**Result.** The subsets do not respect their cut-offs under either measure or either tool: in the `<30%` GO subset
982 of 1,717 chains (57 %) have a training chain with cd-hit-style identity >= 30 %, 702 (41 %) >= 40 %, 348 (20 %)
>= 95 %; even with the stricter global identity 470 chains (27 %) are >= 30 % and **104 are >= 95 %** identical over >= 80 % of
both sequences to a train or valid chain. The maximum in every subset is 100 %. Example checked by hand: `3IEI-A`
(flagged `<30%`, test) aligns with train chain `3O7W-A` at 91.8 % over 316 residues (DIAMOND, e = 1e-211). The
median chain of the `<30%` subset has a 34 % cd-hit-style identity against train+valid. The two tools differ by at most 24 chains in any cell of the ">= cut-off" columns. Explanations we can test or exclude: the identity is not an artefact of the e-value (e = 10
only adds hits), nor of the tool (two tools agree), nor of train+valid vs train (small effect). What we cannot rule
out: the authors computed the flags with a different alignment/identity definition or with sequences (e.g. SEQRES vs
resolved residues) that differ from the FASTA files in the repository; the paper gives no code for the flags.
Practical consequence: Fmax of the `<30%` subset is not a measure of remote-homology generalisation; a leak-free
subset has to be built by us (`deepgolab split` is the tool for that).

GO, diamond, identity over the shorter sequence (cd-hit style), against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 1717 | 173 | 982 (57 %) | 702 | 348 | 100 |
| <40% | 1937 | 173 | 786 (41 %) | 622 | 378 | 100 |
| <50% | 2199 | 173 | 720 (33 %) | 624 | 420 | 100 |
| <70% | 2733 | 173 | 693 (25 %) | 637 | 487 | 100 |
| <95% | 3416 | 173 | 603 (18 %) | 0 | 603 | 100 |

GO, diamond, identity of alignments covering >= 80 % of both sequences, against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 1717 | 1059 | 470 (27 %) | 331 | 104 | 100 |
| <40% | 1937 | 1065 | 388 (20 %) | 278 | 111 | 100 |
| <50% | 2199 | 1067 | 344 (16 %) | 254 | 118 | 100 |
| <70% | 2733 | 1081 | 285 (10 %) | 221 | 140 | 100 |
| <95% | 3416 | 1099 | 222 (6 %) | 0 | 222 | 100 |

GO, mmseqs, identity over the shorter sequence (cd-hit style), against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 1717 | 68 | 988 (58 %) | 697 | 354 | 100 |
| <40% | 1937 | 68 | 779 (40 %) | 624 | 384 | 100 |
| <50% | 2199 | 68 | 722 (33 %) | 624 | 428 | 100 |
| <70% | 2733 | 68 | 692 (25 %) | 638 | 495 | 100 |
| <95% | 3416 | 68 | 612 (18 %) | 0 | 612 | 100 |

GO, mmseqs, identity of alignments covering >= 80 % of both sequences, against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 1717 | 1037 | 494 (29 %) | 348 | 106 | 100 |
| <40% | 1937 | 1040 | 408 (21 %) | 285 | 113 | 100 |
| <50% | 2199 | 1040 | 350 (16 %) | 259 | 120 | 100 |
| <70% | 2733 | 1051 | 285 (10 %) | 230 | 142 | 100 |
| <95% | 3416 | 1061 | 225 (7 %) | 0 | 225 | 100 |

## leak ec 

EC, diamond, identity over the shorter sequence (cd-hit style), against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 720 | 52 | 498 (69 %) | 385 | 180 | 100 |
| <40% | 902 | 52 | 462 (51 %) | 355 | 196 | 100 |
| <50% | 1117 | 52 | 428 (38 %) | 351 | 228 | 100 |
| <70% | 1476 | 52 | 401 (27 %) | 367 | 270 | 100 |
| <95% | 1919 | 52 | 348 (18 %) | 0 | 348 | 100 |

EC, diamond, identity of alignments covering >= 80 % of both sequences, against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 720 | 359 | 293 (41 %) | 206 | 72 | 100 |
| <40% | 902 | 370 | 268 (30 %) | 175 | 76 | 100 |
| <50% | 1117 | 371 | 234 (21 %) | 163 | 94 | 100 |
| <70% | 1476 | 371 | 192 (13 %) | 161 | 114 | 100 |
| <95% | 1919 | 373 | 167 (9 %) | 0 | 167 | 100 |

EC, mmseqs, identity over the shorter sequence (cd-hit style), against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 720 | 20 | 499 (69 %) | 386 | 186 | 100 |
| <40% | 902 | 20 | 465 (52 %) | 356 | 202 | 100 |
| <50% | 1117 | 20 | 427 (38 %) | 350 | 234 | 100 |
| <70% | 1476 | 20 | 401 (27 %) | 367 | 276 | 100 |
| <95% | 1919 | 20 | 360 (19 %) | 0 | 360 | 100 |

EC, mmseqs, identity of alignments covering >= 80 % of both sequences, against train+valid

| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |
|---|---|---|---|---|---|---|
| <30% | 720 | 349 | 295 (41 %) | 210 | 70 | 100 |
| <40% | 902 | 354 | 274 (30 %) | 176 | 74 | 100 |
| <50% | 1117 | 354 | 233 (21 %) | 163 | 92 | 100 |
| <70% | 1476 | 354 | 191 (13 %) | 163 | 112 | 100 |
| <95% | 1919 | 355 | 159 (8 %) | 0 | 159 | 100 |

## Not done / not checked

* No number of the papers is reproduced (no comparable published baseline, see above).
* The Zenodo (TorchDrug/GearNet) archives were not downloaded; the DeepFRI repository already contains the
  identity flags. Whether they differ from the GearNet ones is not checked.
* One-hot CNN baseline and any DeepFRI model: not trained (no training on this workstation).
* The BLAST baseline definition is ours (CAFA-style on DIAMOND), not the authors'.
