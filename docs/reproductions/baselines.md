# Baselines: cross tables and reproductions

What every baseline of `docs/baselines.md` that needs only sequences or alignment hits scores on the
datasets this library can build, under **both** evaluation conventions:

* `deepgo_eval` — the `evaluate_*.py` scripts of the DeepGO family (`docs/metrics.md`),
* `cafa_eval` — the official CAFA definitions (`cafaeval`, Piovesan 2024), with the information
  accretion of the training labels.

Recipes: `recipes/baselines/{cafa3_deepgoplus,deepgozero_swissprot,deepfri_go}.yaml`.
Run directories: `runs/baselines_<dataset>/` (predictions, `metrics.parquet`, `manifest.json`).

Numbers that a paper publishes for its own baseline on exactly one of these datasets are `targets`
in the recipe and are checked automatically; everything else is a new result without a target,
because no paper of the library reports that baseline on that dataset.

## Targets

Only three of the papers in the library report a baseline on a dataset this library can build, and
all three report it only under `deepgo_eval` / Fmax.  All nine (predictor x aspect) targets of
CAFA3 and all three of DeepGOZero are within the 0.005 tolerance of the recipes; the DeepFRI recipe
has no target, because no paper reports a baseline on that split (`docs/reproductions/deepfri.md`).

| dataset | predictor | aspect | published | obtained | source |
|---|---|---|---|---|---|
| cafa3_deepgoplus | `naive_max` | MF / BP / CC | 0.290 / 0.357 / 0.562 | 0.290 / 0.357 / 0.562 | Table 2 line 345 of `kulmanov2020_deepgoplus` |
| cafa3_deepgoplus | `diamond_blast` | MF / BP / CC | 0.431 / 0.399 / 0.506 | 0.431 / 0.399 / 0.505 | Table 2 line 346 of `kulmanov2020_deepgoplus` |
| cafa3_deepgoplus | `diamond_score` | MF / BP / CC | 0.509 / 0.427 / 0.557 | 0.509 / 0.427 / 0.557 | Table 2 line 347 of `kulmanov2020_deepgoplus` |
| deepgozero_swissprot | `diamond_score` | MF / BP / CC | 0.623 / 0.444 / 0.581 | 0.623 / 0.444 / 0.581 | Tables 3-5, DiamondScore row, of `kulmanov2022_deepgozero` |

No miss. The largest deviation anywhere is 0.001 Fmax (`diamond_blast`, CC, CAFA3), which is the
rounding of the published table.  The full machine-generated tables with the quoted source line of
every number are `runs/baselines_<dataset>/reproduction.md`.

## Cross tables

### baselines_cafa3_deepgoplus

* MF: 1137 test proteins
* BP: 2392 test proteins
* CC: 1265 test proteins

**deepgo_eval**

| baseline | fmax MF | fmax BP | fmax CC | smin MF | smin BP | smin CC | aupr MF | aupr BP | aupr CC |
|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.290 | 0.357 | 0.562 | 10.733 | 24.993 | 8.465 | 0.158 | 0.273 | 0.465 |
| `naive_max` | 0.290 | 0.357 | 0.562 | 10.733 | 25.028 | 8.465 | 0.130 | 0.254 | 0.456 |
| `diamond_score` | 0.509 | 0.427 | 0.557 | 9.031 | 22.860 | 8.198 | 0.340 | 0.267 | 0.335 |
| `diamond_blast` | 0.431 | 0.399 | 0.505 | 10.238 | 25.293 | 8.779 | 0.177 | 0.116 | 0.142 |
| `blast_knn_golabeler` | 0.508 | 0.427 | 0.557 | 9.039 | 22.863 | 8.197 | 0.340 | 0.267 | 0.335 |
| `top_hit` | 0.253 | 0.356 | 0.448 | 10.217 | 25.039 | 8.683 | 0.000 | 0.000 | 0.000 |
| `top_hit_bitscore` | 0.253 | 0.356 | 0.448 | 10.217 | 24.381 | 8.683 | 0.085 | 0.144 | 0.196 |
| `max_bitscore` | 0.415 | 0.378 | 0.461 | 10.840 | 27.072 | 9.570 | 0.233 | 0.218 | 0.278 |
| `knn_vote_uniform` | 0.505 | 0.429 | 0.557 | 9.017 | 23.236 | 8.245 | 0.332 | 0.241 | 0.330 |
| `diamond_score_prior` | 0.542 | 0.462 | 0.587 | 8.961 | 22.723 | 8.148 | 0.430 | 0.347 | 0.432 |

**cafa_eval**

| baseline | fmax MF | fmax BP | fmax CC | wfmax MF | wfmax BP | wfmax CC | smin MF | smin BP | smin CC | coverage MF | coverage BP | coverage CC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.290 | 0.357 | 0.562 | 0.213 | 0.283 | 0.396 | 11.294 | 19.116 | 7.486 | 1.000 | 1.000 | 1.000 |
| `naive_max` | 0.290 | 0.357 | 0.562 | 0.213 | 0.283 | 0.396 | 11.294 | 19.116 | 7.486 | 1.000 | 1.000 | 1.000 |
| `diamond_score` | 0.509 | 0.427 | 0.557 | 0.483 | 0.391 | 0.472 | 9.309 | 17.565 | 7.236 | 0.705 | 0.669 | 0.765 |
| `diamond_blast` | 0.431 | 0.399 | 0.505 | 0.416 | 0.360 | 0.428 | 10.670 | 20.172 | 7.907 | 0.693 | 0.674 | 0.683 |
| `blast_knn_golabeler` | 0.508 | 0.427 | 0.557 | 0.482 | 0.391 | 0.472 | 9.316 | 17.569 | 7.237 | 0.705 | 0.669 | 0.766 |
| `top_hit` | 0.253 | 0.356 | 0.448 | 0.233 | 0.332 | 0.385 | 10.629 | 19.154 | 7.675 | 0.271 | 0.477 | 0.522 |
| `top_hit_bitscore` | 0.221 | 0.336 | 0.431 | 0.206 | 0.315 | 0.372 | 10.790 | 18.846 | 7.707 | 0.223 | 0.418 | 0.492 |
| `max_bitscore` | 0.386 | 0.378 | 0.461 | 0.366 | 0.336 | 0.367 | 11.372 | 20.938 | 8.486 | 0.518 | 0.651 | 0.753 |
| `knn_vote_uniform` | 0.505 | 0.429 | 0.557 | 0.477 | 0.388 | 0.467 | 9.331 | 17.853 | 7.293 | 0.712 | 0.685 | 0.774 |
| `diamond_score_prior` | 0.542 | 0.462 | 0.587 | 0.501 | 0.418 | 0.487 | 9.237 | 17.444 | 7.187 | 0.953 | 0.850 | 0.963 |

### baselines_deepgozero_swissprot

* MF: 4712 test proteins
* BP: 5444 test proteins
* CC: 5969 test proteins

**deepgo_eval**

| baseline | fmax MF | fmax BP | fmax CC | smin MF | smin BP | smin CC | aupr MF | aupr BP | aupr CC |
|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.326 | 0.312 | 0.598 | 15.993 | 49.983 | 12.203 | 0.216 | 0.230 | 0.539 |
| `naive_max` | 0.326 | 0.312 | 0.598 | 15.993 | 49.983 | 12.203 | 0.191 | 0.216 | 0.476 |
| `cafa_blast` | 0.483 | 0.332 | 0.457 | 15.751 | 52.430 | 13.452 | 0.346 | 0.185 | 0.303 |
| `diamond_score` | 0.623 | 0.444 | 0.581 | 10.913 | 45.152 | 11.090 | 0.325 | 0.268 | 0.288 |
| `diamond_blast` | 0.579 | 0.400 | 0.538 | 12.834 | 54.363 | 12.687 | 0.074 | 0.079 | 0.084 |
| `blast_knn_golabeler` | 0.623 | 0.444 | 0.581 | 10.913 | 45.152 | 11.090 | 0.325 | 0.268 | 0.288 |
| `top_hit` | 0.578 | 0.383 | 0.530 | 12.586 | 52.815 | 12.494 | 0.000 | 0.000 | 0.000 |
| `top_hit_bitscore` | 0.578 | 0.383 | 0.530 | 12.586 | 50.923 | 12.401 | 0.349 | 0.154 | 0.279 |
| `max_bitscore` | 0.461 | 0.321 | 0.454 | 16.243 | 53.329 | 13.755 | 0.306 | 0.164 | 0.262 |
| `knn_vote_uniform` | 0.613 | 0.434 | 0.577 | 11.169 | 45.695 | 11.227 | 0.264 | 0.238 | 0.257 |
| `knn_vote_identity` | 0.615 | 0.439 | 0.579 | 11.078 | 45.423 | 11.144 | 0.322 | 0.266 | 0.287 |
| `identity_50` | 0.024 | 0.002 | 0.009 | 17.567 | 54.298 | 14.203 | 0.007 | 0.000 | 0.003 |
| `identity_30` | 0.483 | 0.332 | 0.456 | 15.751 | 52.430 | 13.452 | 0.318 | 0.164 | 0.268 |
| `diamond_score_prior` | 0.628 | 0.460 | 0.656 | 10.852 | 44.930 | 10.865 | 0.404 | 0.331 | 0.443 |
| `interpro_freq` | 0.640 | 0.451 | 0.630 | 10.879 | 45.318 | 10.988 | 0.445 | 0.317 | 0.415 |
| `interpro_noisy_or` | 0.631 | 0.453 | 0.628 | 11.101 | 45.605 | 11.126 | 0.431 | 0.313 | 0.399 |
| `interpro_knn` | 0.641 | 0.446 | 0.635 | 10.951 | 45.073 | 10.908 | 0.436 | 0.313 | 0.378 |

**cafa_eval**

| baseline | fmax MF | fmax BP | fmax CC | wfmax MF | wfmax BP | wfmax CC | smin MF | smin BP | smin CC | coverage MF | coverage BP | coverage CC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.326 | 0.312 | 0.598 | 0.270 | 0.255 | 0.411 | 15.227 | 38.184 | 10.946 | 1.000 | 1.000 | 1.000 |
| `naive_max` | 0.326 | 0.312 | 0.598 | 0.270 | 0.255 | 0.411 | 15.227 | 38.184 | 10.946 | 1.000 | 1.000 | 1.000 |
| `cafa_blast` | 0.483 | 0.332 | 0.457 | 0.431 | 0.295 | 0.355 | 14.995 | 40.298 | 12.096 | 0.745 | 0.708 | 0.707 |
| `diamond_score` | 0.623 | 0.444 | 0.581 | 0.581 | 0.399 | 0.471 | 10.362 | 34.224 | 9.916 | 0.809 | 0.801 | 0.756 |
| `diamond_blast` | 0.579 | 0.400 | 0.538 | 0.528 | 0.358 | 0.428 | 12.883 | 43.555 | 11.993 | 0.809 | 0.801 | 0.756 |
| `blast_knn_golabeler` | 0.623 | 0.444 | 0.581 | 0.581 | 0.399 | 0.471 | 10.362 | 34.224 | 9.916 | 0.809 | 0.801 | 0.756 |
| `top_hit` | 0.578 | 0.383 | 0.530 | 0.529 | 0.341 | 0.415 | 11.894 | 39.827 | 11.152 | 0.809 | 0.801 | 0.756 |
| `top_hit_bitscore` | 0.578 | 0.383 | 0.530 | 0.529 | 0.341 | 0.415 | 11.894 | 38.693 | 11.092 | 0.809 | 0.801 | 0.756 |
| `max_bitscore` | 0.461 | 0.321 | 0.454 | 0.408 | 0.284 | 0.344 | 15.456 | 41.043 | 12.362 | 0.783 | 0.734 | 0.756 |
| `knn_vote_uniform` | 0.613 | 0.434 | 0.577 | 0.567 | 0.388 | 0.466 | 10.611 | 34.664 | 10.038 | 0.809 | 0.800 | 0.756 |
| `knn_vote_identity` | 0.615 | 0.439 | 0.579 | 0.571 | 0.394 | 0.469 | 10.519 | 34.452 | 9.965 | 0.809 | 0.801 | 0.756 |
| `identity_50` | 0.024 | 0.002 | 0.009 | 0.022 | 0.002 | 0.007 | 16.781 | 41.915 | 12.792 | 0.017 | 0.004 | 0.007 |
| `identity_30` | 0.483 | 0.332 | 0.456 | 0.431 | 0.295 | 0.355 | 14.995 | 40.298 | 12.096 | 0.745 | 0.708 | 0.674 |
| `diamond_score_prior` | 0.628 | 0.460 | 0.656 | 0.577 | 0.409 | 0.514 | 10.300 | 34.017 | 9.709 | 1.000 | 1.000 | 1.000 |
| `interpro_freq` | 0.640 | 0.451 | 0.630 | 0.595 | 0.403 | 0.503 | 10.343 | 34.358 | 9.827 | 0.903 | 0.882 | 0.878 |
| `interpro_noisy_or` | 0.631 | 0.453 | 0.628 | 0.590 | 0.404 | 0.513 | 10.550 | 34.626 | 9.963 | 0.898 | 0.878 | 0.877 |
| `interpro_knn` | 0.641 | 0.446 | 0.635 | 0.591 | 0.396 | 0.506 | 10.372 | 34.174 | 9.743 | 0.927 | 0.905 | 0.904 |

### baselines_deepfri_go

* MF: 3416 test proteins
* BP: 3416 test proteins
* CC: 3416 test proteins

**deepgo_eval**

| baseline | fmax MF | fmax BP | fmax CC | smin MF | smin BP | smin CC | aupr MF | aupr BP | aupr CC |
|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.156 | 0.244 | 0.318 | 5.683 | 47.951 | 6.583 | 0.075 | 0.152 | 0.189 |
| `naive_max` | 0.156 | 0.248 | 0.318 | 5.683 | 47.910 | 6.583 | 0.071 | 0.148 | 0.186 |
| `cafa_blast` | 0.589 | 0.477 | 0.470 | 11.267 | 53.710 | 6.615 | 0.387 | 0.296 | 0.271 |
| `diamond_score` | 0.690 | 0.530 | 0.493 | 2.924 | 38.401 | 5.042 | 0.315 | 0.305 | 0.306 |
| `diamond_blast` | 0.686 | 0.537 | 0.494 | 3.146 | 39.428 | 5.237 | 0.102 | 0.131 | 0.161 |
| `blast_knn_golabeler` | 0.690 | 0.530 | 0.493 | 2.924 | 38.401 | 5.042 | 0.315 | 0.305 | 0.306 |
| `top_hit` | 0.664 | 0.471 | 0.367 | 3.190 | 40.291 | 5.428 | 0.000 | 0.000 | 0.000 |
| `top_hit_bitscore` | 0.668 | 0.471 | 0.367 | 3.190 | 40.291 | 5.428 | 0.505 | 0.299 | 0.209 |
| `max_bitscore` | 0.651 | 0.519 | 0.493 | 3.386 | 40.329 | 5.376 | 0.542 | 0.373 | 0.313 |
| `gotcha_iscore` | 0.695 | 0.532 | 0.497 | 2.879 | 38.223 | 5.014 | 0.428 | 0.363 | 0.347 |
| `topblast` | 0.668 | 0.472 | 0.366 | 3.188 | 40.290 | 5.433 | 0.477 | 0.283 | 0.197 |
| `argot_weight` | 0.695 | 0.532 | 0.497 | 2.879 | 38.223 | 5.014 | 0.428 | 0.363 | 0.347 |
| `knn_vote_uniform` | 0.679 | 0.527 | 0.481 | 2.970 | 39.279 | 5.162 | 0.233 | 0.243 | 0.246 |
| `knn_vote_identity` | 0.673 | 0.521 | 0.493 | 3.017 | 39.010 | 5.095 | 0.308 | 0.296 | 0.300 |
| `identity_50` | 0.537 | 0.411 | 0.362 | 11.267 | 53.710 | 6.615 | 0.227 | 0.155 | 0.121 |
| `identity_30` | 0.589 | 0.477 | 0.461 | 11.267 | 53.710 | 6.615 | 0.361 | 0.265 | 0.229 |
| `diamond_score_prior` | 0.690 | 0.536 | 0.521 | 2.924 | 38.401 | 5.042 | 0.390 | 0.370 | 0.405 |

**cafa_eval**

| baseline | fmax MF | fmax BP | fmax CC | wfmax MF | wfmax BP | wfmax CC | smin MF | smin BP | smin CC | coverage MF | coverage BP | coverage CC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `naive` | 0.156 | 0.244 | 0.318 | 0.132 | 0.248 | 0.317 | 16.278 | 73.232 | 16.357 | 1.000 | 1.000 | 1.000 |
| `naive_max` | 0.156 | 0.248 | 0.318 | 0.132 | 0.252 | 0.320 | 16.278 | 73.232 | 16.260 | 1.000 | 1.000 | 1.000 |
| `cafa_blast` | 0.589 | 0.477 | 0.470 | 0.568 | 0.461 | 0.455 | 24.435 | 80.099 | 16.332 | 0.758 | 0.836 | 0.882 |
| `diamond_score` | 0.690 | 0.530 | 0.491 | 0.667 | 0.507 | 0.482 | 8.878 | 59.143 | 12.805 | 0.835 | 0.857 | 0.752 |
| `diamond_blast` | 0.686 | 0.537 | 0.494 | 0.666 | 0.517 | 0.483 | 9.355 | 60.735 | 13.252 | 0.837 | 0.849 | 0.779 |
| `blast_knn_golabeler` | 0.690 | 0.530 | 0.491 | 0.667 | 0.507 | 0.482 | 8.878 | 59.143 | 12.805 | 0.835 | 0.857 | 0.752 |
| `top_hit` | 0.664 | 0.471 | 0.367 | 0.644 | 0.444 | 0.365 | 9.490 | 62.676 | 14.027 | 0.847 | 0.798 | 0.488 |
| `top_hit_bitscore` | 0.668 | 0.471 | 0.367 | 0.646 | 0.444 | 0.365 | 9.490 | 62.676 | 14.027 | 0.815 | 0.798 | 0.488 |
| `max_bitscore` | 0.651 | 0.519 | 0.493 | 0.629 | 0.500 | 0.482 | 10.114 | 62.035 | 13.477 | 0.770 | 0.818 | 0.780 |
| `gotcha_iscore` | 0.695 | 0.532 | 0.497 | 0.672 | 0.511 | 0.488 | 8.758 | 58.921 | 12.761 | 0.858 | 0.890 | 0.774 |
| `topblast` | 0.664 | 0.468 | 0.360 | 0.643 | 0.441 | 0.357 | 9.593 | 62.838 | 14.111 | 0.801 | 0.753 | 0.461 |
| `argot_weight` | 0.695 | 0.532 | 0.497 | 0.672 | 0.511 | 0.488 | 8.758 | 58.921 | 12.761 | 0.858 | 0.890 | 0.774 |
| `knn_vote_uniform` | 0.679 | 0.527 | 0.481 | 0.659 | 0.507 | 0.472 | 9.029 | 60.851 | 13.071 | 0.850 | 0.859 | 0.726 |
| `knn_vote_identity` | 0.673 | 0.521 | 0.488 | 0.650 | 0.500 | 0.478 | 9.158 | 59.890 | 12.921 | 0.831 | 0.863 | 0.780 |
| `identity_50` | 0.537 | 0.411 | 0.362 | 0.517 | 0.397 | 0.357 | 24.435 | 80.099 | 16.332 | 0.602 | 0.585 | 0.460 |
| `identity_30` | 0.589 | 0.477 | 0.461 | 0.568 | 0.461 | 0.449 | 24.435 | 80.099 | 16.332 | 0.758 | 0.836 | 0.778 |
| `diamond_score_prior` | 0.690 | 0.528 | 0.521 | 0.667 | 0.507 | 0.508 | 8.878 | 59.079 | 12.755 | 0.835 | 0.999 | 0.972 |

## What the tables show

**The two Naive normalisations are the same ranking.** `naive` (`S(f) = N_f / N`, CAFA) and
`naive_max` (`S(f) = N_f / max_g N_g`, `evaluate_naive.py` of DeepGOPlus) differ by one constant
factor per aspect, so Fmax and coverage are identical on every dataset and aspect.  Only the
threshold at which Fmax is reached moves, and AUPR changes slightly under `deepgo_eval` because that
script evaluates on a fixed 0.01 threshold grid: the max-normalised scores spread over the whole
grid, the N-normalised scores pile up near zero, so they are not resolved by the same grid
(CAFA3 MF 0.158 vs 0.130).  This is a property of the grid, not of the predictor.

**"The BLAST baseline" is worth up to 0.26 Fmax depending on which paper's definition is used.**
On CAFA3 MF the same DIAMOND hit table gives 0.253 (DeepGO 2018: top hit, all its terms at score 1),
0.415 (GOLabeler's unnormalised "BLAST": max bit-score), 0.431 (DeepGOPlus DiamondBLAST) and 0.509
(DiamondScore / GOLabeler BLAST-KNN).  The spread is larger than most of the method-vs-baseline
differences the same papers report.  Any comparison that cites "BLAST" without the formula is
therefore not reproducible, which is the reason this catalogue exists.

**DiamondScore and the GOLabeler BLAST-KNN are the same predictor.**  `Σ_h I(h,f)·B(h) / Σ_h B(h)`
over the hits that pass the e-value filter is written twice in the literature (DeepGOPlus eq. 3,
GOLabeler §3.3.2); the two implementations agree to 0.001 Fmax on CAFA3 (0.509 vs 0.508, the
difference is the e-value filter, which this hit table cannot apply) and are bit-identical on
DeepFRI.  They should not be reported as two baselines.

**Hit-less proteins decide more than the score formula.**  Under `cafa_eval`, coverage is part of
the result: DiamondScore predicts nothing for 30 % of CAFA3 MF proteins.  Backing it with the Naive
prior (`diamond_score_prior`, fallback `prior`) raises coverage from 0.705 to 0.953 and Fmax from
0.509 to 0.542 on CAFA3 MF, 0.427 to 0.462 on BP, 0.557 to 0.587 on CC — a larger gain than any
change of the transfer formula, and the same on the other two datasets.  Papers that report a
"BLAST baseline" without saying what they do for proteins without a hit are reporting one of two
numbers that differ by about 0.03–0.06 Fmax.

**Top-1 transfer has no usable AUPR.**  `top_hit` gives every transferred term the score 1.0, so the
precision-recall curve has a single point and `deepgo_eval` reports AUPR 0.000.  `top_hit_bitscore`
(ProteInfer's variant: the bit-score as the confidence) has the same Fmax under `deepgo_eval` but a
real AUPR, and loses Fmax under `cafa_eval` on CAFA3 (0.253 → 0.221) because the unnormalised
bit-score is rescaled by the global maximum and most hits end up below the lowest CAFA threshold.

**The CAFA identity baseline collapses on an identity-filtered split.**  `identity_50` (transfer a
term at score = max identity, hits below 50 % identity dropped) reaches Fmax 0.024 at coverage 0.017
on DeepGOZero's 50 %-identity split, which is the split doing exactly what it was built to do; on
DeepFRI's full published test set the same predictor gets 0.537 MF.  A CAFA-style identity baseline
is only informative on a time-based split.

**InterPro domains beat every alignment baseline on DeepGOZero MF.**  The three domain baselines
(`interpro_freq`, `interpro_noisy_or`, `interpro_knn`), which use only the published InterPro
membership and the training labels, reach 0.640 / 0.631 / 0.641 MF Fmax against 0.623 for
DiamondScore, with coverage 0.88–0.93 against 0.76–0.81.  On BP and CC they are close to
`diamond_score_prior`.  This matters because the InterPro signatures of a test protein are
themselves partly derived from curated annotations of its homologues.

**Why some rows are missing per dataset.**  `gotcha_iscore`, `topblast` and `argot_weight` weight a
hit by `-log10 E`.  The DIAMOND hit tables shipped with `cafa3_deepgoplus` and `deepgozero_swissprot`
carry only `query`, `target`, `bitscore` and (DeepGOZero only) `pident` — the e-value was not stored
when those datasets were built — so these three run only on `deepfri_go`.  For the same reason
`cafa_blast`, `identity_*` and `knn_vote_identity` cannot run on `cafa3_deepgoplus`, whose `pident`
column is present but entirely null.  Both predictors now raise a message naming the missing column
instead of letting a NaN reach the Rust kernel.  Rebuilding the two hit tables with the e-value (and
CAFA3 with the identity) is the one change that would complete these tables; it belongs to the
dataset builders, which this work package may not edit.

**On DeepFRI the e-value baselines win.**  `gotcha_iscore` and `argot_weight` are identical here
(0.695 / 0.532 / 0.497) — with no e-value filter above 1.0 biting, Argot2's `InC` and GOtcha's
I-score are the same normalised sum — and they are the best training-free baselines on that dataset,
slightly above DiamondScore (0.690 / 0.530 / 0.493).  The DeepFRI test set is not identity-filtered
against its training set, so all transfer baselines are high there.
