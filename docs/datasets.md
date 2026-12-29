# Datasets

`python -m deepgolab.datasets build <name> --out <dir>` fetches the snapshot of `<name>` (to `$PROTFUNC_DATA`),
converts it and writes a `Dataset` to `<dir>`; `python -m deepgolab.datasets list` lists the names.
In Python: `deepgolab.datasets.build_dataset("cafa3_deepgoplus")` or `resolve("dataset", name)(snapshot)`.
Needs `pandas` for reading the published pickles (see "Pickles" below); it is not a library dependency otherwise.

## Dataset

| field | content |
|---|---|
| `proteins` | `ProteinSet`; views `sequence`, `taxon` (NCBI id, if known), `domains` (sparse InterPro), `hits:diamond[_<aspect>]` (`HitTable`) |
| `labels[a]` | direct (non-propagated) experimental annotations, 0/1 `ProteinTermMatrix`; rows = proteins with >= 1 annotation in aspect `a` (`mf`, `bp`, `cc`) |
| `labels_propagated[a]` | the propagated annotations as published, same rows and columns |
| `term_space[a]` | the term list the paper trained on (subset of the columns of `labels[a]`) |
| `ontology_path`, `ontology()` | the `go.obo` shipped with the data; release id of every TermSpace = `obo_release_id` of that file |
| `splits` | name -> `Split`; `fold_counts(split, aspect)` counts proteins per fold with a label in the aspect |
| `meta` | paper, meaning of "experimental", source files with sha256, label-resolution counts, notes |

Direct and propagated annotations are resolved against the shipped `go.obo`: alternative ids become the primary
id, obsolete and unknown ids are dropped; the counts are in `meta["direct_label_resolution"]` and
`meta["propagated_label_resolution"]`. `Dataset.save(dir)` / `Dataset.load(dir)` write `proteins.parquet`,
`labels_<a>.npz`, `labels_propagated_<a>.npz`, `splits/*.parquet`, `views/*`, `dataset.json`.

## Pickles from the internet

The DeepGO datasets are pandas pickles, and `pickle.load` runs code. `deepgolab.datasets._unpickle` loads them with
a restricted unpickler: a global is resolved only if it is on an allow-list of numpy/pandas reconstruction
functions and plain value types; anything else (`os.system`, `builtins.eval`, `subprocess.Popen`, `numpy.load`,
...) raises `UnsafePickleError` before it is called. The list was derived by scanning the real files with
`scan_globals` (which records globals without running them): `numpy.core(._multiarray_umath).multiarray._reconstruct`,
`numpy.dtype/ndarray`, `pandas.core.frame.DataFrame`, `pandas.core.internals(.managers).BlockManager`,
`pandas.core.internals.blocks.new_block` (re-routed to `pandas._libs.internals._unpickle_block`, as pandas'
own `read_pickle` does for files written by pandas <= 1.3), `pandas.core.indexes.base.Index/_new_Index`,
`pandas.core.indexes.range.RangeIndex`, `pandas.core.indexes.numeric.Int64Index` (mapped to `Index`),
`functools.partial` (wraps the already checked `new_block`), `builtins.slice`. Residual risk: allowed
reconstructors get attacker-chosen data and may crash or use memory; they cannot call other code. Pickles
written by pandas >= 3 with the default string dtype reference pyarrow classes and are refused on purpose
(extend with `restricted_load(path, extra={...})` if you need them). The result is converted to Python lists
at once (`frame_columns`); no pandas object leaves the loader.

## cafa3_deepgoplus

Source: `data-cafa.tar.gz` of DeepGOPlus (Kulmanov & Hoehndorf 2020; README of
github.com/bio-ontology-research-group/deepgoplus, URL redirects from deepgoplus.bio2vec.net to deepgo.cbrc.kaust.edu.sa),
1.07 GB, as_of 2017-11-15. Time-based split `time_cafa3`: **train** = `train_data_train.pkl`, **valid** =
`train_data_valid.pkl` (10 % of the training proteins, DeepGOPlus's own validation set), **test** = CAFA3
benchmark (no-knowledge proteins that gained experimental annotation between t0 = 2017-02-13 and t1 = 2017-11-15,
`benchmark20171115/00README.txt`). Experimental = EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC.

* `labels`: training = CAFA3 `uniprot_sprot_exp.txt` (direct annotations known before Sept 2016); test = CAFA3
  ground truth `leafonly_{MFO,BPO,CCO}.txt` (the most specific terms only, so "direct" is minimal here).
* `labels_propagated` = `annotations` column of the pickles; `term_space` = `terms.pkl` (>= 50 annotations after
  propagation) split by namespace.
* `hits:diamond`: `test_diamond.res` (test queries against train+valid) and `valid_diamond.res` (valid queries
  against train), concatenated. The files hold only query, target and bitscore: `pident` is null.
* No taxon view: the published files carry no taxon. Test ids are CAFA target ids (`T1009...`), not accessions.

| aspect | train | valid | test | terms | paper: train+valid | paper: test | paper: classes |
|---|---|---|---|---|---|---|---|
| MF | 32,468 | 3,642 | 1,137 | 677 | 36,110 | 1,137 | 677 |
| BP | 48,121 | 5,379 | 2,392 | 3,992 | 53,500 | 2,392 | 3,992 |
| CC | 45,473 | 5,123 | 1,265 | 551 | 50,596 | 1,265 | 551 |
| all | 60,156 | 6,685 | 3,328 | 5,220 | 66,841 | 3,328 | 5,220 |

Paper (Table 1 of `kulmanov2020_deepgoplus.txt`): "Training size 36,110 / 53,500 / 50,596 / 66,841; Testing
size 1,137 / 2,392 / 1,265 / 3,328; Number of classes 677 / 3992 / 551 / 5,220" (MFO / BPO / CCO / All).
Train+valid per aspect are our sums (the paper does not split off a validation set).
GO release id of the dataset: `go:2016-01-16:e19da749`.

**Mismatches.** (1) Every number above matches. (2) The paper says GO "released on 1 June 2016"; the `go.obo` in
the archive has `data-version: releases/2016-01-16` (our release id above). GO 2016-06-01 itself is pinned in
`go_releases.yaml` (header `data-version 2016-05-31`) but is not what the data was built with. (3) 327 direct
annotation ids in `uniprot_sprot_exp.txt` and the leaf-only ground truth are not in that 2016-01-16 ontology
(terms created later) and are dropped (`meta`); 0 obsolete, 0 alt ids. (4) The paper describes training data
"before September 2016" and test from "September 2016 - November 2017"; the CAFA organisers' README gives
t0 = 2017-02-13 for the benchmark.

## deepgozero_swissprot

Source: `data.tar.gz` of DeepGOZero (README of github.com/bio-ontology-research-group/deepgozero; the old URL
redirects to bio2vec.net), 8.32 GB; only the aspect tables, `terms.pkl`, `interpros.pkl`, `go.obo`, `swissprot_exp.sim` and the DIAMOND
files are unpacked (0.5 GB). UniProtKB/Swiss-Prot 2021_04 (29 Sep 2021), GO 2021-11-16, as_of 2021-11-16.
Experimental = EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC, HTP, HDA, HMP, HGI, HEP. Splits `identity50_mf`,
`identity50_bp`, `identity50_cc`: one split per aspect (a protein can be in a different fold in another
aspect), whole groups of proteins linked by >= 50 % DIAMOND identity go to one fold (81 / 9 / 10 % of the groups
in random order, seed 0, `deepgozero_data.py`).

* `labels` = `exp_annotations`; `labels_propagated` = `prop_annotations`; `term_space` = `terms.pkl` (root excluded).
* Views: `sequence`; `taxon` from `orgs`; `domains` = sparse InterPro membership (vocabulary `interpros.pkl`,
  26,406 entries); `hits:diamond_mf/_bp/_cc` = `test_diamond.res` of each aspect (test queries against that
  aspect's train+valid; columns query, target, bitscore, pident).
* `meta["groups"]`: groups recomputed by us from `swissprot_exp.sim` (identity >= 50, connected components) and
  checked: the published folds never split a group.

| aspect | proteins | terms | groups | train | valid | test |
|---|---|---|---|---|---|---|
| MF | 43,279 | 6,868 | 22,445 | 34,716 | 3,851 | 4,712 |
| BP | 58,729 | 21,381 | 29,311 | 47,733 | 5,552 | 5,444 |
| CC | 59,257 | 2,832 | 30,006 | 48,318 | 4,970 | 5,969 |

Paper (Table 1 of `kulmanov2022_deepgozero.txt`, "UniProtKB-SwissProt dataset"): MFO 6,868 terms, 43,279
proteins, 22,445 groups, 34,716 / 3,851 / 4,712; BPO 21,381, 58,729, 29,311, 47,733 / 5,552 / 5,444; CCO 2,832,
59,257, 30,006, 48,318 / 4,970 / 5,969. Identical to our counts, including the group counts we recomputed.
GO release id: `go:2021-11-16:0a6b4876` (paper: GO "released on 2021-11-16"; matches).

**Mismatches.** (1) Paper: "77,647 reviewed ... proteins"; the union of the three aspects has 77,638 proteins
(9 fewer). All 77,647 are in `swissprot_exp.pkl` (not converted); the 9 missing ones (e.g. DNJA1_RAT, ZZZ3_MOUSE)
have an empty `prop_annotations` list in the published files, so no aspect contains them. (2) The paper says the split uses identity "over 50 %"; the code puts
pairs with identity >= 50 % into one group (`score < 0.5: skip`): we use the code, and the group counts agree.
(3) 1,604 direct terms in `exp_annotations` are obsolete in the shipped `go.obo` and are dropped; 3,461
alternative ids are resolved to their primary term, in both direct and propagated labels (the published
propagated lists contain alt ids). After that every direct label is also in the propagated labels.
(4) The paper's NetGO dataset (`data-netgo.tar.gz`, 2.5 GB) is not converted (not asked for; DESIGN.md names a
`netgo2` builder for later).

## deepgo_se

Source: `training-data.tar.gz` of deepgo2 (README of github.com/bio-ontology-research-group/deepgo2;
`https://bio2vec.net/data/deepgo/deepgo2/training-data.tar.gz`), 7.06 GB (7,062,285,322 bytes), sha256
`80cc5446...7a44` (pinned, checked twice), members dated 2023-10-25. The [released ensemble](methods.md#deepgo-se) additionally needs the model archive and the cellular component correction. UniProtKB/Swiss-Prot 2021_04, GO 2021-11-16 (`go.obo` of the archive: release id
`go:2021-11-16:0a6b4876`, the same file as DeepGOZero's), as_of 2021-11-16. Experimental = EXP, IDA, IPI, IMP, IGI,
IEP, TAS, IC, HTP, HDA, HMP, HGI, HEP. Splits `nohit_mf`, `nohit_bp`, `nohit_cc` (a protein can be in another fold in
another aspect): groups of proteins linked by any DIAMOND hit with e-value <= 1e-3, whole groups to one fold.

The archive holds, per aspect, `{train,valid,test}_data.pkl` (14 columns: `proteins`, `accessions`, `genes`,
`sequences`, `annotations`, `string_ids`, `orgs`, `interpros`, `exp_annotations`, `prop_annotations`,
`cafa_target`, `esm`, `esm2`, and a row `index`), `terms.pkl`, `interpros.pkl`, `ppi_*.bin` (DGL graphs),
`nextprot_data.pkl` (MF, BP; its pickles also hold torch tensors, which the restricted unpickler refuses), plus
`go.obo`, `go.norm`, `go-plus.norm`. The BP and CC training pickles are 3.7 GB each (they carry more columns), 8.1 GB
for the nine aspect pickles in total. The builder therefore **streams** them from the archive (`tarfile` mode
`r|gz`, one pass of about 15 min; nothing is written to disk) and keeps only `proteins`, `sequences`, `orgs`,
`interpros`, `exp_annotations`, `prop_annotations`; `go.obo`, `terms.pkl` and `interpros.pkl` are unpacked by the
snapshot (`members`, 0.6 MB). The sha256 of every streamed pickle is recorded in `meta["streamed_members_sha256"]`.
Not converted: neXtProt, PPI graphs, `esm` (ESM-1b, 1280-d), the group file (not shipped: no group check).

* `labels` = `exp_annotations`; `labels_propagated` = `prop_annotations`; `term_space` = `terms.pkl` (root excluded);
  same label resolution as DeepGOZero (alt ids resolved, obsolete dropped: 3,461 alt ids, 1,604 obsolete direct terms).
* Views: `sequence`, `taxon`, `domains` (InterPro, 26,406), **`embedding:esm2_t36_3B`** and, with `diamond: true`,
  `hits:diamond_<aspect>`.
* **The ESM2 view.** The column `esm2` (2560 float32) is written once into an `EmbeddingStore` at
  `$PROTFUNC_DATA/embeddings/esm2_t36_3B_UR50D.L36.mean.len1022.float32/` (0.75 GB, 76,548 distinct sequences) keyed by
  the sequence hash; the dataset view is an `EmbeddingView` (`get(ids)` -> float32 `[n, 2560]`). Nothing is
  recomputed. 2560 is the hidden size of `esm2_t36_3B_UR50D` and `deepgo/extract_esm.py` of deepgo2 is exactly that
  model, layer 36, mean over residues 1..min(len, 1022) (BOS and EOS excluded), which is what the encoder id says; we
  have not re-run ESM2, so "the vectors are what that script produces" rests on the code and the dimension. The 83,780
  rows whose sequence was already stored from another aspect were compared with the stored vector: 0 differ. A saved
  dataset records the store path and falls back to `$PROTFUNC_DATA/embeddings` when it is copied to another machine.
  The same store is what `PLMEmbedding("esm2_t36_3B_UR50D", layer=36, dtype="float32")` would use, so recomputed
  vectors of new proteins land beside the shipped ones.
* **`diamond: true`.** The archive ships no DIAMOND output and the paper uses no similarity baseline. The builder runs
  `diamond blastp --more-sensitive -e 10` (the sensitivity of DeepGOZero's `run_diamond.sh`; e-value 10 so that a
  predictor can filter) with the test proteins of an aspect as queries against its train+valid proteins and stores the
  hits as `hits:diamond_<aspect>` (query, target, pident, evalue, bitscore, ...).

| aspect | proteins | terms | train | valid | test | paper (Table 6): terms, proteins, train / valid / test |
|---|---|---|---|---|---|---|
| MF | 43,279 | 6,851 | 38,533 | 1,901 | 2,845 | 6,851, 43,279, **52,072 / 2,964 / 4,221** |
| BP | 58,729 | 21,356 | 52,584 | 2,870 | 3,275 | 21,356, 58,729, 52,584 / 2,870 / 3,275 |
| CC | 59,257 | 2,829 | 52,072 | 2,964 | 4,221 | 2,829, 59,257, **48,318 / 4,970 / 5,969** |
| union | 77,638 | | | | | "77,647" |

**Table 6 of the paper is wrong in two cells, and the data say which.** Terms and protein counts of all three rows and
the whole BPO row agree with the data. In the MFO row the paper gives 52,072 / 2,964 / 4,221, which are the CCO
numbers of the data (they add up to CCO's 59,257, not to MFO's 43,279); in the CCO row it gives 48,318 / 4,970 / 5,969,
which are the CCO numbers of DeepGOZero (Table 1 of that paper: the same 59,257 proteins, split by 50 % identity
instead of by any hit), so the row was copied from there. The real MFO split is 38,533 / 1,901 / 2,845 (sum 43,279). The group counts (6,963 / 9,463 / 10,019) cannot
be checked: the group file is not in the archive. The text says 77,647 proteins; the union of the three aspects has
77,638, the same nine fewer as in DeepGOZero's data (empty `prop_annotations`).

## cafa3_official

The official CAFA3 release of Zhou et al. 2019 (Genome Biology 20:244): `snapshots/cafa3_official.yaml`, builder
`deepgolab.datasets.cafa3_official`.  Nothing is a pickle; every input is plain text (FASTA, TSV, OBO).

| resource | what | sha256 (first 12) |
|---|---|---|
| `cafa3_supplement` | figshare 10.6084/m9.figshare.8135393 (the paper's data statement): `benchmark20171115.tar` (ground truth, NK/LK lists), `CAFA3_targets.tgz` (130,787 target sequences), the 630 official result sheets (anonymised models; baselines BN7U = Naive, BB7U = BLAST) | `2d10fa7cc7d0` |
| `cafa3_training_data` | `CAFA3_training_data.tgz` from biofunctionprediction.org: 66,841 Swiss-Prot proteins with experimental annotations (Sept 2016) | `0815e7fd2e8e` |
| `go_cafa3` | `go_cafa3.obo`, the ontology of the CAFA3 assessment tool (data-version 2016-05-31), from github.com/ashleyzhou972/CAFA_assessment_tool at commit 910af41 | `aafba59201c3` |
| `blast_plus` | NCBI BLAST+ 2.2.29 (a tool; only fetched when `blast=True`) | `f53e97aaff42` |

`build_dataset("cafa3_official", blast=False, deepgoplus_hits=False)`:

* **proteins**: the 66,841 training proteins (UniProt accessions) and the 3,329 benchmark proteins (CAFA3 target
  ids `T<taxon>...`, taxon in the `taxon` view; training proteins have none).  Views `sequence`, `taxon`;
  `hits:blast` with `blast=True` (BLAST+ 2.2.29 `blastp`, defaults, benchmark against training sequences, the
  tool's raw result is cached in `$PROTFUNC_DATA/cache/blast/`); `hits:diamond` with `deepgoplus_hits=True` (the
  `test_diamond.res` of DeepGOPlus, restricted to these ids: same targets, bitscores only).
* **labels**: `labels[a]` direct (training: `uniprot_sprot_exp.txt`; benchmark: the *leaf-only* ground truth, which
  is how CAFA ships it); `labels_propagated[a]` propagated by us along `is_a` + `part_of` inside the aspect (the
  assessment's own propagation), same rows and columns.  The benchmark's protein-binding-only MFO proteins are
  already removed in the release (its README).  Ground-truth terms that `go_cafa3.obo` does not know (120 pairs,
  annotations created after May 2016) are dropped and counted in `meta["direct_label_resolution_benchmark"]`.
* **term_space[a]**: terms with a training annotation (there is no published term list: the baselines have none).
* **splits** `nk_<a>`, `lk_<a>`, `nklk_<a>`: fold `train` = all training proteins, `test` = the official list
  `<a>o_all_type1` / `type2` / `typex`.  NK = no experimental annotation in any aspect at t0; LK = none in this
  aspect, some in another (`cafa_bm_build_go.m` of github.com/yuxjiang/CAFA2).  All other lists (species,
  `eukarya`, `prokarya`, and the `too_few` ones) are in `meta["benchmark_lists"]` / `meta["benchmark_lists_too_few"]`.
* **Compared with the DeepGOPlus copy**: its `benchmark20171115/groundtruth/leafonly_{MFO,BPO,CCO}.txt` are
  byte-identical to the official ones, its `uniprot_sprot_exp.txt` is identical to the official training file,
  its test set (3,328 targets) is exactly the union of the official lists; it lacks the NK/LK lists and the
  species lists.  Checked in `tests/cafa3official/test_official_dataset_slow.py`.
* **Training-data date**: the paper trains its baselines on Swiss-Prot at t0 = 2017-02-13; the published training
  data is from September 2016.  The 2017 training set is not available.

* **BLAST self hits** (`blast_self_hits="remove"`, default): the authors' `pfp_importblastp.m` drops hits with
  `sseqid == qseqid`.  Our benchmark ids differ from the training accessions, so we drop the hits whose sequence is
  identical to the query instead (1,918 hits, 1,902 proteins).  `"keep"` gives the raw tool output.  The cached hit
  table is the raw one; the prediction cache of the recipe runner is not keyed on the hit content, so rerun
  with `--force` after changing this parameter.
* **Official id swap**: the list files hold T2089630000462 (no ground truth) where the ground truth holds
  T2089630003090 (in no list).  We keep the lists as published; the protein has no labels and is not scored.

## go_releases

`snapshots/go_releases.yaml`: `go.obo` and `go-basic.obo` (35 files, 1.1 GB, all fetched and pinned) of the last
GO release of every year 2010-2026 (as listed on https://release.geneontology.org/; `go-basic.obo` does not
exist for 2010-2012) plus 2016-06-01 (DeepGOPlus paper) and 2021-11-16 (DeepGOZero, DeepGO-SE). `as_of` is the
directory date; `release` is the `data-version` header, which is earlier than the directory date in several
cases (e.g. 2016-06-01 holds data-version 2016-05-31, go-basic 2024-11-03 holds 2024-10-27, 2026-08-05 holds
2026-07-26).

## deepfri_go and deepfri_ec

Source: `preprocessing/data` of github.com/flatironinstitute/DeepFRI (Gligorijevic et al. 2021, Nat. Commun. 12:3168),
12 small files pinned in `snapshots/deepfri.yaml` (sha256, repository commit `3bd6c7e`, 2023-01-11, 29 MB in all) plus
the GO release below. No coordinate files are downloaded; the `structure` view holds the PDB chain id
(`PDBID-CHAIN`, e.g. `1ABC-A`) of every chain and nothing else. GO: `nrPDB-GO_2019.06.18` (SIFTS 2019/06/18, PDB
release 24.19, UniProtKB 2019.06; EXP-type and IEA labels together, as the paper says). EC: `nrPDB-EC_2020.04`
(the date is the file name's; the paper does not describe the EC set in the text we have). `deepfri_ec` has no
ontology (`ontology_path` is None, term-space release id `ec:nrPDB-EC_2020.04`), so `deepgolab run` cannot run it;
`python -m deepgolab._recipe.flat deepfri_ec --out DIR` does the same fit/predict/score for flat labels.

* Views: `sequence`, `structure` (chain ids), `hits:diamond` = the valid and test chains (queries) against the
  train+valid chains, DIAMOND 2.1.11 `--ultra-sensitive -e 10 -k0`, self hits removed. This table is **computed by
  the builder** (about 30 s on 8 threads), not published; it needs `diamond` on PATH (`hits=False` skips it).
* `labels` and `labels_propagated` are the same matrix: the term lists as published, nothing added or removed by us
  except that ids are resolved against the release (below). Rows = chains with at least one label in the aspect
  (GO MF 31,126, BP 29,563, CC 16,019 of 36,641; EC 19,201 of 19,201). `term_space` = the term lists of the annotation
  header: GO 489 / 1,943 / 320 terms (the paper's rule: terms annotating more than 30 (MF, CC) or 50 (BP) chains),
  EC 538 numbers incl. partial ones such as `3.2.2.-` (separate labels, as published).
* Splits: `published` (train 29,902 / valid 3,323 / test 3,416 chains for GO; 15,551 / 1,729 / 1,919 for EC) and
  `identity_30|40|50|70|95`: train and valid as published, **test = the test chains flagged `<X%` in
  `*_test.csv`**, the other test chains are fold `dropped`. Subset sizes GO 1,717 / 1,937 / 2,199 / 2,733 / 3,416, EC
  720 / 902 / 1,117 / 1,476 / 1,919. `<95%` is the whole test set. The flags are not nested as one would expect
  (6 GO and 1 EC test chains are in a lower-cutoff subset but not in a higher one, e.g. `5VFP-F` is flagged `<50%`
  but not `<70%`); we use the flags as published and list the chains in `meta["identity_subsets"]`.
* Files from the TorchDrug/GearNet Zenodo archives were **not** used: the DeepFRI repository already holds the five
  identity columns (`*_test.csv`), and the archives also ship the PDB structures (size not checked). GearNet's
  Table 4 (`zhang2023_gearnet.txt`) gives 15,550 / 1,729 / 1,919 (EC) and 29,898 / 3,322 / 3,415 (GO) chains for
  train / valid / test; the DeepFRI lists have +1 (EC train) and +4 / +1 / +1 (GO), presumably chains TorchDrug could
  not load. Asserted in `tests/data/test_deepfri.py` (slow).
* Two EC chains (`4UDF-1A`, `4UDF-1B`) have sequences and labels but are in none of the three lists: fold `dropped`.
* Files describe the identity as "cd-hit" in the paper (Methods, "no more than 40% sequence identical"); the
  cut-offs 30/50/70/95 appear only in the data files and in GearNet's Appendix F. See the leak report in
  `docs/reproductions/deepfri.md` for what our own searches find.

**GO release.** The data carry no `go.obo` and name no GO release. Found by experiment (`work/` probe, table in
`docs/reproductions/deepfri.md`): of the 13 GO releases from 2019-12-09 to 2020-12-08 only **2020-06-01** knows all
2,752 + 1 ids as current terms (the earlier ones lack `GO:0062197`, created 2019-12-10; the later ones have 3-13 alt ids)
and under it **every one of the 36,641 label sets is closed under `is_a`** within the published term lists (every other
release leaves at least 1,062 chains with a missing ancestor). So the published GO labels are the `is_a` closure of the
SIFTS annotations taken with that release (not `part_of`: 3,177 chains miss a `part_of` ancestor). The pinned
`go` resource of the lockfile is this release; term-space release id `go:2020-06-01:5af4fdd0`. Resolution counts of
the build: 0 alt ids, 0 obsolete, 0 unknown, 0 in another namespace.
