# Datasets

`python -m protfunc.datasets build <name> --out <dir>` fetches the snapshot of `<name>` (to `$PROTFUNC_DATA`),
converts it and writes a `Dataset` to `<dir>`; `python -m protfunc.datasets list` lists the names.
In Python: `protfunc.datasets.build_dataset("cafa3_deepgoplus")` or `resolve("dataset", name)(snapshot)`.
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

The DeepGO datasets are pandas pickles, and `pickle.load` runs code. `protfunc.datasets._unpickle` loads them with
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

## deepgo_se (lockfile and builder, NOT downloaded)

`snapshots/deepgo_se.yaml` points to `training-data.tar.gz` of deepgo2 (7.06 GB, HTTP Last-Modified
2023-10-25; `data.tar.gz`, 15.0 GB, is not needed). It was not downloaded: with the two downloads above (about
11 GB on disk) it would have used most of the 25 GB budget once unpacked. `sha256` is therefore unpinned and
`as_of` (2021-11-16) is copied from the paper, not checked in the file. `build_se` assumes the layout given in the
deepgo2 README (`go.obo`, `<mf|bp|cc>/{train,valid,test}_data.pkl`, `terms.pkl`, `interpros.pkl`) and the
column names of the DeepGOZero pickles; it is tested only on a hand-made archive of that layout. Splits are
named `nohit_<aspect>`. The group file is not part of the member list, so no group check is made.

Paper (Table 6 of `kulmanov2024_deepgose.txt`): GO terms 6,851 / 21,356 / 2,829, proteins 43,279 / 58,729 /
59,257, groups 6,963 / 9,463 / 10,019, training 52,072 / 52,584 / 48,318, validation 2,964 / 2,870 / 4,970,
testing 4,221 / 3,275 / 5,969 (MFO / BPO / CCO). The MFO and BPO rows do not add up (train+valid+test exceed
the stated number of proteins); the CCO row equals DeepGOZero's. We cannot tell which is right without the data.

## go_releases

`snapshots/go_releases.yaml`: `go.obo` and `go-basic.obo` (35 files, 1.1 GB, all fetched and pinned) of the last
GO release of every year 2010-2026 (as listed on https://release.geneontology.org/; `go-basic.obo` does not
exist for 2010-2012) plus 2016-06-01 (DeepGOPlus paper) and 2021-11-16 (DeepGOZero, DeepGO-SE). `as_of` is the
directory date; `release` is the `data-version` header, which is earlier than the directory date in several
cases (e.g. 2016-06-01 holds data-version 2016-05-31, go-basic 2024-11-03 holds 2024-10-27, 2026-08-05 holds
2026-07-26).

## deepfri_go and deepfri_ec

Source: `preprocessing/data` of github.com/flatironinstitute/DeepFRI (Gligorijevic et al. 2021, Nat. Commun. 12:3168),
13 small files pinned in `snapshots/deepfri.yaml` (sha256, repository commit `3bd6c7e`, 2023-01-11, 19 MB in all) plus
the GO release below. No coordinate files are downloaded; the `structure` view holds the PDB chain id
(`PDBID-CHAIN`, e.g. `1ABC-A`) of every chain and nothing else. GO: `nrPDB-GO_2019.06.18` (SIFTS 2019/06/18, PDB
release 24.19, UniProtKB 2019.06; EXP-type and IEA labels together, as the paper says). EC: `nrPDB-EC_2020.04`
(the date is the file name's; the paper does not describe the EC set in the text we have). `deepfri_ec` has no
ontology (`ontology_path` is None, term-space release id `ec:nrPDB-EC_2020.04`), so `protfunc run` cannot run it;
`python -m protfunc._recipe.flat deepfri_ec --out DIR` does the same fit/predict/score for flat labels.

* Views: `sequence`, `structure` (chain ids), `hits:diamond` = the valid and test chains (queries) against the
  train+valid chains, DIAMOND 2.1.11 `--ultra-sensitive -e 10 -k0`, self hits removed. This table is **computed by
  the builder** (about 30 s on 8 threads), not published; it needs `diamond` on PATH (`hits=False` skips it).
* `labels` and `labels_propagated` are the same matrix: the term lists as published, nothing added or removed by us
  except that ids are resolved against the release (below). Rows = chains with at least one label in the aspect
  (GO MF 31,126, BP 29,563, CC 16,019 of 36,641; EC 19,201 of 19,201). `term_space` = the term lists of the annotation
  header: GO 489 / 1,943 / 320 terms (the paper's rule: terms annotating more than 30 (MF, CC) or 50 (BP) chains),
  EC 2,606 numbers incl. partial ones such as `3.2.2.-` (separate labels, as published).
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
