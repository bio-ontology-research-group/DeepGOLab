# Report: data (snapshot + datasets)

Branch `wp/data`. No Rust. Python run with `PYTHONPATH=python` (the package is not installed: no maturin build was needed).

## Built (files)
* `python/deepgolab/snapshot.py`: `Snapshot` (pydantic lockfile; resumable, atomic, sha256-checked, content-addressed fetch; pin on first fetch; safe unpack of tar.gz/zip with `members` selection; `assert_not_after` -> `LeakError`; lazy `ontology()`).
* `python/deepgolab/datasets/`: `base.py` (`Dataset`, `SparseView`, save/load), `_unpickle.py` (restricted unpickler + `scan_globals`), `_convert.py`, `cafa3.py`, `deepgozero.py` (`deepgozero_swissprot`, `deepgo_se`), `__main__.py` (`python -m deepgolab.datasets build|list`).
* `snapshots/`: `cafa3_deepgoplus.yaml`, `deepgozero_swissprot.yaml` (both pinned), `go_releases.yaml` (35 files, pinned), `deepgo_se.yaml` (NOT pinned, not downloaded).
* `tests/data/*`, `tests/fixtures/data/mini.obo`, `docs/snapshots.md`, `docs/datasets.md` (counts, paper comparison, mismatches).

## Results (details and quoted paper numbers in docs/datasets.md)
* CAFA3 (DeepGOPlus) and DeepGOZero Swiss-Prot: **every count equals the paper's** (proteins per fold and aspect, term numbers; for DeepGOZero also the number of groups, recomputed from `swissprot_exp.sim`, and no group spans folds). Slow tests assert the paper numbers.
* Mismatches found: CAFA3 `go.obo` in the archive is data-version 2016-01-16, paper says GO of 1 June 2016. DeepGOZero: 77,638 proteins in the three aspects vs 77,647 in the paper (9 proteins have an empty propagated list in the published files). DeepGO-SE paper Table 6 rows for MFO/BPO are internally inconsistent (train+valid+test > proteins). Details in docs/datasets.md.
* Build time (CLI, this machine, data on disk): cafa3 29 s, deepgozero 27 s; output 43 MB / 48 MB. Disk used in `/mnt/data2/leechuck/protfunc-data`: 11 GB of the 25 GB budget (two archives 1.07 + 8.32 GB, extracted selections 0.4 + 0.5 GB, 35 GO files 1.1 GB, existing `ontology/` 0.1 GB).

## Decisions and deviations from DESIGN.md
* `Snapshot.path(name)` returns the directory of extracted members when the resource has `unpack`, else the file; `archive_path(name)` gives the archive. Resource fields added: `filename`, `unpack`, `members`, `as_of_note` (DESIGN.md lists `path` instead of `filename`/`unpack`).
* `as_of` = date of the newest knowledge in the file (not download/file date). A resource without `as_of` raises `LeakError` in `assert_not_after` (an unknown date cannot be certified). For GO releases `as_of` is the release directory date, which may be later than the `data-version` header (the conservative direction).
* Pinning rewrites the lockfile with `yaml.safe_dump` (comments are lost; layout changes to block style).
* `Dataset.term_space` is a dict aspect -> `TermSpace` (the paper's training term list); `labels[a]` columns are all terms of the aspect occurring in the data (`select_terms(term_space[a])` restricts). Rows = proteins with >= 1 propagated annotation in the aspect. `splits` is one `Split` per aspect for DeepGOZero (`identity50_<a>`, the grouping is per aspect) and one for CAFA3 (`time_cafa3`).
* CAFA3 "direct" labels: train = `uniprot_sprot_exp.txt`, test = leaf-only ground truth (the only direct form shipped); documented. Validation fold = DeepGOPlus's `train_data_valid.pkl`.
* CAFA3 hits have no `pident` (null). Hit views for DeepGOZero are per aspect (`hits:diamond_mf` ...) because each aspect has its own train database; CAFA3 uses `hits:diamond`.
* Taxon view only for DeepGOZero (`orgs`); not available for CAFA3.
* Alt ids resolved to primary ids and obsolete/unknown ids dropped in both direct and propagated labels (the published propagated lists contain alt ids); counts in `meta`. A small OBO reader (`OboInfo`: namespace, alt ids, obsolescence only) is used because `Ontology` belongs to another package.
* Restricted unpickler: allow-list derived by scanning the real files; `new_block` mapped to `_unpickle_block`, `Int64Index` to `Index` (same re-routing as pandas' own compat). pandas-3-default-string-dtype pickles (pyarrow classes) are refused on purpose.
* `build_dataset(name)` default lockfile dir is `<repo>/snapshots` (found relative to the source tree; not packaged by maturin).

## NOT done / NOT verified
* `deepgo_se`: lockfile and builder only. Not downloaded (7.06 GB archive; budget). sha256 unpinned; `as_of` copied from the paper. Builder tested only on a hand-made archive with the layout of the deepgo2 README; real column names and root directory unverified. `python -m deepgolab.datasets build deepgo_se` would download 7 GB.
* `netgo2` (named in DESIGN.md) and DeepGOZero's `data-netgo.tar.gz` not built (not in the task).
* `Snapshot.ontology()` tested only with a stand-in `Ontology` (the real one is another package); datasets do not use it.
* Not tested: concurrent fetches of the same resource; servers that return `Content-Encoding: gzip` for the archive.
* The `go_releases` lockfile was not cross-checked against the four files already in `protfunc-data/ontology/` (different names, not content-addressed); `go-basic_2016-06-01` there has the same size (32,192,871) as our pin.
* No benchmark for Rust (no Rust in this package).

## Changes needed in files I may not edit
* `pyproject.toml`: add an extra for reading the published pickles: `data = ["pandas>=1.5"]` (currently only in `dev`). The builders `cafa3_deepgoplus`, `deepgozero_swissprot` import pandas indirectly (inside the unpickler); everything else works without.
* `pyproject.toml` maturin config: package `snapshots/*.yaml` as data if `build_dataset` should work from an installed wheel (now: only in a source checkout).

## Tests (real output)
```
$ PYTHONPATH=python .venv/bin/python -m pytest -q tests
......ss...........................                                      [100%]
33 passed, 2 skipped in 5.77s
$ PROTFUNC_DATA=/mnt/data2/leechuck/protfunc-data PYTHONPATH=python .venv/bin/python -m pytest -q tests -m slow   # real files, paper counts
..                                                                       [100%]
2 passed, 33 deselected in 46.44s
$ .venv/bin/ruff check python/deepgolab/snapshot.py python/deepgolab/datasets tests/data
All checks passed!
```
Test list: lockfile round trip and validation; first-fetch pin (hash and size vs hashlib on known bytes, store path, lockfile on disk, no second request); mismatch after pin; size mismatch; resume (server log shows `Range: bytes=6000-`); LeakError (equal date ok, newer, undated); unsafe tar/zip (`..`, absolute, escaping symlink), member selection and re-extraction; lazy ontology with stand-in; restricted unpickler (benign pandas pickle read; `os.mkdir` payload refused and not executed; eval/exec/system/Popen/numpy.load/pickle.loads refused; explicit `extra`); Dataset round trip; builders on hand-made archives with hand-computed expectations (CAFA3 and DeepGOZero layouts, DeepGO-SE layout); union-find threshold; slow: real counts equal the papers'.

## Resources: URL, size, sha256, as_of
How `as_of` was determined: CAFA3 = date of the CAFA3 test benchmark (2017-11-15, paper + `benchmark20171115` README; the tarball was modified 2021-06-02). DeepGOZero = later of Swiss-Prot 2021_04 (29 Sep 2021) and GO 2021-11-16 as stated in the paper (tarball modified 2022-01-13). DeepGO-SE = same dates from the paper, unverified (archive modified 2023-10-25). GO files = directory date on release.geneontology.org (header `data-version` in the last column, may be earlier).

| URL | size (bytes) | sha256 | as_of | snapshot |
|---|---|---|---|---|
| `https://deepgoplus.bio2vec.net/data/data-cafa.tar.gz` | 1,072,198,260 | `770a48bc503b3df4eab133e56c9ef602cf80dffa5634f4fd0b3a88df894c8112` | 2017-11-15 | cafa3_deepgoplus |
| `https://deepgo.cbrc.kaust.edu.sa/data/deepgozero/data.tar.gz` | 8,317,208,621 | `1ba1b70547b3ed5f620a001145f3bbe3cc5a9117935216a678a8dc78baecf9eb` | 2021-11-16 | deepgozero_swissprot |
| `https://bio2vec.net/data/deepgo/deepgo2/training-data.tar.gz` | 7,062,285,322 | `not pinned (not downloaded)` | 2021-11-16 | deepgo_se |

GO release files (`https://release.geneontology.org/<dir>`):

| path | size | sha256 | as_of | data-version |
|---|---|---|---|---|
| 2010-12-01/ontology/go.obo | 20,403,704 | `45fb8a375954c4b022081c0ce4006ba23ec13a10be9becec0880439159d9236f` | 2010-12-01 | data-version 2010-11-30 |
| 2011-12-01/ontology/go.obo | 24,369,315 | `4928c51379812ec46590b22c278a9c37958871251957b2dd7b56b8005bedf8cc` | 2011-12-01 | data-version 2011-11-30 |
| 2012-12-01/ontology/go.obo | 27,948,460 | `97b79dfba6887a0d3f21077e565568315f3881f178a35343cca50bbebd7441a9` | 2012-12-01 | data-version 2012-11-27 |
| 2013-12-01/ontology/go-basic.obo | 27,361,464 | `2004f361f5d485e181f62068fa2b5ad1811c736a6476d994b805003be447afcd` | 2013-12-01 | data-version 2013-11-30 |
| 2013-12-01/ontology/go.obo | 29,346,400 | `8213ab1fe16eba48105c0d5d67225d3989f908cd283a3ab7f9bc48e94b482fac` | 2013-12-01 | data-version 2013-11-30 |
| 2014-12-01/ontology/go-basic.obo | 29,444,502 | `cbddec0e9816acb6c9599db36e19bf96d3a75c9b79ad4ac4869c9064951578bb` | 2014-12-01 | data-version 2014-11-29 |
| 2014-12-01/ontology/go.obo | 31,655,112 | `74918157765da8d86ad0d72c1e182127bd8b81e002037b2fa1470f438c87dd6f` | 2014-12-01 | data-version 2014-11-29 |
| 2015-12-01/ontology/go-basic.obo | 31,478,395 | `55ad17c12b3551368b8928dc08fe6ff7bd00bb12956846ade5d83820cf4aa81b` | 2015-12-01 | data-version 2015-11-27 |
| 2015-12-01/ontology/go.obo | 33,972,504 | `db4cf2b1fe734e535e13f134e03ed854cc3bf7aa968946213843612fa638d36a` | 2015-12-01 | data-version 2015-11-27 |
| 2016-06-01/ontology/go-basic.obo | 32,192,871 | `aafba59201c3bee0105d689dc5f1bf98a6ddbf386c341c3a7cf00ec2b6fdde3d` | 2016-06-01 | data-version 2016-05-31 |
| 2016-06-01/ontology/go.obo | 34,762,536 | `9b4c0c28d73ba41ae4c684d78b354d2c8bea691a5d759d4cdd188eecdd307ca2` | 2016-06-01 | data-version 2016-05-31 |
| 2016-12-01/ontology/go-basic.obo | 33,120,469 | `f52c5907e4a00428bb642e66fcc017b4fa3ea7b1f6bd1e51473eb43346d45511` | 2016-12-01 | data-version 2016-11-29 |
| 2016-12-01/ontology/go.obo | 35,794,008 | `c76c2627bb5ed730fedc9e9aeb152f23ee5b04a2272068895072cfe437147823` | 2016-12-01 | data-version 2016-11-29 |
| 2017-12-01/ontology/go-basic.obo | 33,755,555 | `0eebb1db9f477b98b895ffb502a2523ea71a3cbcb47de11c876ad811e4f1c0b8` | 2017-12-01 | data-version 2017-11-30 |
| 2017-12-01/ontology/go.obo | 36,479,727 | `27d8dec320a64a8e4a9f32996bbdda3e336cd9dd24a98d22904ad00f15ace863` | 2017-12-01 | data-version 2017-11-30 |
| 2018-12-01/ontology/go-basic.obo | 30,920,991 | `2932e4f352d9d18099b336c7a6ced5f9e2ee3483ce05fedbc60aa05a3848808d` | 2018-12-01 | data-version 2018-12-01 |
| 2018-12-01/ontology/go.obo | 33,654,831 | `8d3c1eeb16a9b68cf1de1ef717a4a2f527ab9b1d56eeb94d8844eaf2483e591b` | 2018-12-01 | data-version 2018-12-01 |
| 2019-12-09/ontology/go-basic.obo | 31,294,034 | `fa2d88125ae6ccc372f56bf352253194ad1612238c15488ef33da2a887c5a7dd` | 2019-12-09 | data-version 2019-12-09 |
| 2019-12-09/ontology/go.obo | 34,039,168 | `9d7c9ac9be375b293ee6c9d90c6fff05a763352f90d9b8e7a0fb7bc86724eb15` | 2019-12-09 | data-version 2019-12-09 |
| 2020-12-08/ontology/go-basic.obo | 30,968,209 | `bd6474bd048a67021b2cf482b056b1074ea8f96ddd60e6ae13e24af68cbe5c46` | 2020-12-08 | data-version 2020-12-08 |
| 2020-12-08/ontology/go.obo | 33,762,076 | `6967017be4fe7f5c9ecebb71ee881a47a520a09548c6ddc40faaddaa7c4d75de` | 2020-12-08 | data-version 2020-12-08 |
| 2021-11-16/ontology/go-basic.obo | 30,894,516 | `dd5f9adc35b6309412161c43f7b39d23dc1954bcb81ff035ffddd379de3e1031` | 2021-11-16 | data-version 2021-11-16 |
| 2021-11-16/ontology/go.obo | 33,820,417 | `0a6b4876004554c7bfa784bba6e6e8558b5711eb1d1abf85a751e6c70909af83` | 2021-11-16 | data-version 2021-11-16 |
| 2021-12-15/ontology/go-basic.obo | 30,917,294 | `1ce9dcc9835de8cb7ea670b009c3ea07285aed45a3fb07b98b49ba0b208d944a` | 2021-12-15 | data-version 2021-12-15 |
| 2021-12-15/ontology/go.obo | 33,854,570 | `664ae6dee881c4d304f497ca4d820f5ee66ce6c332e8e6117201206dbecfe0ec` | 2021-12-15 | data-version 2021-12-15 |
| 2022-12-04/ontology/go-basic.obo | 30,977,453 | `8adb42126f011841e1284a6174f025a60cae44e442bd2a033fee5a8c4021155d` | 2022-12-04 | data-version 2022-12-04 |
| 2022-12-04/ontology/go.obo | 34,075,376 | `bb5972a4233c789af77750e680ed4a2123c5c236c08366e523f45e5eba2a7eee` | 2022-12-04 | data-version 2022-12-04 |
| 2023-11-15/ontology/go-basic.obo | 31,136,976 | `0098e05bdb1a712a0bfa5ad7d3bb584d1dc0306667dcd69a3cc6cd40f5d7aa2c` | 2023-11-15 | data-version 2023-11-15 |
| 2023-11-15/ontology/go.obo | 34,315,495 | `5d0d56ab97594655ed37025dd41e8a9997bcd4eecba3f01a9e9fb166f872bee5` | 2023-11-15 | data-version 2023-11-15 |
| 2024-11-03/ontology/go-basic.obo | 31,203,206 | `385331279bd6d44666a6959a9a1719d9b3600c7801313d33745f043934d1912f` | 2024-11-03 | data-version 2024-10-27 |
| 2024-11-03/ontology/go.obo | 34,823,340 | `74c8e77a44528e60b7878e97e6e849f916cae2df28818af6b05acb5a477139a6` | 2024-11-03 | data-version 2024-11-03 |
| 2025-10-10/ontology/go-basic.obo | 31,417,323 | `4e3ce039a6ad3d45e2752097625330152cc8ae97d35d824c7fcb0735b45d0fc3` | 2025-10-10 | data-version 2025-10-10 |
| 2025-10-10/ontology/go.obo | 35,266,549 | `be1e8bb014140738729bf555f638bb605e1a48c149671d41a6bcd074db6b851a` | 2025-10-10 | data-version 2025-10-10 |
| 2026-08-05/ontology/go-basic.obo | 32,227,785 | `b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc` | 2026-08-05 | data-version 2026-07-26 |
| 2026-08-05/ontology/go.obo | 36,726,956 | `d3593751d885ca160b2ab7baf6c7eccd88ca3c4599f79436c674bad661095ff0` | 2026-08-05 | data-version 2026-07-26 |
