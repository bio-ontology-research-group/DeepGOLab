# Splits and external tools

`deepgolab.splits` builds train/valid/test splits of a protein set; `deepgolab.tools` runs DIAMOND and
MMseqs2 and returns alignment hits as a `HitTable`. Graph work (components, group-to-fold assignment,
GraphPart-style pruning, leak statistics) is Rust (`crates/pf-split`, 5e5 nodes / 5e7 edges in about 15 s).

```python
from deepgolab.tools import diamond, mmseqs
from deepgolab.splits import identity_split, leak_report

hits = diamond.search("sp.fasta", "sp.fasta", "work/sp_vs_sp")         # all-vs-all, Parquet + meta
split = identity_split(ids, hits, 50.0, {"train": .81, "valid": .09, "test": .10}, seed=0)
leak_report(split, hits)["max_identity"]                                # < 50 by construction
```

## Conventions (read these once)

* **Similar** = a hit in either direction with `pident >= min_identity` and `qcov, tcov >= min_coverage`
  (`strict=True`: `pident >` instead of `>=`). `pident` is the alignment identity of DIAMOND/MMseqs2 (percent
  of alignment columns), not identity over the shorter or longer sequence. Both coverages are alignment span
  over sequence length. Ids are UniProt accessions (`sp|P68871|HBB_HUMAN` becomes `P68871`).
* A split can only be as leak-free as its hit table is complete. Use all-vs-all with `max_target_seqs=0`
  (DIAMOND) or MMseqs2's default `--max-seqs 10^6`, a sensitive mode, and a loose e-value (default 1e-3).
  A leak report from the same table proves nothing about pairs the table does not contain;
  `leak_report(...)["n_in_hits"]` says how many test proteins occur in it at all.
* `Split.meta` records method, parameters, seed, `hits_tool`, `hits_version`, `hits_command`, counts and
  `fractions_actual`. Fractions are of *proteins*; whole groups move together, so a giant group makes them
  unreachable (look at `largest_group`).
* Tools write to a work directory below `$TMPDIR` (never `/tmp` unless `$TMPDIR` points there). A missing
  binary raises `deepgolab.tools.ToolNotFound` with an install hint.

## Which call reproduces which published recipe

| Recipe | Call | What the paper says / does not say |
|---|---|---|
| DeepGOZero (Swiss-Prot) | `identity_split(ids, diamond_hits, 50.0, {"train": .81, "valid": .09, "test": .10}, strict=True)` | TXT kulmanov2022_deepgozero: "We place proteins with sequence identity over 50% into the same groups and used 81% of the groups for training, 9% for validation and 10% for testing"; Diamond for pairwise identity (card). Not stated: Diamond version and sensitivity, coverage filter, identity definition, how groups were drawn. "81 % of the *groups*" is a share of groups, we assign by *proteins* (largest group first), which differs when group sizes vary. |
| DeepGO-SE (Swiss-Prot) | `identity_split(ids, diamond_hits_evalue_1e-3, 0.0, fractions)` | TXT kulmanov2024_deepgose: "any similarity hit with maximum e-value score of 0.001", Diamond v2.0.9, groups split into train/valid/test. Not stated: fractions (pass the DeepGOZero ones if you want them), sensitivity. `min_identity=0` makes every hit an edge. |
| ProteInfer random | `random_split(ids, {"train": .8, "valid": .1, "test": .1})` | TXT sanderson2023_proteinfer, Table 2: about 80/10/10 (438,522 / 55,453 / 54,289 sequences). |
| ProteInfer clustered | `group_split(ids, uniref50_cluster_of_each_protein, {"train": 1/3, "valid": 1/3, "test": 1/3})` | UniRef50 clusters kept together, "approximately equal numbers of sequences to each fold" (Table 3: 182,965 / 180,309 / 183,475). The cluster id per protein comes from UniProt (UniRef50 mapping), which this package does not download. |
| CLEAN split10/30/50/70/100 | `identity_split(ids, hits, t, {f"fold{i}": .2 for i in range(5)})` or `group_split(ids, identity_groups(mmseqs.cluster(fasta, t/100), ids, method="cluster"), ...)` | Card/README of yu2023_clean: identity-cluster splits of Swiss-Prot at 10, 30, 50, 70, 100 %, 5 folds each (cross-validation). The clustering tool and the construction of the New-392 / Price-149 test sets are not named in the text we have (paywalled paper, README only), so the published lists are better used with `fixed_split`. Not checked here: whether MMseqs2 clustering is sensitive enough at 10 %; all-vs-all hits with `components` do not depend on it. |
| DeepFRI | `fixed_split(files={"train": ..., "valid": ..., "test": ...})` | TXT gligorijevic2021_deepfri: 80/10/10 partition with CD-HIT, "test set is chosen to be no more than 40% sequence identical to the training set"; the lists are published (flatironinstitute.org/~vgligorijevic/DeepFRI_data). CD-HIT itself is not wrapped; an approximation is `identity_split(..., 40.0, method="prune")` on DIAMOND hits (different identity definition). The 30/40/50/70/95 % test subsets of later papers: use `leak_report` bins or subset the fixed test list by `max_identity_to_fold`. |
| CAFA (time) | `time_split(time_split_targets(t0, t1, ontology), t0_proteins)` | TXT zhou2019_cafa3: benchmark = proteins that gain experimental annotation between t0 and t1, split into NK / LK (and PK in CAFA2+). Exact CAFA3 dates are in its Figure 13, not in the extracted text. `knowledge=["NK"]` selects the no-knowledge benchmark. |
| DeepGOZero / NetGO time split | `fixed_split` or `time_split` | Train: annotated Dec 2018 or before; valid: Jan 2019-Jan 2020; test: Feb-Oct 2020 (kulmanov2022_deepgozero). The date filtering is done on annotations (`AnnotationSet.filter(before=, on_or_after=)`), not here. |
| GraphPart | `identity_split(ids, hits, 30.0, folds, method="prune")` | TXT teufel2023_graphpart. See below. |

## GraphPart-style pruning (`method="prune"`)

1. Initial groups: single linkage over the hits above threshold in order of decreasing identity, refusing a merge
   that would make a group larger than `max_group_size` (default: size of the smallest fold), or your own
   `clusters=` table (e.g. `mmseqs.cluster`).
2. Groups go to folds, largest first, into the fold with the largest deficit (seeded ties).
3. Repeat from i = 1: every protein with more similar neighbours in another fold than in its own moves there
   (`move=False` skips this); then c = number of proteins with a similar neighbour in another fold; stop at 0;
   otherwise drop `ceil(c * max(0, log10(i/100) + 1))` of them (at least one), most cross-fold neighbours first.
   Dropped proteins get fold `"dropped"`; `meta["prune"]` has `moved`, `moved_events`, `dropped`, `iterations`.

Differences from GraphPart: the paper's text gives the factor as "c x log10(i/100) + 1", which is negative for
small i; we read it as `log10(i/100) + 1` clamped to [0, 1] and at least one removal per iteration (reached
fully at i = 100). Identity is DIAMOND/MMseqs2 local identity, not the Needleman-Wunsch identity over the
shorter sequence (the paper's default); class balancing, the "priority" labels and the 1-vs-rest remainder
trick for validation are not implemented; ties are broken by a seeded hash, not by the order of the input.
`components` is the safer choice when separation matters more than keeping every protein; pruning keeps
more proteins when one component spans most of the data (see the benchmark in `reports/splits.md`).

## Other splits

* `species_split(ids, taxa, test_taxa=[...])` or `holdout_fraction=0.2` (whole taxa, in seeded order, up to the
  fraction); `taxon_groups={taxon: clade}` keeps a clade together.
* `term_holdout(labels, terms=[...] | n=100)` removes terms from the training label matrix (zero-shot).
* `identity_groups(hits, ids, 50.0)` gives the group labels alone (for stratified or cross-validation use).
