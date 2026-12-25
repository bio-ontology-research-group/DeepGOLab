# A library for protein function prediction: outline for approval

Written 2026-12-25. Status: proposal, nothing implemented. Working name in this text: **the library**
(a name is an open point, see the end).

## 1. What the literature says

Collected: 432 papers and software items in this folder (198 as PDF, 133 as open full text, 97 as abstract
or repository README only, 4 not obtainable). Each has a card in `cards/` (inputs, encoder, head, loss,
ontology use, split, metrics, headline numbers, code). Per-theme summaries: `notes_sequence.md`,
`notes_structure.md`, `notes_network_text_multimodal.md`, `notes_benchmarks_splits_metrics.md`,
`notes_frameworks.md`. Checks I ran: all 996 quoted sentences are found word for word in the saved texts;
364 of 367 numeric headline results are found in the saved text of their paper (the 3 others are
formatting, e.g. "40,818"). Not checked: that each number sits in the table the card names. Cards written
from abstracts only (97) are thin; some full-text cards are thin too (e.g. ProtBoost, CAFA-evaluator).

Five findings drive the design.

1. **Every method is the same chain with a few links swapped.** Inputs → fixed features → trainable encoder
   → label scorer → loss → training → (combination with other predictors) → ontology post-processing →
   scoring. Papers differ in two or three links and re-implement the rest by hand. Of the 223 method and
   encoder cards, 184 use sequence, 96 structure, 33 text, 32 an interaction network, 28 domains.
2. **The split and the metric explain more of the reported numbers than the model does.** Time-based
   (CAFA, NetGO), grouped by sequence identity (DeepGOZero at 50 %, ProteInfer by UniRef50, CLEAN at
   10–100 %), fixed published lists (DeepFRI test subsets at 30/40/50/70/95 %), random. GearNet-type papers
   report at the 95 % subset, DeepFRI at 40 %, ProteinWorkshop at 30 %. "Fmax" on the DeepFRI data is
   computed on a flat label list without ontology propagation and is not the CAFA Fmax; "AUPR" has two
   incompatible meanings (average over terms; over all protein–term pairs). So numbers across papers
   cannot be compared, and no existing tool lets one run method A under the split and metric of paper B.
3. **Homology transfer is a component of almost every winning system, not only a baseline.** DIAMOND/BLAST
   scores are blended (DeepGOPlus weighted sum), ranked (GOLabeler/NetGO learning-to-rank) or stacked
   (ProtBoost boosting plus a graph network over GO; our own DeepGO++ logistic stacker). A library that
   only covers neural models misses this.
4. **Side data leak the answers.** STRING text-mining and database channels, UniProt descriptions,
   literature after the cutoff date, automatic UniProt annotations, and the training data of the protein
   language model itself. Our own DeepGO++ work lost months to one such bug (annotation dates). Leak
   control must be built into the data layer, not left to each recipe.
5. **No existing library does this; several cover one part.** Checked in the 123 library cards and by
   two further web searches on 2026-12-25 (one more would not prove absence).

   | Existing tool | What it covers | What is missing |
   |---|---|---|
   | TorchDrug/PEER, ProteinWorkshop, ProteinShake, Biotrainer, SaProtHub | Encoders, training, fixed function datasets (mostly the DeepFRI lists) | Ontology, time split, network/text input, homology transfer, combination, CAFA scoring |
   | ProFAB (2023, inactive since) | GO and EC datasets with random, similarity and time splits; classical classifiers | One yes/no classifier per term on hand-made features; no ontology, no language-model or structure encoders, no CAFA scoring |
   | PLUG (Nov 2026) | Builds leak-free splits across eleven function datasets incl. CAFA5 | Splits only: no models, ontology or metrics |
   | LAFA / CAFA-evaluator | Rolling time-based assessment of containerised methods; official metrics | Methods are black boxes, not rebuilt from parts; no training |
   | BeProf (2024) | Fixed datasets and tables for 14 GO methods | A comparison, not a library |
   | mOWL, deepgo2 | Ontology axioms and EL embeddings | No general encoders, splits or benchmark layer |

   Published methods themselves are stand-alone script collections. The best design model is PyKEEN
   (knowledge-graph embeddings): small interchangeable parts, a pipeline function, and one configuration
   file per reproduced paper. We reuse rather than rebuild: DataSAIL / graph-part style pruning for
   splits (as PLUG does), the official evaluator as test oracle, mOWL for axioms.

## 2. The parts

A method is one choice per row. The right column shows that the same rows describe very different papers.

| Part | What it decides | Choices the library ships | Examples |
|---|---|---|---|
| **Snapshot** | Which releases and dates of every data source, **the ontology included**; nothing newer than the cutoff may be read. Annotations and the ontology release they were written against are stored as one matched pair (section 2a) | UniProt, GOA **with its GO release**, EC list, STRING (per channel), InterPro, PDB/AlphaFold DB, literature index; training-data date of each pretrained model | CAFA3: annotations before 2016-09; DeepFRI: SIFTS 2019-06 |
| **Ontology** | Label vocabulary and its logic | GO, EC tree, HPO, Pfam clans, KEGG KO; relations to propagate (`is_a`, `part_of`, optionally `regulates`); taxon constraints; optionally full axioms in EL normal form | DeepGOPlus: all relations; CAFA: `is_a` + `part_of`; DeepGO-SE: axioms |
| **Labels** | Which annotations count and which terms are predicted | Evidence-code filter; handling of `NOT` and of "protein binding"; propagation at training time yes/no; term selection (minimum count, flat leaf list, all terms) | DeepFRI: terms with > 30/50 chains, flat; DeepGOZero: all terms |
| **Views (inputs)** | What is known about a protein | Sequence; structure (PDB, AlphaFold DB, ESMFold); alignment hits; domains; interaction network; text; taxon; gene neighbourhood | DeepGraphGO: domains + STRING; DPFunc: sequence + structure + domains |
| **Split** | Who is in train, validation, test | Time (two snapshots; no/limited/partial-knowledge targets); identity groups (tool + threshold; grouping or pruning); structure clusters; species or clade held out; random; published fixed lists; held-out terms (zero-shot); held out from language-model pretraining | see finding 2 |
| **Features** | Fixed, cacheable numbers per view | One-hot / k-mers; language-model embeddings (model, layer, pooling, per-residue or pooled); 3Di tokens; residue graphs (contact < 10 Å, kNN, typed edges); domain vector; network embedding; text embedding | ESM-2 mean-pooled; GearNet 7-edge-type graph |
| **Encoder** | Trainable map from features to a protein vector (or per-residue vectors) | MLP; 1D CNN; transformer incl. fine-tuned language models (full or LoRA); graph networks on residues (GCN, relational, vector-equivariant); graph attention over the interaction network; fusion (concatenate, cross-attention, gated) | DeepGOCNN; GearNet; ESM-GearNet serial fusion |
| **Label scorer** | How a protein vector becomes a score per term | Flat sigmoid; hierarchy-constrained (DeepGO, coherent networks); term embeddings from the GO graph (TALE, PFresGO); geometric ontology embeddings and semantic entailment (DeepGOZero, DeepGO-SE); term-text encoder for unseen terms (ProtNote, ProTranslator); nearest neighbours / class centres (goPredSim, CLEAN) | — |
| **Loss** | What is optimised | Cross-entropy (plain, class-weighted); focal, asymmetric, rank; positive-unlabelled; triplet / supervised contrastive; axiom losses; hierarchy penalties | CLEAN: triplet; PU-GO: positive-unlabelled |
| **Training** | How | Optimiser, schedule, sampling, early stopping, frozen vs fine-tuned, out-of-fold predictions; also "fit" for non-gradient learners (boosted trees, logistic regression, index build) | — |
| **Transfer predictors** | Methods with no trained network | Naive frequency; DIAMOND/BLAST/MMseqs2 score transfer; Foldseek transfer; neighbour vote in the network; InterPro2GO | CAFA baselines; NetGO components |
| **Combiner** | Merging several predictors | Weighted sum tuned on validation; learning-to-rank; logistic or boosted stacker; graph network over GO | DeepGOPlus; GOLabeler; ProtBoost; DeepGO++ |
| **Post-processing** | Making scores consistent | True-path propagation (max over descendants); taxon-constraint masking; calibration | — |
| **Scoring** | The number in the table | CAFA protein-centric Fmax, IA-weighted Fmax, Smin; term-centric AUPR/AUROC; flat-list Fmax and pair-wise AUPR (DeepFRI/GearNet style); EC precision/recall/F1; breakdown by identity to training set, term frequency, knowledge class; paired bootstrap intervals | every metric has one unambiguous name |
| **Recipe** | One file = one paper | All of the above plus seeds and the published target numbers with a tolerance | `recipes/deepgoplus_cafa3.yaml` |

Two rules keep this combinable:

- **Everything that produces scores has one interface**: `fit(proteins, labels, split)` and
  `predict(proteins) → sparse protein × term score matrix`. A neural model (features + encoder + scorer +
  loss + training), a DIAMOND transfer, a nearest-neighbour index and a combiner over other predictors are
  all "predictors". This is the same idea as GSPA's `Predictor` interface, and it makes stacking and
  baselines free.
- **Splits and labels are files, not code.** A split is a small table (protein, fold) plus a record of how
  it was made and a leak report (highest identity between train and test, by tool). Any predictor can be
  run on any split, any score matrix scored by any metric. This is what makes the cross-comparison in
  finding 2 possible.

## 2a. Ontology versions and annotations (added 2026-12-25 after Robert's question)

Yes: the ontology is part of the snapshot, and the two cannot be pinned separately. An annotation file is
only meaningful with the ontology release it was written against. Between releases terms are made
obsolete, merged (old identifier kept as `alt_id`), replaced (`replaced_by`), split into several terms
(`consider`), moved to another parent, and added; relations change too, so the same direct annotation
propagates to a different set of ancestors. According to one web source I did not verify, GO stopped merging in 2022 and now obsoletes
with `replaced_by`; the 2023 GO paper counts about 2,000 terms added or removed in two years (card
`gocons2023_go2023`), and about 20 % of genes are no longer most similar to themselves after two years
(card `faria2013_go_over_time`). EC numbers are deleted and transferred in the same way.

What the library does:

1. **A snapshot stores matched pairs.** Each annotation set carries the identifier of the ontology
   release it belongs to (GOA files name it in their header; where they do not, the release closest
   before the file date). Loading annotations with another ontology release is an error, not a warning.
2. **Every derived object carries the ontology release**: label matrix, trained model (its output terms),
   score table, split, metric result. Two objects with different releases cannot be combined or scored
   against each other without step 3.
3. **Moving between releases is an explicit, recorded operation ("rebase"), never silent.** Rules, in
   order: same identifier and not obsolete → kept; `alt_id` → primary identifier; obsolete with exactly
   one `replaced_by` → replaced; obsolete with only `consider`, several replacements, or nothing →
   **not moved** (dropped and counted, or optionally lifted to the nearest surviving ancestor it had in
   the old release, marked as approximate). Propagation is always recomputed in the target release.
   Every rebase writes a report: terms and annotations kept, renamed, replaced, lifted, dropped. No rule
   guesses across a split of one term into several; that is exactly the case that cannot be moved
   forward automatically.
4. **A time split has two snapshots, so the recipe must name the release in which things are compared.**
   Three situations, each a named policy:
   - *Reproducing a paper*: use the single release the paper used for both dates (most papers evaluate
     old and new annotations in one ontology file). No rebase.
   - *New benchmark, evaluate in the newer release*: training labels and model outputs are rebased
     forward; terms that did not exist at the cutoff are reported as a separate group ("born after the
     cutoff"), because no model trained at the cutoff could have named them.
   - *New benchmark, evaluate in the older release*: new annotations are rebased backward (new terms
     lifted to the nearest ancestor that existed), which loses detail but needs no forward guessing.
5. **"Gained a new annotation" is decided after rebasing both dates into one release and propagating.**
   Otherwise a renamed or re-parented term looks like new knowledge and enters the test set although
   nothing was learned about the protein. (Our DeepGO++ ground truth had a bug of this family with
   annotation dates.)
6. **The same mechanism covers proteins**: accessions are merged, split and get new sequence versions;
   a protein is matched across snapshots by accession history and sequence checksum, and a changed
   sequence is treated as a different protein for the split (LAFA does the same: "sequence unchanged
   during the window").
7. **Models are not moved forward by default.** A model trained on release A predicts terms of release A;
   its scores can be rebased like annotations, but a term that was split cannot be recovered. The honest
   options are to score it in release A's vocabulary or to retrain; the library reports which was done.

Open and worth an experiment of its own once the foundation exists: how much published Fmax differences
change when the same predictions are scored in the ontology release of the paper, of the cutoff date and
of today. I found no paper that does this for function prediction.

## 3. How it is built

- **Python** for everything users touch: models in PyTorch, GPU optional throughout (training, embedding
  extraction, nearest-neighbour search); typed configuration files and a registry of parts (PyKEEN style,
  no heavy framework required to use one part alone).
- **Rust core** (bound to Python with PyO3, shipped as wheels) for what is slow or error-prone in Python:
  ontology graph, ancestor closure and propagation on sparse matrices; information content; annotation
  file parsing and two-snapshot differencing for time splits; all metrics with full threshold sweeps and
  bootstrap; identity-graph grouping and pruning for splits; score transfer from alignment hit tables.
- **External programs as pinned tools, never re-implemented**: MMseqs2, DIAMOND, Foldseek, InterProScan.
- **Storage**: Arrow/Parquet tables for proteins, annotations, splits and scores; one memory-mapped array
  per pooled embedding set; chunked shards for per-residue embeddings; every cache keyed by content hash
  of its inputs (model, layer, pooling, sequence), so embeddings are computed once and shared.
- **OWL axioms**: only the methods that reason with axioms (DeepGOZero, DeepGO-SE, box embeddings) need
  more than the OBO graph. Proposal: an optional add-on that calls OWL API + ELK through mOWL once per
  ontology release and writes the normalised axioms to a table; training and prediction never start a JVM.
  A pure-Rust route (horned-owl, whelk-rs) can replace it later if it gives the same normal forms on GO.
- **Scoring is re-implemented and tested against the official CAFA evaluator** on shared fixtures (the
  official one is GPL-3, which would otherwise fix the licence of the library).
- **Own repository**, GSPA uses it as a dependency. Code we already have moves in rather than being
  rewritten: the leak-free ground-truth builder and stacker of DeepGO++, the temporal and homology split
  scripts of the whole-genome CAFA benchmark, the two Fmax definitions of the GSPA benchmark.

Out of the first version: free-text generation (ProtNLM, protein chat models), agents, and pretraining of
new language or structure models; they are used as frozen encoders only.

## 4. Order of work and what "reproduced" means

A recipe counts as reproduced when it reaches the published number within a stated tolerance on the
published split, starting from pinned public data. Where a paper's data or code are not public the recipe
is marked "re-built, not comparable" and says why.

1. **Data and scoring foundation**: snapshot, ontology, labels, splits, metrics; equality tests against
   the official CAFA evaluator; naive and DIAMOND baselines on CAFA3 and on the DeepGOZero 50 % split.
2. **Sequence classics** (CPU or one small GPU): DeepGOPlus, an MLP on ESM-2 embeddings, embedding
   nearest-neighbour transfer (goPredSim), ProteInfer on random vs clustered split.
3. **Ontology-aware**: DeepGOZero and DeepGO-SE (axioms), one term-embedding method (TALE or PFresGO),
   one term-text method with unseen terms (ProtNote).
4. **Enzymes**: CLEAN on its New-392 and Price-149 sets, with the CARE benchmark splits.
5. **Structure**: DeepFRI and GearNet / ESM-GearNet on the DeepFRI lists, reported at every identity
   subset and with both metric families.
6. **Network, domains, combination**: DeepGraphGO, a NetGO-style ranked ensemble, a ProtBoost-style
   stacker, DeepGO++; scored the CAFA5 way.
7. **The cross table** the literature lacks: every reproduced method under every split and metric.

Steps 1–2 run on ws. Steps 3–6 need GPUs for embedding extraction and training, i.e. ORIX (with the
utilisation rule) or IBEX. Likely trouble: NetGO is closed-source, literature-based components need a
dated literature index, CLEAN's paper is paywalled (its code and data are public), and exact numbers of
older TensorFlow methods may only be reached approximately.

## 5. Points I chose and you may want to change

- Python + Rust core; JVM only as an optional add-on for axioms.
- Own repository and package, permissive licence (Apache-2.0 or BSD-3), name to be chosen.
- First version covers GO and EC; HPO, Pfam, KO come through the same ontology part later.
- Generation of free text is left out of the first version.
