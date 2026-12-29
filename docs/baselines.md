# The baseline catalogue

Papers do not agree on what "the BLAST baseline" or "Naive" is.  Two methods that both say "we
compared against BLAST" can differ by 0.1 Fmax, because one takes the highest local identity over
all hits, one the labels of the single best hit, one a bit-score-weighted vote, and because the
e-value cut-off, the duplicate handling and the answer for a query without a hit all differ.  This
file is the list of every *distinct* definition that the method cards in
`/mnt/data2/leechuck/gspa/literature/pfp_library_2026_12/cards` (428 cards) and their paper texts
contain, each as a named, parameterised predictor of this library.

**Two papers' baselines are the same row only if the score formula *and* the filters are the same.**
Where they differ by a parameter only, they are two rows of the same table and one predictor class,
not two classes.

## How to read a row

| column | meaning |
|---|---|
| name + parameters | what to write in a recipe (`deepgolab list predictors`) |
| formula | the score of one (query, term) pair, in one line |
| papers | card keys of the papers that use this definition, with the sentence that defines it |
| view | the `ProteinSet` view the predictor reads |
| status | `implemented`; `implemented, needs data not on disk`; `not implementable from the public information`, with the reason |

A predictor returns scores in [0, 1] (the library contract).  Definitions whose published score is
unbounded (a raw bit-score, a summed `-log10 E`) are divided by the largest weight of the prediction
call (`rescale: global_max`).  This is a monotone rescaling by one constant, so it changes no
ranking of any (protein, term) pair and no precision-recall point; only the *threshold* at which a
point is reached moves.  Every such row says so.

Running them: `recipes/baselines/*.yaml`, results in `docs/reproductions/baselines.md`.

**What the hit tables on disk actually carry.**  A row whose view is `hits:* with evalue` or
`hits:* with pident` can only run on a dataset whose hit table has that column.  Today:
`cafa3_deepgoplus` has `query`, `target`, `bitscore` and a `pident` column that is entirely null
(it ships the authors' published `test_diamond.res`); `deepgozero_swissprot` has `query`, `target`,
`bitscore`, `pident` but no `evalue`; only `deepfri_go` carries all twelve columns.  Both
`HitTransfer` and the older `AlignmentTransfer` now raise a message naming the missing column
instead of passing a `NaN` to the transfer kernel.

---

## 1. Naive / prior / frequency

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `naive` | `S(f) = N_f / N_train` | `radivojac2013_cafa1`: "the prior probability of each term in the database of experimentally annotated proteins as the prediction score ... If a term 'protein binding' occurs with relative frequency 0.25, each target protein was associated with score 0.25" (Baseline methods). `jiang2016_cafa2`: "The Naive method simply predicts the frequency of a term being annotated in a database". `zhou2019_cafa3`: "The Naive method assigns the term frequency as the prediction score for any protein" (line 301). `you2018_golabeler` Sec. 3.3.1 and `you2019_netgo` Sec. 3.3.1: `S(G_i, P_j) = N_{G_i}/N`. `cao2021_tale` Sec. 2.3.1: "p(i) = N_i/N_train". `kulmanov2020_deepgoplus` Eq. (1). | – | implemented |
| `naive_deepgo` (`exclude_roots=true`) | `S(f) = N_f / max_g N_g` over the non-root terms of the aspect | `kulmanov2020_deepgoplus_code` `evaluate_naive.py`; the paper writes Eq. (1) but the script normalises by the most frequent term. The published Table 2 matches the script, not the equation (`docs/reproductions.md`). | – | implemented |
| `naive` (counts) | `S(f) = N_f` | `sanderson2023_proteinfer`: "a naive control, where the number of proteins annotated with a specific term in the training set plays this role". A strictly monotone transform of `naive`: the same precision-recall curve, so **not a separate row** – use `naive`. | – | implemented (same predictor) |
| `naive` on an aspect-restricted label matrix | as above, per namespace | `gligorijevic2021_deepfri`, `lin2025_gobeacon` ("a Naive (label frequency) method"), `boadu2024_transfew` ("Naive prediction based on GO term frequency"). The difference from CAFA's is which labels are counted, which is a recipe option (`labels:`), not a predictor. | – | implemented (recipe option) |

## 2. Sequence-alignment transfer

All of these read a `hits:<tool>` view: a `HitTable` of the queries against the **training**
proteins.  The tool (BLAST+, DIAMOND, MMseqs2) is a property of the view, not of the predictor;
`python/deepgolab/tools/{blast,diamond,mmseqs}.py` build them, and `docs/reproductions/baselines.md`
records where the choice of tool changes a number.

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `blast_knn` (= `cafa_blast`) | `S(q,f) = max_{s: f in T_s} pident(q,s)/100`, no e-value filter | `radivojac2013_cafa1`: "The score for a particular term was calculated as the maximum sequence identity between the target protein and any protein experimentally annotated with that term ... If a term was hit with multiple sequence identity scores, the highest one was retained." `jiang2016_cafa2`: "A term will be predicted as the highest local alignment sequence identity among all BLAST hits annotated with the term." `zhou2019_cafa3` line 304: the same sentence. Used unchanged by `gligorijevic2021_deepfri` ("BLAST baseline (grey) used in the CAFA1, CAFA2 & CAFA3 function blind challenges"), `pan2023_pfresgo`, `lin2025_gobeacon`, `char2025_protnote`. | `hits:*` with `pident` | implemented |
| `identity_transfer` (`min_identity=t`) | `blast_knn` restricted to hits with `pident >= t` | `jiang2016_cafa2`: "the best local sequence identity cutoff for transferring experimental annotations from sequence hits occurs around 0.5 for all three GO ontologies and just under (0.35) for HPO, if Fmax is used". `radivojac2013_cafa1` / `jiang2016_cafa2` also split the benchmark at 60 % identity ("A target was considered easy if it had a 60% or higher sequence identity"), which is a split, not a predictor. | `hits:*` with `pident` | implemented |
| `diamond_score` | `S(q,f) = sum_{s in H, f in T_s} bitscore(q,s) / sum_{s in H} bitscore(q,s)`, `H` = e-value <= 1e-3 | `kulmanov2020_deepgoplus` Eq. (3) "DiamondScore". `cao2021_tale` Eq. (7) "DIAMONDScore": "S(q) denotes the set of training sequences that are similar to the query sequence under an E-value cutoff of 0.001". `zhu2022_atgo` and `yuan2022_sprofgo` use the same definition. | `hits:*` | implemented |
| `golabeler_knn` (BLAST-KNN) | identical formula, hits from NCBI `blastp` | `you2018_golabeler` Sec. 3.3.2: "S(G_i,P_j) = sum_{p in H_j} I(G_i,p) B(P_j,p) / sum_{p in H_j} B(P_j,p)" with "a certain cut-off value (set at e-value of 0.001)". `you2019_netgo`, `yao2021_netgo2`, `wang2023_netgo3`, `you2021_deepgraphgo` Eq. (5), `yuan2022_sprofgo` Eq. (4), `boadu2024_transfew` repeat it verbatim. **Same formula as `diamond_score`**; the only difference is BLAST instead of DIAMOND, i.e. the view. Kept as a separate registry name because every NetGO-family table calls it BLAST-KNN. | `hits:blastp` | implemented |
| `diamond_blast` | `S(q,f) = max_{s: f in T_s} bitscore / max_{s in H} bitscore` | `kulmanov2020_deepgoplus` Eq. (2) "DiamondBLAST". | `hits:*` | implemented |
| `max_bitscore` (`rescale=global_max`, `max_evalue=1e-3`) | `S(q,f) = max_{p in H} I(f,p) B(q,p)` (unnormalised in the paper) | `you2018_golabeler` Sec. 3.5.4 "BLAST": "S(G_i,P_j) = max_{p in H_j} I(G_i,p) · B(P_j,p)", "again set at e-value of 0.001". The paper leaves the score unbounded; here it is divided by the largest bit-score of the call. | `hits:*` | implemented |
| `top_hit` (`top_k=1`, `top_k_by=bitscore`, score 1) | all terms of the single best-scoring training hit, score 1 | `kulmanov2018_deepgo` Sec. 2.8: "we use BLAST to find the most similar sequence in a database of experimentally annotated proteins for a query sequence and assign all its annotations to the query sequence ... we use the BLASTP program to obtain the protein with the highest alignment score from our training set and assign all its functional terms". | `hits:*` | implemented |
| `top_hit_bitscore` (`top_k=1`, weight `bitscore`, `rescale=global_max`) | labels of the closest training sequence, confidence = its bit-score | `sanderson2023_proteinfer`: "BLASTp is used to identify the closest sequence to a query sequence in the train set. Labels are then imputed ... We produced a precision–recall curve by using the bit-score of the closest sequence as a measure of confidence, varying the cutoff". | `hits:*` | implemented |
| `top_hit` with EC labels | top BLASTp hit's EC number | `yu2023_clean`: "better accuracy, reliability, and sensitivity compared with the state-of-the-art tool BLASTp" (abstract). The CLEAN text in this library is the abstract only; the top-hit transfer is the definition its code uses, so the row is the `top_hit` parameterisation on an EC term space. | `hits:*` | implemented, definition taken from the abstract only |
| `top_hit_bitscore` (`max_evalue=1e-5`, `top_k=1`) | top BLASTp hit, `-evalue 1e-5 -max_target_seqs 5` | `sathyamoorthy2026_plmvsblast` Sec. 2.5: "Baseline 1 (fair train-only, 90K): BLASTp against the training split ... Both used -evalue 1e-5 -max_target_seqs 5. Proteins with no BLAST hit were counted as incorrect." | `hits:*` | implemented |
| `gotcha_iscore` | `R(s) = max(-log10 E(s), 0)`; `I(f) = sum_{s: f in T_s} R(s) / sum_{s} R(s)` over root-propagated labels | `martin2004_gotcha` Methods: "The set of GO terms and all ancestral terms (the nodeset) are assigned a score R = max { -log10(E), 0 } ... R-scores for all pairwise matches which contain annotation to that node are summed and normalised to the total R-score for the root node of that ontology ... This normalisation gives an internal relative score (the I-score)". Cited as a baseline by `zhu2022_atgo`, `zhao2021_panda2`. | `hits:*` with `evalue` | implemented (the I-score; the C-score and the P-score table are not, see §8) |
| `topblast` (`top_k=1`, weight `neglog_evalue`) | node set of the top annotated hit, scored by that hit's e-value | `martin2004_gotcha`: "Function assignments for the nodeset corresponding to the top annotated BLAST match (TOPBLAST) for each genomic dataset were transferred to the query sequence with a score corresponding to the E-value for that hit." | `hits:*` with `evalue` | implemented |
| `argot_weight` (`max_evalue=1.0`) | `W(v,i) = sum_{j in Hits(v,i)} -log10(E_j)`, normalised by the root's weight (their InC) | `reijnders2022_wei2go` Eqs. (1) and (3): "a GO term i is given a weight W(v,i) by taking the sum of the -log10 e-value E of all UniProtKB and Pfam sequence similarity hits j associated with this GO term, where e-values above 1 are filtered out"; "InC(v,i) = W(v,i)/W(root)". | `hits:*` with `evalue` | implemented up to InC; the full Argot/Wei2GO Total Score needs the GS and IC terms, see §8 |
| `knn_vote_uniform` (`top_k=10`) | `S(q,f) = |{s in kNN: f in T_s}| / k` | The plain k-nearest-neighbour vote that `you2018_golabeler` Sec. 3.3.2 contrasts with the bit-score version ("using the similarity score (bit-score) between similar proteins and the query slightly improves the performance of just using the sequence identity") and that `littmann2021_gopredsim` uses in embedding space. `k` is a parameter; no paper in the library fixes it for sequence hits. | `hits:*` | implemented |
| `knn_vote_identity` | `sum I(f,s) pident(q,s) / sum pident(q,s)` | The identity-weighted variant the sentence above refers to; the CAFA2 analysis of identity cut-offs (`jiang2016_cafa2`) is on the same quantity. No paper gives it as its main baseline. | `hits:*` with `pident` | implemented |
| `hit_transfer(..., fallback=prior)` | any row above, with the training term frequency for queries without a hit | Every paper that reports **coverage 1.00** for an alignment baseline does this implicitly; `yao2021_netgo2` Table 1 reports BLAST-KNN coverage 0.91/0.88/0.81, i.e. *without* a fallback, while its ensemble has 1.00. `sathyamoorthy2026_plmvsblast` instead counts a query without a hit as wrong. | `hits:*` | implemented |
| PSI-BLAST transfer | profiles built on `nr` (`-j 3 -h 0.0001`), searched against the experimental database, hits ranked by e-value | `radivojac2013_cafa1`: "we also tested PSI-BLAST, in which the profiles were created using the most recent 'nr' database and −j 3 −h 0.0001 parameters. These profiles were then searched against a database of experimentally annotated proteins with E-values used to rank the hits." | `hits:psiblast` | **implemented, needs data not on disk**: `tools.blast.psiblast` iterates on the target database instead of `nr` (24 GB, far outside the data budget); the score itself is `gotcha_iscore` / `topblast` on the resulting table. The deviation is recorded in the wrapper's docstring. |
| `phmmer` / `jackhmmer` profile transfer | any of the e-value or bit-score rows above on a HMMER hit table | `sanderson2023_proteinfer`: "a crucial refinement of signature-based approaches was the development of profile hidden Markov models ... These models collapse an alignment of related protein sequences into a model that provides likelihood scores for new sequences". No paper of the library defines a *protein-centric* GO transfer from `phmmer` with a score formula of its own; the families that do (FunFams, Pfam) are §4. | `hits:phmmer` | implemented (tool wrapper + transfer); `pident` is null in a HMMER table, so the identity rows cannot use it |
| MMseqs2 transfer | any row above on an MMseqs2 table | `sathyamoorthy2026_plmvsblast`: "MMseqs2-based searches were performed against the 90K training database to compute BLAST-equivalent accuracy". | `hits:mmseqs` | implemented (wrapper already in the library) |
| eggNOG-mapper orthology transfer | GO terms of the fine-grained orthologous group of the best seed ortholog | `cantalapiedra2021_eggnog_mapper`: "Inference of gene function via fine-grained orthology, rather than by mere homology detection, is generally considered the most reliable approach for transferring functional information"; the taxonomic scope "can be adjusted from automatic mode ... to lineage specific scopes". | – | **not implementable from the public information** as a formula: the score is membership in a precomputed OG, not a function of the hit table, and the eggNOG database (> 40 GB) is outside the data budget. |

## 3. Structure-alignment transfer

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `top_hit` / `blast_knn` / `diamond_score` on `hits:foldseek` | the same formulas with a structural alignment | `vankempen2024_foldseek`: "Detecting similarity between protein structures by three-dimensional (3D) superposition offers higher sensitivity for identifying homologous proteins"; Foldseek reports bit-score, e-value and `fident`, so every sequence row above applies unchanged. `lin2025_gobeacon` and `yuan2024_gpsfun` use Foldseek best-hit transfer as a baseline. | `hits:foldseek` | **implemented, needs data not on disk**: the wrapper and the parser are implemented and tested, but no dataset of this library carries structures (the DeepFRI builder keeps PDB chain *ids* only), and AlphaFold DB is far above the 2 GB budget. |
| `top_hit` on `hits:foldseek` with `top_k_by=tmscore` | best hit by TM-score of the alignment | `zhang2005_tmalign` defines TM-score; `zhang2017_cofactor` uses TM-align templates: "the query structure is compared to a non-redundant set of known proteins in the BioLiP library through two sets of local and global structural alignments based on the TM-align algorithm". `holm2022_dali` is the Dali equivalent. | `hits:foldseek` with `tmscore` | implemented (`foldseek.search(alntmscore=True)`, `top_k_by="tmscore"`); needs structures |
| COFACTOR GO confidence | a weighted average over structure, sequence and PPI pipelines, Eqs. (5)-(7) | `zhang2017_cofactor`: "The final weighted average confidence score of the sequence-based pipeline is calculated as (5) ..." | structure + hits + network | **not implementable from the public information**: the text of Eqs. (5)-(7) in this library is LaTeX-stripped to the point where the terms cannot be read; the weights are fitted on a benchmark that is not published with the paper. |

## 4. Domain / signature mapping

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `mapping_transfer(mapping=<interpro2go file>)` | the union of the curated GO terms of a protein's signatures, score 1 | `burge2012_interpro2go`: "curators annotate an InterPro entry, and not to the individual sequence"; "GO terms assigned to InterPro entries must apply to the majority of proteins in the entry". The mapping file itself is the definition. Used as a baseline by `ibtehaz2023_domainpfp`, `reijnders2022_wei2go` (pfam2go), `tang2019_treegrafter`. | `domains` | **implemented, needs data not on disk**: the reader (`read_mapping`) and the predictor are implemented and unit-tested; the `interpro2go` file (~1 MB) is not in any snapshot lockfile of this branch, and adding one is a change in `snapshots/`, which this work package may not edit (see `reports/baselines.md`). |
| `mapping_transfer(mapping=learned, combine=max)` | `p(f | d) = |train proteins with d and f| / |train proteins with d|`, maximum over the protein's signatures | `das2015_funfams`: "The GO term annotations of that FunFam are then transferred to the query sequence in a probabilistic manner which is calculated as the annotation frequency of a particular GO term among the seed sequences of the FunFam". FunFams is a baseline in `zhu2022_atgo`, `pan2023_pfresgo`, `boadu2024_transfew`. | `domains` | implemented; the *FunFam* families themselves need the CATH-Gene3D HMM library (not on disk), so the row runs on the InterPro membership the DeepGOZero data ships |
| `mapping_transfer(..., combine=noisy_or)` | `1 - prod_d (1 - p(f|d))` | The independent-evidence combination; `ibtehaz2023_domainpfp` combines domain-level probabilities, `chitale2009_esg` combines over multiple search rounds. No paper of the library states exactly this formula, so it is marked as a deepgolab variant. | `domains` | implemented (deepgolab variant, not a published baseline) |
| `vector_knn(view=domains)` | cosine-similarity k-NN vote in the binary signature space | the non-regression half of `makrodimitris2019_goat`'s MS-kNN baseline ("the sequence-based part of MS-kNN"). The MS-kNN formula itself is in that paper's Supplementary Material SM1, not in the text. | `domains` | implemented (the k-NN; MS-kNN's exact weighting is §8) |
| FunFHMMer / CATH FunFams | HMM scan against the FunFam library with a model-specific inclusion threshold, then the frequency transfer above | `das2015_funfams`: "A model-specific inclusion threshold score is then determined for each family model by choosing the lowest HMM bit score obtained by scanning all the [seed sequences]"; "Uncharacterized protein sequences are scanned against a library of HMMs of CATH superfamilies". | – | **implemented, needs data not on disk**: `tools.hmmer` can run the scan, but the FunFam HMM library is not downloadable within the budget of this work package. |

## 5. Network baselines

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `neighbour_voting` (Net-KNN) | `S(q,f) = sum_{v in N(q)} I(f,v) w(q,v) / sum_{v in N(q)} w(q,v)` | `you2019_netgo` Eq. (1) and Fig. 2; "The basic idea of Net-KNN is similar to that of BLAST-KNN, where the sequence similarity (bitscore by BLAST) in BLAST-KNN, and in Net-KNN is replaced by the association score (edge weight) in the network." `yuan2022_sprofgo` Eq. (5) repeats it. Combined networks: "w(PV_i,PV_j) = 1 - prod_l (1 - w^(l)(PV_i,PV_j))". | `network` | implemented, **needs data not on disk**: STRING (> 2 GB) is not downloaded; the predictor is unit-tested on a seven-node toy graph |
| Net-KNN fallback rules | `STRI` / `HOMO` / `NOHO` | `you2019_netgo`: "1) STRI: If P_j appears in STRING ... 2) HOMO: Net-KNN searches the most homologous protein in STRING to P_j by BLAST with cutoff E-value of 0.001 and uses this protein as PV_j ... 3) NOHO: Net-KNN returns zero if no homologous proteins are found." | `network` + `hits:*` | **not implemented**: the HOMO step needs a BLAST search against the STRING proteome, i.e. the data above. A query that is not a node scores 0 (the NOHO case), which is what the predictor does. |
| `label_propagation` (`alpha`, `n_iter`) | `F <- (1-a) Y + a S F`, `S = D^-1/2 W D^-1/2` | `yuan2022_sprofgo`: "we diffuse annotations over a homology network built solely on sequence similarities, instead of PPI networks in STRING; we incorporate the ground truth annotations from the training set rather than only use test proteins"; cost function Eq. (7) is the local-and-global-consistency objective of Zhou et al. | `network` | implemented; with `Graph.from_hits` the homology network is built from a DIAMOND table, so **this row needs no extra data** |
| `label_propagation(jaccard=true)` | the same with the weighted-Jaccard community matrix, `J_ij = sum_k min(Q_ik,Q_jk) / sum_k max(Q_ik,Q_jk)` | `yuan2022_sprofgo` Eq. (6). | `network` | implemented; O(edges × degree), used on small graphs only |
| GeneMANIA label propagation | Gaussian-field propagation with fitted network weights | `warde-farley2010_genemania`: "The constructed composite network is a weighted sum of individual data sources ... The network weights are non-negative, sum to 100% and reflect the relevance of each data source". | `network` | **not implementable from the public information**: the propagation formula and the weight fitting are in Mostafavi et al. 2008, which is not in this library; the family is covered by `label_propagation`. |
| Neighbour-degree / multifunctionality controls | rank genes by node degree, or by their number of GO terms, ignoring the partner identity | `gillis2011_multifunctional`: the "multifunctionality ranking" and "node-degree-only ranking (no partner identity)" controls; the point of the paper is that these reach high AUROC without any real guilt-by-association. | `network` | **not implemented**: these are *evaluation* controls (one global ranking of proteins, not a protein × term score matrix); `naive` is the protein-centric analogue. |

## 6. Embedding nearest neighbour

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `embedding_knn` (goPredSim, `k=1`, Euclidean, ties included) | `RI(f) = (1/k) sum_{i: f in T_{n_i}} 0.5/(0.5 + d(q,n_i))` | `littmann2021_gopredsim`, Methods Eqs. (4) and (5); "To avoid overprediction and given that k hardly affected Fmax, we chose k=1". | `embedding:<id>` | implemented (already in the library) |
| `embedding_knn(weighting=uniform|similarity|max)` | vote fraction / similarity-weighted / maximum | deepgolab variants of the above; `heinzinger2022_prottucker` uses the plain nearest neighbour in a learned space ("ProtTucker"), `villegas2021_embeddings` the plain embedding distance. | `embedding:<id>` | implemented |
| `vector_knn(view=embedding:<id>)` | cosine k-NN vote | the cosine variant used when the space is not Euclidean-calibrated. | `embedding:<id>` | implemented |

## 7. Simple learned baselines on fixed features

These are the only rows that train.  On Swiss-Prot scale they are a cluster job, not a workstation
job; see `reports/baselines.md`.

| name + parameters | formula | papers (quoted definition) | view | status |
|---|---|---|---|---|
| `linear_probe(view=domains)` (LR-InterPro) | one logistic regression per GO term on the binary InterPro vector | `you2019_netgo` Sec. 3.3: "LR-InterPro: we run InterProScan to get 33,879 binary features that represent the occurrence of a large number of motifs, protein families and domains in InterPro". `yuan2022_sprofgo` Supplementary Note 3: "This vector is used as an instance to train a logistic regression (LR) classifier for each GO term." Reported as a baseline in `yao2021_netgo2` Table 1, `you2021_deepgraphgo` Table 2, `yuan2022_sprofgo`. | `domains` | implemented; **not run on real data on this workstation** (training), see `reports/baselines.md` |
| `linear_probe(view=kmer:3)` (LR-3mer) | one logistic regression per GO term on the 8,000 trigram frequencies | `you2019_netgo` Sec. 3.3: "LR-3mer: we count the frequency of amino acid trigram (3mer) in each protein resulting in 8,000(= 20^3) features". | `kmer:3` | implemented, **needs a view no dataset exposes**: `deepgolab.predictors.linear.KmerCounts` builds the feature matrix from a sequence view and is unit-tested, but a recipe cannot name it until a dataset builder registers a k-mer view (`reports/baselines.md` lists the change). |
| `linear_probe(view=embedding:<id>)` | logistic regression on a frozen PLM embedding | the standard "linear probe" control of `bikias2025_plmfit`, `villegas2021_embeddings`; `yuan2022_sprofgo`'s SPROF-GO_base is the MLP version ("the baseline method that employs ProtTrans and MLP with mean pooling"). | `embedding:<id>` | implemented; training, so cluster only |
| LR-ProFET | logistic regression on the 1,170 ProFET features | `you2018_golabeler`, `you2019_netgo` Sec. 3.3: "LR-ProFET: ProFET has been used in various function prediction task, which consists of 1170 features including elementary biophysical properties and local potential features". | – | **not implementable from the public information**: ProFET's feature list is a separate package, not defined in the paper text. |
| LR-Text / Seq-RNN | logistic regression on TF-IDF + Doc2Vec of the protein's PubMed abstracts / a BiLSTM over the sequence | `yao2021_netgo2`: "we first obtain the corresponding text data from PubMed ... we then combine its sparse TF-IDF representation and dense semantic representation generated by Doc2Vec". | `text` | **not implemented**: needs a text view and a PubMed download; out of scope for a training-free baseline catalogue. |

## 8. Definitions that are named as baselines but cannot be rebuilt here

| baseline | papers | why not |
|---|---|---|
| ATGO's SAGP ("sequence alignment-based GO predictor") | `zhu2022_atgo`: "we implemented three GO prediction methods from different biology views as baselines, including a sequence alignment-based GO prediction method (SAGP, see S1 Text)"; "SAGP is different from the BLAST baseline method used in CAFA ... the former deduces consensus functional patterns from multiple homology templates (see Eq S1 in S1 Text)" | Eq. S1 is in the supplementary text, which is not part of the PDF in this library. The family (multi-template consensus) is `diamond_score` / `gotcha_iscore`. |
| ATGO's PPIGP and NGP | same paper, S2/S3 Text | same reason |
| Argot2 / Wei2GO Total Score | `reijnders2022_wei2go` Eq. (7): `TS(v,i) = IC(i) · InC(v,i)/GS(v,i) · W(v,i)` | `W` and `InC` are implemented (`argot_weight`); `GS` needs Lin semantic similarity over the ontology with a 0.7 cut-off, and `IC` the term frequency of the whole GOA database. Both are ontology services this work package does not own; implementing them here would duplicate `deepgolab.ontology`. Listed as a change to request in `reports/baselines.md`. |
| GOtcha C-score and P-score table | `martin2004_gotcha`: "A confidence measure is calculated as loge of the root node score (the C-score)"; the P-score needs "A background set of 518226 annotated sequences" searched against seven genome datasets | The I-score is implemented; the P-score calibration needs the seven genome databases of 2004. |
| Blast2GO | `conesa2005_blast2go` | an annotation *pipeline* with an interactive evidence-code and annotation-rule stage, not a score formula. |
| INGA, FFPred, GoFDR, ESG, PANDA | `zhao2021_panda2`, `chitale2009_esg`, `you2018_golabeler` (GoFDR) | published methods with their own training or their own services; they are competing methods in the cards, not training-free baselines. |
| MS-kNN | `makrodimitris2019_goat`, `jiang2016_cafa2` | the weighting is in that paper's Supplementary SM1 (not in the library); `vector_knn` is the same family. |
| CAFA5 / LAFA leaderboard baselines | `kaluza2026_cafa5`, `lafa2026` | "other CAFA5 teams" / "CAFA5 competitors" are ensembles of submissions, not definitions. |

## 9. External binaries

`deepgolab.tools.require` looks on `PATH` and then under `$PROTFUNC_DATA/tools/<package>/bin`.
Nothing is installed system-wide.  On this machine:

```
diamond   2.1.11                     (PATH)
mmseqs    15-6f452+ds-2+b3           (PATH)
blastp    2.17.0+                    $PROTFUNC_DATA/tools/ncbi-blast-2.17.0+/bin
psiblast  2.17.0+                    (same)
phmmer    3.4                        $PROTFUNC_DATA/tools/hmmer/bin
jackhmmer 3.4                        (same)
foldseek  3e12287c662f91caa07313f83f6731b7ced430   $PROTFUNC_DATA/tools/foldseek/bin
```

To reproduce the installation (769 MB in total):

```
TOOLS=$PROTFUNC_DATA/tools; mkdir -p $TOOLS
curl -sSLO https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/ncbi-blast-2.17.0+-x64-linux.tar.gz
curl -sSLO https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz
curl -sSLO http://eddylab.org/software/hmmer/hmmer-3.4.tar.gz
tar xzf ncbi-blast-*.tar.gz -C $TOOLS ; tar xzf foldseek-linux-avx2.tar.gz -C $TOOLS
tar xzf hmmer-3.4.tar.gz && cd hmmer-3.4 && ./configure --prefix=$TOOLS/hmmer && make -j8 && make install
```

Every wrapper records the tool name, its version and the full command line in `HitTable.meta`, so a
hit table says which binary produced it.
