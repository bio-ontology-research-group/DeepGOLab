# DeepFRI follow-up, 28 December 2026

## Status on 29 December, Riyadh

All three PDB-only DeepFRI 1 runs saved best and final weights. Each stopped after five epochs without improved validation loss. The last GPU job finished at 20:23 and the last CPU check at 20:25. [Scoring is complete](../reports/deepfri-pdb-retrained.json) for all three branches after restoring the correct graph activation. IBEX finished converting the SWISS-MODEL archive.

| Branch | Epochs run | Best epoch | Mean GPU use |
|---|---:|---:|---:|
| Molecular function | 39 | 34 | 83% |
| Biological process | 40 | 35 | 82% |
| Cellular component | 31 | 26 | 84% |

DeepFRI 2 training and validation inputs are complete. The original loader found both input types for all 132,667 IDs. The final check read examples of 16, 401 and 1,020 retained residues. Both structure fits completed 20 epochs on ORIX in 5 hours 41 minutes. The matching test and CAZy distance matrices are missing, so these models have no verified test scores. The single-branch sequence GPU trial and the concurrent trial failed the utilization requirement. The concurrent trial's only post-start reading was 1%.

DeepFRI 1 merged molecular function training finished in 43 minutes. Epoch 7 of 12 was selected. The [result](../reports/deepfri-merged-mf.json) is undefined under the original evaluator and 0.211 with ties grouped. A second ORIX fit trained the ReLU architecture recorded in the released weights. The first pilot dropped to 73%. With dedicated GPU dispatch threads and adaptive loading, the next pilot stayed at 78–83% on seven active readings. Training used the same 64-protein batch and stopping rule. The H100 averaged 80.6% utilization over 107 post-start samples. Validation selected epoch 10 of 15. The [ReLU result](../reports/deepfri-merged-relu-mf.json) was 0.542 against GearNet's 0.465.

### ORIX follow-up on 29 December

The second DeepFRI 1 run is 629117. The sequence-only DeepFRI 2 CPU jobs for cellular component are 629039, 629040 and 629041. Biological process uses 629042, 629043 and 629044. Each group stops after epochs 7, 14 and 20 to meet the CPU partition's three-hour limit. Only the last job should produce predictions. These runs use CPU autocast. Molecular function remains with the IBEX chain below. The [collector](../scripts/cluster/collect_fri.sh) scores completed ORIX fits on the workstation. Its first run verified access to the output directories. See the [training and checkpoint guide](../docs/methods.md#deepfri-2).

## GearNet

The [GearNet paper](https://arxiv.org/abs/2203.06125) identifies an official checkpoint. The [DeepFRI release](https://github.com/flatironinstitute/DeepFRI) supplies two sets of weights with different networks and vocabularies. Both give higher scores than GearNet at every reported identity cutoff when equal scores are treated as one threshold. This is a diagnostic comparison. The original TorchDrug evaluator is undefined on five of the six sets of predictions on CPU.

| At 95% identity | Paper | MultiGraphConv | GraphConv |
|---|---:|---:|---:|
| Molecular function | 0.465 | 0.55704 | 0.57684 |
| Biological process | 0.399 | 0.45022 | 0.44309 |
| Cellular component | 0.460 | 0.48574 | 0.48126 |

The [first archive](fri1-gearnet-controls.json) matches the GearNet label order. The [second archive](fri1-gearnet-graphconv.json) has 942, 3,442 and 555 outputs. We matched GO identifiers, giving zero to 11, 16 and 4 missing terms respectively and ignoring extra outputs. The alternative archive SHA-256 is `5eeb6de4962910b1e25efe963f6ae7fcad898bd5c519e2c387e171fc5993733c`. Neither switching archives nor applying the 0.1 cutoff and five decimal places of the CSV export resolves the discrepancy. See the [second set of controls](fri1-gearnet-graphconv-controls.json).

The [reader check](fri1_gear_controls.py) repeated the Biopython operations in the original loader. Of 3,415 files, 2,390 had a residue without a usable CA atom, including waters. Another 154 raised parsing errors and 371 failed sequence length or alphabet checks. Of 500 readable files, 480 matched our residue sequences and coordinates exactly. The remaining 20 differed. Dropping unreadable proteins would change the benchmark, so the main comparison retains every available chain. The missing structure is 5JM5-A. The original DeepFRI test list has 6BJ0-A where the GearNet test list has 6UIQ-A.

The [full-sequence control](fri1-gearnet-seqres.json) aligned observed residues to the original FASTA, marked unresolved residues and added the forward neighbor edges used by the original map builder. This approximates the original procedure on GearNet coordinates. For 6UIQ-A we retained the observed sequence. The sequences changed for 3,002 inputs, yet molecular function Fmax only fell from 0.55704 to 0.55452 against 0.465. This test used MultiGraphConv only.

We have no evidence identifying the exact preprocessing or saved outputs used by the GearNet authors. The parser incompatibility is real. Its contribution to their scores is unknown.

## DeepFRI 1 training

The [split audit](fri1-pdb-split.json) checks every released PDB training and validation label in all three branches. All match, with zero duplicate IDs and zero test IDs. The released files omit seven listed training and two validation examples. Training uses the supplied 29,895 and 3,321 records.

The [packer](fri1_pack.py) stores the original one-hot indices, binary labels and bit-packed CA contacts at the training cutoff of 10 Å inclusive. [Training](../scripts/fri1_train.py) uses the original DeepFRI class, frozen released LSTM and fresh graph and dense layers. MultiGraphConv uses three 512-unit layers, batch size 64, a maximum of 50 epochs and early stopping after five epochs without validation loss improvement. Seed 42 controls initialization and shuffling. We parallelize decoding and cache the decoded input. The original input order was nondeterministic.

A 240-step ORIX pilot validated the training path but sampled only 58% utilization. The revised trials cache binary contacts before shuffling. The molecular function trial completed all four epochs with GPU samples of 78%, 78%, 78% and 84%. Validation loss declined from 0.14064 to 0.09709. One saved checkpoint loaded into the CPU model with finite outputs. The subsequent full fits finished. See the [corrected evaluation](../reports/score-discrepancies.md#deepfri-1-graph-activation). The [CPU follow-up](../scripts/cluster/orix_fri1_followup.sbatch) checks four finite epochs, saved weights and at least two GPU measurements with no post-startup sample below 75% before releasing each full PDB-only job. Each full run starts from scratch. The 176,965,090,216 byte SWISS-MODEL archive has SHA-256 `ba75e241ada14a6b02c914503b8875258ba13b71eb7b05f377cf47a3d28e1295`. [Conversion](../scripts/cluster/ibex_fri1_prep.sbatch) produced 220 training shards and 25 validation shards. See the [overlap audit](../reports/score-discrepancies.md#deepfri-1-combined-split) before interpreting the merged run.

## DeepFRI 2 inputs

All 132,667 distinct proteins in the six [training and validation partitions](fri2-inputs.json) have sequence-verified AlphaFold v4 coordinates. The [IBEX extraction](fri2_foldseek.py) found 133,337 exact sequence matches in the local Foldseek database out of 138,579 FASTA entries. All 5,242 missing entries fall outside the six partitions. The [distance builder](fri2_distances.py) checked coordinate geometry and wrote full symmetric float32 CA distance matrices for the 132,667 required proteins. It also retains CA coordinates. The [ESM-2 builder](fri2_embed.py) writes the start and end tokens along with residue vectors. The trainer handles truncation, including the 10,844 sequences longer than 1,020 residues.

The original data loader found 1,863 test proteins and 2,208 CAZy proteins in the sequence stores. [Replaying the stored test vectors](fri2_store_check.py) gave the same three unweighted Fmax scores as the [earlier in-memory calculation](deepfri2-sequence.json). Only P12036 exceeded an absolute prediction difference of 0.0001. Its 1,020 residues fill the sequence limit, and the training loader includes the start token in the padded length. The largest probability difference was 0.0017.

The [public deposit](https://zenodo.org/records/25486510) lacks the test and CAZy structure files. Test sequences are labelled AF3. No v4 structures were substituted for those inputs. The structure and fusion comparisons need matching coordinates.

## Run locations

- ORIX project directory is `/mnt/data/u/hohndor/protfunc-finish-20261227`. PDB pilots 618875, 618876 and 618877 feed 618915, 618916 and 618917 for MF, CC and BP. The full training jobs were 619019, 619045 and 619072 respectively. Outputs go under `fri1/pdb-{mf,cc,bp}`.
- ORIX input stores are in `fri2/fridata` alongside `fri2/data/source_data/training`. Distance job 618852 completed. Training sequence job 618866 feeds the index job 618867 and loader validation 618897. The embedding command skips finished shards on restart. Use the same `fri2/needed/*_over_ca.fasta` input for a restart and indexing.
- IBEX staging is `/ibex/scratch/projects/c2014/protfunc/fri-20261228`. Job 58691664 retrieves the SWISS-MODEL data. Job 58692259 depends on that download and environment setup 58692258.

## Repeating the GearNet checks

Use the pinned DeepFRI checkout, the two original model directories, the GearNet ZIP and the TorchDrug revision documented in [the audit](DeepFRI.md). The inference commands require TensorFlow and legacy Keras. The scoring commands require the library, PyTorch and Biopython.

```sh
python benchmarks/fri1_gear_controls.py "$GEAR_ZIP" "$OUT/parsed.json"
python benchmarks/fri_gearnet.py "$DEEPFRI_REPO" "$DEEPFRI_MODELS" "$GEAR_ZIP" "$OUT/multi"
python benchmarks/fri_gearnet.py "$DEEPFRI_REPO" "$DEEPFRI_CPU_MODELS" "$GEAR_ZIP" "$OUT/graph" --align
python benchmarks/fri_gearnet.py "$DEEPFRI_REPO" "$DEEPFRI_MODELS" "$GEAR_ZIP" "$OUT/seqres" \
    --aspects mf --seqres "$DEEPFRI_REPO/preprocessing/data/nrPDB-GO_2019.06.18_test_sequences.fasta"
for variant in multi graph; do
    python benchmarks/score_fri1_controls.py "$OUT/parsed.json" "$OUT/$variant"
    python benchmarks/score_fri_gearnet.py "$OUT/$variant" --torchdrug "$TORCHDRUG"
done
python benchmarks/score_fri_gearnet.py "$OUT/seqres" --aspects mf --torchdrug "$TORCHDRUG"
```

To score a retrained model, pass the matching MultiGraphConv configuration and `--aspects "$BRANCH" --weights "$RUN/best.h5"` to the inference command. Keep the parameters and serialized architecture beside the weights. The scorer restores ELU for historical PDB-only checkpoints. Shape checks alone miss a change of activation. Keep each run in its own output directory. Test results are excluded from checkpoint selection.

## Handoff at 00:24 Riyadh on 29 December

The full jobs are independent of this session. They keep their predictions and checkpoints in the project directories above. The GPU log files are named `logs/gpu-<job>.csv`. The two full ORIX jobs each use one H100. Check the actual scheduler state before resubmitting.

| Experiment | Trial | Full run | Last observation |
|---|---|---|---|
| DeepFRI 1 merged MF | 621864 | 621940 | 5 epochs completed, validation loss 0.04050 |
| DeepFRI 2 structure MF and CC | 621809 | 621941 | Training with two fits sharing one GPU |
| DeepFRI 2 sequence MF, CC and BP | 622162 | Pending trial results | Single fit underutilized ORIX |
| DeepFRI 2 sequence MF on IBEX | 58699735 setup | 58699940 → 58699941 → 58699942 | Embedding queued, indexing and training depend on it |

The full-epoch merged trial took 222 seconds inside Keras and used 80–89% of the GPU on active samples. The paired structure trial ran 900 steps per model in 6 minutes 34 seconds including startup. Active samples were 81–100%. A single structure trial had dropped to 61%. During the full merged run one reading fell to 74% and recovered to 80% on the next sample. The individual sequence fit was far below 75%. Require a fresh utilization decision for the concurrent sequence trial. Avoid duplicating an IBEX fit if it starts.

The merged DeepFRI 1 run stops after five epochs without validation improvement or 50 epochs. At the pilot rate, 50 epochs would take about 3 hours 5 minutes. Structure training is scheduled for 20 epochs and saves at each epoch boundary. The trial rate suggests roughly 5–7 hours for the paired structure runs. Neither estimate includes queue time or retries.

### Score and preserve the runs

1. For merged DeepFRI 1, keep `fri1/merged-mf/{params.json,architecture.json,best.h5,history.csv}` together under a new output's `mf` directory. Use the merged recipe's predict and score stages with the input layout in the [guide](../docs/methods.md#deepfri-1). Use the validation-selected checkpoint. Compare against the corrected PDB-only score of 0.205199 on the same chains.
2. Structure checkpoints go to `fri2/branches/structure/{mf,cc}`. The paired run supplies inputs for fusion. There can be no verified structure or fusion test score without the matching AF3 and CAZy inputs. The production training union includes validation, so its loss cannot stand in for a test result.
3. Preserve IBEX sequence outputs under `runs/fri2/mf`. Move a copy of the complete directory, including model metadata, to `branches/sequence/mf` in the prepared scoring tree. Score the retrained sequence predictions without the released flag. Verify that the stage, term order and protein roster match. The release comparison uses 704 scored molecular function proteins.
