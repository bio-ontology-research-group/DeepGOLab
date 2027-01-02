# What each recipe builds

The catalogue contains 92 runs backed by 65 YAML files. Different runs can use the same model with a different source of predictions. Inspect both with `deepgolab reproduce NAME --describe`. An entry with a training stage describes a capability. It does not certify that a new fit matches a paper.

## Training and inference

| Family | What the recipe controls | Inputs or limits |
|---|---|---|
| [DeepGO-SE](methods.md#deepgo-se) | ESM2 view, encoder, logical scorer, loss, training, selection and propagation | Ten new fits per GO branch, or six released models for comparison |
| [DeepGOZero](tutorial.md) | Domain encoder, EL embeddings, training and held-out vocabulary | The separate Table 8 recipe reads ROC curves and predictions |
| [DeepGOPlus](methods.md) | Sequence CNN, optimization, transfer predictor, mixing and evaluation | Historical ordering matters for the CAFA3 comparison |
| [TALE and TALE+](tale-pugo-recipes.md) | Transformer, ontology penalty, member training, DIAMOND mixing and no-hit rule | Filtered and original protocols have different training sets |
| [PU-GO](tale-pugo-recipes.md) | Feature view, network, loss arms, priors, optimizer, selection and propagation | Requires per-protein ESM2 vectors |
| [DeepGraphGO](deepgraphgo-protnote-recipes.md) | Network normalization, neighbor selection, graph encoder, seeds, loss and pooling | Requires interaction graph, domain annotations and optional homology hits |
| [ProtNote](deepgraphgo-protnote-recipes.md) | Protein and text projections, fusion, optimization and score aggregation | `protnote-fit` needs annotated FASTA files and text vectors. `protnote` reads five saved logit matrices |
| [DeepFRI](deepfri-recipes.md) | Contact maps, sequence source, graph and dense layers, masking, optimization and GearNet scoring | Original Keras runtime for training. Activation and padding controls have separate recipes |
| [DeepFRI 2](deepfri-recipes.md) | Sequence pooling, structure features, fusion gate, loss and model selection | Fusion requires two compatible branch fits. Structure needs distance matrices |
| [PFresGO](pfresgo-clean-recipes.md) | Input embeddings, attention layers, decoder, loss, validation and hierarchy | `pfresgo-fit` requires vectors for training and validation as well as test |
| [CLEAN](pfresgo-clean-recipes.md) | Featurizer, projection, sampling, loss, enzyme calling and evaluation | `clean-fit` needs unprojected training features. Released cluster vectors are already projected |

For PFresGO and CLEAN the unsuffixed recipes run inference with released models. The `-replay` catalogue entries score saved outputs. The `-fit` files explicitly select training and trained weights. A successful replay verifies neither the training data nor the optimizer.

The 24 [standard experiments](recipes.md) use the shared feature, predictor, combiner and metric registries. These include baseline, seed, identity cutoff and model comparisons. To introduce a new algorithm, register its implementation in a [trusted Python plugin](plugins.md) and select it by name in an experiment. The historical adapters have narrower schemas so a different encoder, split or loss is accepted only where the adapter implements it.

## Single-stage and archive adapters

The 15 [reference methods](reference-methods.md) use a [validated parameter mapping](reference-recipes.md). Their entry point is `run`. The [method recipes](../recipes/methods/) specify the choices for each algorithm. The benchmark supplies input file conventions, vocabulary and split. The code implements the actual equations. A recipe alone cannot recreate unavailable external features.

| Methods | What can change | Narrower check |
|---|---|---|
| Blast2GO, Wei2GO, InterPro2GO | Hit filters, evidence and domain transfer, hierarchy rules | Wei2GO tables integrate stored curves |
| GeneMANIA, FastSinkSource | Network weighting, normalization and diffusion | FastSinkSource paper check uses two similarity networks |
| Mashup, deepNF | Graph representation, embedding or autoencoder settings, support vector machine search | Yeast cross-validation uses prepared embeddings and tunes the classifier |
| GOLabeler, NetGO | Component predictors, ranking and interaction channels | The NetGO paper check measures only label frequency |
| GoPredSim, Domain-PFP | Vectors, neighbor selection, weighting and filtering | Archived splits and feature stores limit the comparison |
| DeepGO, DeepEC | Sequence representation, network architecture, optimization and thresholding | `deepgo-swiss` fits the journal architecture with fixed archive wiring. `deepgo-released` reads predictions. DeepEC has a demonstration set |
| DPFunc, HiFi-NN | Feature dimensions, network, learning and decision parameters | The paper checks cover 32 and 83 examples respectively |

The yeast network runs use `--aspect level1`, `level2` or `level3` for the three MIPS annotation levels. The `mips_split` seed and test fraction select the same holdout across the three methods. Only annotated genes enter that split. All 6,400 genes remain in the graph. The separate `-cv` runs follow the historical trial protocol on prepared inputs. `deepnf-yeast` uses the alternate autoencoder training parameters.

For a limited check, `editable_parameters` in the description lists the controls that the archive adapter consumes when it uses a subset of a method. The frequency, diffusion and curve checks have [separate small recipes](../recipes/checks/). To train on different data, use the full method or a [custom benchmark](benchmarks.md). Changing a threshold on a fixed archive does not produce a new training result.

See the [validation record](../reports/recipe-validation.md) for results measured during this change and [historical comparisons](../reports/library-status.md) for earlier work.
