# Retraining results

Collected 28 December 2026 at 22:50 Riyadh

Only completed score files appear below. The [audit](reproduction-status.md) describes the methods and tolerances. See [why scores differ](score-discrepancies.md) for the interpretation.

## PU-GO compared with ordinary cross-entropy

Values are raw Fmax for PU-GO followed by its baseline. Only the ten-model averages are comparable with the published ensemble targets.

| Branch | First seed | Ten seeds | Targets matched |
|---|---:|---:|---:|
| Molecular function | [0.52065 / 0.52415](pugo-mf.json) | [0.52706 / 0.52859](pugo-mf-ensemble.json) | 1 of 2 |
| Biological process | [0.42955 / 0.43080](pugo-bp.json) | [0.43503 / 0.43570](pugo-bp-ensemble.json) | 1 of 2 |
| Cellular component | [0.71550 / 0.71842](pugo-cc.json) | [0.72076 / 0.72138](pugo-cc-ensemble.json) | 1 of 2 |

## Validation averaging

Both rules use the same training trajectory. The match count uses batch averaging. DeepGO-SE here refers to the InterPro preprint baseline. See the [journal comparison](deepgose-versions.json), the [input loader check](deepgose-archive.json) and the separate [released ensemble replay](deepgose-ensemble.json).

| Method and branch | Batch epoch | Protein epoch | Targets matched |
|---|---:|---:|---:|
| [DeepGOZero molecular function](zero-mf.json) | 92 | 92 | 4 of 8 |
| [DeepGOZero biological process](zero-bp.json) | 19 | 19 | 1 of 10 |
| [DeepGOZero cellular component](zero-cc.json) | 16 | 16 | 3 of 7 |
| [DeepGOZero zero-shot molecular function](held-mf.json) | 95 | 95 | 1 of 5 |
| [DeepGOZero zero-shot biological process](held-bp.json) | 19 | 19 | 1 of 7 |
| [DeepGOZero zero-shot cellular component](held-cc.json) | 16 | 16 | 1 of 4 |
| [DeepGO-SE molecular function](se-mf.json) | 1 | 1 | 2 of 3 |
| [DeepGO-SE biological process](se-bp.json) | 1 | 1 | 0 of 3 |
| [DeepGO-SE cellular component](se-cc.json) | 1 | 1 | 2 of 3 |

## TALE models

Individual Fmax measurements use the same test rows. The paper reports ensemble results only.

| Branch and member | Released | Original retraining | Revised retraining |
|---|---:|---:|---:|
| Molecular function 1 | 0.51694 | 0.49389 | [0.50984](filtered-mf-1.json) |
| Molecular function 2 | 0.50406 | 0.50350 | [0.50064](filtered-mf-2.json) |
| Molecular function 3 | 0.52318 | 0.50806 | [0.51267](filtered-mf-3.json) |
| Cellular component 1 | 0.64453 | 0.63167 | [0.63261](filtered-cc-1.json) |
| Cellular component 2 | 0.64587 | 0.62921 | [0.63094](filtered-cc-2.json) |
| Cellular component 3 | 0.63598 | 0.63213 | [0.62535](filtered-cc-3.json) |

## TALE ensembles

Counts include Fmax and precision–recall area. The two TALE+ columns differ only on proteins without similarity hits.

| Training and branch | TALE | TALE+ equation | TALE+ script |
|---|---:|---:|---:|
| Original molecular function | [0 of 2](retrained-equation-606236.json) | [1 of 2](retrained-equation-606236.json) | [0 of 2](retrained-script-606236.json) |
| Original biological process | [1 of 2](retrained-equation-606236.json) | [0 of 2](retrained-equation-606236.json) | [0 of 2](retrained-script-606236.json) |
| Original cellular component | [0 of 2](retrained-equation-606236.json) | [1 of 2](retrained-equation-606236.json) | [0 of 2](retrained-script-606236.json) |
| Revised molecular function | [0 of 2](filtered-mf-equation.json) | [2 of 2](filtered-mf-equation.json) | [0 of 2](filtered-mf-script.json) |
| Revised cellular component | [0 of 2](filtered-cc-equation.json) | [0 of 2](filtered-cc-equation.json) | [0 of 2](filtered-cc-script.json) |
