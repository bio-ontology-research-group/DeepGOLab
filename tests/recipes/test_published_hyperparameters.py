"""The committed recipes must carry the hyper-parameters of the authors' training scripts.

These are plain regression tests on the YAML: every value below is quoted from the source file of
the method, with the line it comes from.  They exist because the first version of the DeepGOZero
MLP recipe silently used `dropout: 0.1` and no learning-rate schedule and missed all nine published
numbers; a wrong constant in a recipe is invisible until a reproduction fails, and a reproduction
takes hours on a cluster.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from deepgolab.recipe import Recipe

RECIPES = Path(__file__).resolve().parents[2] / "recipes"


def predictor(recipe: str, pid: str):
    r = Recipe.load(RECIPES / recipe)
    return next(p for p in r.predictors if p.id == pid), r


def test_deepgozero_mlp_matches_deepgopro_py():
    """work/deepgozero/deepgopro.py (`DGPROModel`, `main`, `MLPBlock`).

    * `MLPBlock(in, out, bias=True, layer_norm=True, dropout=0.3, activation=nn.ReLU)` and
      `DGPROModel.__init__(..., nodes=[1024,])` builds `MLPBlock(nb_iprs, 1024)` and
      `Residual(MLPBlock(1024, 1024))` **without overriding dropout**, so dropout is 0.3.
    * `net.append(nn.Linear(input_length, nb_gos)); net.append(nn.Sigmoid())` -> scorer `flat`,
      loss `F.binary_cross_entropy` -> `bce`.
    * `@ck.option('--batch-size', default=37)`, `('--epochs', default=256)`,
      `th.optim.Adam(net.parameters(), lr=1e-3)`,
      `MultiStepLR(optimizer, milestones=[1, 3,], gamma=0.1)`.
    * the model is kept at the lowest validation loss (`if valid_loss < best_loss: th.save(...)`)
      over all 256 epochs -- here: early stopping on `val_loss` with patience 256, which never
      stops early and restores the best state.
    * training data is `{ont}/train_data.pkl`, selection on `{ont}/valid_data.pkl`: `fit_folds:
      [train]`.  The output layer has one unit per term of `{ont}/terms.pkl`: `terms: paper`.
    """
    p, _ = predictor("deepgozero_swissprot_baselines.yaml", "mlp")
    enc = p.params["encoder"]
    assert enc == {"name": "mlp", "hidden": 1024, "residual": True, "norm": "layer", "dropout": 0.3}
    # deepgopro.py is PyTorch: `nn.Linear` keeps its own initialisation, so the scorer does too
    assert p.params["scorer"] == "flat" and p.params["loss"] == "bce"
    t = p.params["trainer"]
    assert (t["epochs"], t["batch_size"], t["lr"], t["optimizer"]) == (256, 37, 0.001, "adam")
    assert t["scheduler"] == "multistep"
    assert t["scheduler_params"] == {"milestones": [1, 3], "gamma": 0.1}
    assert t["early_stopping"] == {"metric": "val_loss", "patience": 256}
    assert p.fit_folds == ["train"] and p.terms == "paper" and p.fit_scope == "aspect"
    assert p.params["featurizer"] == {"name": "view", "view": "domains", "shape": [26406]}


def test_deepgoplus_cnn_matches_deepgoplus_py():
    """work/deepgoplus/deepgoplus.py (`main`, `create_model`) and `aminoacids.py`.

    * `params = {'max_kernel': 129, 'initializer': 'glorot_normal', 'dense_depth': 0,
      'nb_filters': 512, 'optimizer': Adam(lr=3e-4), 'loss': 'binary_crossentropy'}`; `create_model`
      uses `kernels = range(8, params['max_kernel'], 8)` -> 8, 16, ..., 128, `padding='valid'`, no
      activation, `MaxPooling1D(MAXLEN - k + 1)`, and with `dense_depth = 0` the concatenated
      8,192-vector goes straight into `Dense(nb_classes, activation='sigmoid')`.  That is the
      `deepgoplus` preset of our `deepgocnn` encoder plus the `flat` scorer and the `bce` loss.
      `dense_out` gets no `kernel_initializer`, so it keeps the Keras default `glorot_uniform`
      (and a zero bias) -- `init: glorot_uniform` on the scorer.
    * `Input(shape=(MAXLEN, 21))` with `MAXLEN = 2000` -> the `deepgoplus` one-hot preset.
    * `Adam(lr=3e-4)` is the **Keras** Adam, whose epsilon is 1e-7 and not torch's 1e-8; the
      value is recorded in their own `model.h5` (`training_config` -> `optimizer_config`:
      `{"lr": 0.0003..., "beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-07, "amsgrad": false}`).
    * `@ck.option('--batch-size', default=32)`, `('--epochs', default=12)`,
      `EarlyStopping(monitor='val_loss', patience=6)`, `ModelCheckpoint(save_best_only=True)` and
      `model = load_model(model_file)` after training -> restore the best epoch.
    * `load_data(train_data_file, terms, split=0.9)` -> fit on `train`, select on `valid`.
    * `terms_df['terms']` holds all 5,220 terms of the three aspects and the network has one output
      per term -> `fit_scope: dataset` with `terms: paper`.
    """
    p, r = predictor("deepgoplus_cafa3.yaml", "deepgocnn")
    assert p.params["featurizer"] == {"name": "onehot", "preset": "deepgoplus"}
    assert p.params["encoder"] == {"name": "deepgocnn", "preset": "deepgoplus"}
    assert p.params["scorer"] == {"name": "flat", "init": "glorot_uniform"}
    assert p.params["loss"] == "bce"
    t = p.params["trainer"]
    assert (t["epochs"], t["batch_size"], t["lr"], t["optimizer"]) == (12, 32, 0.0003, "adam")
    assert t["eps"] == pytest.approx(1e-7)
    assert t.get("scheduler") is None
    assert t["early_stopping"] == {"metric": "val_loss", "patience": 6}
    assert p.fit_folds == ["train"] and p.fit_scope == "dataset" and p.terms == "paper"
    assert r.split.fit_folds == ["train", "valid"] and r.split.valid_fold == "valid"


def test_deepgoplus_combiner_matches_alphas_py():
    """`alphas.py`: `for alpha in range(40, 70): alpha /= 100.0`, best Fmax on the validation set,
    DiamondScore for the validation proteins built from `train_data_train.pkl` + `valid_diamond.res`
    (train only), while `evaluate_cafa3.py` scores the test set with `train_data.pkl` (train+valid).
    """
    r = Recipe.load(RECIPES / "deepgoplus_cafa3.yaml")
    assert r.combiner is not None
    assert r.combiner.name == "weighted_sum"
    assert r.combiner.components == ["diamond_score", "deepgocnn"]
    grid = r.combiner.params["grid"]
    assert len(grid) == 30 and grid[0] == pytest.approx(0.40) and grid[-1] == pytest.approx(0.69)
    diamond, _ = predictor("deepgoplus_cafa3.yaml", "diamond_score")
    assert diamond.valid_fit_folds == ["train"]


def test_the_cafa3_recipes_propagate_across_namespaces():
    """`get_anchestors` of `utils.py` follows every `relationship:` line and leaves the namespace,
    so the prediction has to be propagated into the whole release, not inside the aspect."""
    r = Recipe.load(RECIPES / "deepgoplus_cafa3.yaml")
    step = next(s for s in r.postprocess if s.name == "propagate")
    assert step.params == {"mode": "max", "full": True}
