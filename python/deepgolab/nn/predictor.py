"""NeuralPredictor: featurizer + encoder + scorer + loss + TrainerConfig behind the Predictor interface."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from safetensors.torch import load_model, save_model
from torch import nn

from ..predictors_base import Predictor
from ..registry import build, register
from ..types import OntologyMismatch, ProteinSet, ProteinTermMatrix, TermSpace
from .data import make_loader
from .trainer import Trainer, TrainerConfig, resolve_device, seed_everything

FORMAT = 1


def _spec(kind: str, x: Any) -> dict:
    """Normalise str | dict | instance into a {"name": ..., **params} dict that can be saved as json."""
    if isinstance(x, str):
        return {"name": x}
    if isinstance(x, dict):
        return dict(x)
    name = getattr(type(x), "registry_name", None)
    if name is None or not hasattr(x, "config"):
        raise TypeError(f"cannot describe {kind} instance {x!r}; pass a registered name or dict")
    return {"name": name, **x.config()}


class Net(nn.Module):
    """encoder -> scorer: batch of features -> term logits."""

    def __init__(self, encoder: nn.Module, scorer: nn.Module):
        super().__init__()
        self.encoder, self.scorer = encoder, scorer

    def forward(self, x):
        return self.scorer(self.encoder(x))

    def regularizer(self):
        return self.scorer.regularizer()


@register("predictor", "neural")
class NeuralPredictor(Predictor):
    """Multi-label GO classifier on sequence features.

    featurizer/encoder/scorer/loss: a registered name, a ``{"name": ..., **params}`` dict, or (featurizer, loss)
    an instance. `metric(pred, truth) -> float` (higher is better) replaces the validation loss for early
    stopping when given (set ``early_stopping.metric="custom"`` is implied). `floor`: ``predict`` keeps scores >= floor.
    `keep_terms` preserves smaller positive scores for named output columns used in ranking metrics.
    """

    required_views = ("sequence",)
    trains = True  # the runner refuses to fit it when PROTFUNC_NO_TRAIN is set (docs/recipes.md)

    def __init__(self, featurizer: Any = "onehot", encoder: Any = "mlp", scorer: Any = "flat", loss: Any = "bce",
                 trainer: TrainerConfig | dict | None = None, ontology=None, floor: float = 0.01,
                 metric: Callable[[ProteinTermMatrix, ProteinTermMatrix], float] | None = None,
                 checkpoint_dir: str | Path | None = None, keep_terms: list[str] | None = None):
        self.featurizer_spec = _spec("featurizer", featurizer)
        self.encoder_spec, self.scorer_spec, self.loss_spec = _spec("encoder", encoder), _spec("scorer", scorer), _spec("loss", loss)
        self.featurizer = featurizer if not isinstance(featurizer, (str, dict)) else build("featurizer", self.featurizer_spec)
        cfg = trainer if isinstance(trainer, TrainerConfig) else TrainerConfig(**(trainer or {}))
        if metric is not None and cfg.early_stopping is not None and cfg.early_stopping.metric == "val_loss":
            cfg = cfg.model_copy(update={"early_stopping": cfg.early_stopping.model_copy(update={"metric": "custom"})})
        self.trainer_cfg = cfg
        self.ontology, self.floor, self.metric = ontology, float(floor), metric
        self.keep_terms = tuple(keep_terms or ())
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.term_space: TermSpace | None = None
        self.net: Net | None = None
        self.fit_info: dict = {}
        self.input_shape = tuple(self.featurizer.output_shape)
        self.required_views = ("sequence",)

    # ---- construction -------------------------------------------------------------------------------
    def _build_net(self, terms: TermSpace) -> Net:
        enc = build("encoder", self.encoder_spec, input_shape=self.input_shape)
        sc = build("scorer", self.scorer_spec, in_dim=enc.out_dim, terms=terms, ontology=self.ontology)
        return Net(enc, sc)

    def _view(self, proteins: ProteinSet):
        name = self.featurizer.view_name
        return proteins.views[name] if proteins.has(name) else self.featurizer.compute(proteins)

    # ---- fit ----------------------------------------------------------------------------------------
    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid: ProteinSet | None = None,
            valid_labels: ProteinTermMatrix | None = None) -> NeuralPredictor:
        if os.environ.get("PROTFUNC_NO_TRAIN"):
            # machines without a GPU budget (the workstation): a cache miss must not start a training run
            raise RuntimeError("PROTFUNC_NO_TRAIN is set: this predictor would be trained here; train it on a "
                               "cluster and copy its cache entry back (docs/recipes.md, 'Running on a cluster')")
        cfg = self.trainer_cfg
        seed_everything(cfg.seed)
        self.term_space = labels.terms
        tr_ids = np.asarray(train.ids, dtype=object)
        y_tr = labels.select_proteins(tr_ids).matrix
        tr_view = self._view(train)
        va_view = va_ids = y_va = None
        if valid is not None and valid_labels is not None:
            valid_labels.terms.check_same_release(self.term_space)
            y_va = valid_labels.select_terms(self.term_space).select_proteins(valid.ids).matrix
            va_ids, va_view = np.asarray(valid.ids, dtype=object), self._view(valid)
        elif cfg.valid_fraction > 0:
            rs = np.random.RandomState(cfg.seed)
            perm = rs.permutation(len(tr_ids))
            nv = max(1, round(len(perm) * cfg.valid_fraction))
            vi, ti = np.sort(perm[:nv]), np.sort(perm[nv:])
            va_ids, y_va, va_view = tr_ids[vi], y_tr[vi], tr_view
            tr_ids, y_tr = tr_ids[ti], y_tr[ti]
        self.net = self._build_net(self.term_space)
        loss_fn = build("loss", self.loss_spec)
        loss_fn.prepare(y_tr)
        pin = resolve_device(cfg.device).type == "cuda"
        tl, ts = make_loader(tr_view, tr_ids, y_tr, cfg.batch_size, cfg.shuffle, cfg.seed, cfg.num_workers, pin)
        vl = make_loader(va_view, va_ids, y_va, cfg.batch_size, False, cfg.seed, cfg.num_workers, pin)[0] if va_ids is not None else None
        metric_fn = None
        if self.metric is not None and va_ids is not None:
            truth = ProteinTermMatrix(va_ids, self.term_space, y_va, kind="labels")

            def metric_fn():
                return self.metric(self._predict_ids(va_view, va_ids, floor=0.0), truth)

        trainer = Trainer(cfg)
        self._trainer_device = trainer.device
        on_improve = None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

            def on_improve(_state):
                save_model(self.net, str(self.checkpoint_dir / "best.safetensors"))

        self.fit_info = trainer.run(self.net, loss_fn, tl, ts, vl, metric_fn, on_improve)
        self.net.cpu()
        return self

    # ---- predict ------------------------------------------------------------------------------------
    @torch.no_grad()
    def _predict_ids(self, view, ids, floor: float) -> ProteinTermMatrix:
        dev = resolve_device(self.trainer_cfg.device)
        self.net.to(dev).eval()
        batch = self.trainer_cfg.batch_size
        if not getattr(self.net.encoder, "limit_prediction_batch", False):
            batch = max(batch, 256)
        dl, _ = make_loader(view, ids, None, batch, False, 0, self.trainer_cfg.num_workers)
        keep = np.isin(self.term_space.terms, self.keep_terms)
        counts, indices, data = [], [], []
        for x in dl:
            p = torch.sigmoid(self.net(x.to(dev).float()).float()).cpu().numpy()
            mask = p >= floor if floor > 0 else p > 0
            if floor > 0 and self.keep_terms:
                mask[:, keep] = p[:, keep] > 0
            r, c = np.nonzero(mask)
            counts.append(np.bincount(r, minlength=len(p)))
            indices.append(c.astype(np.int32))
            data.append(p[r, c].astype(np.float32))
        indptr = np.concatenate([[0], np.cumsum(np.concatenate(counts))]) if counts else np.zeros(1, np.int64)
        self.net.cpu()
        m = sp.csr_matrix((np.concatenate(data) if data else np.zeros(0, np.float32),
                           np.concatenate(indices) if indices else np.zeros(0, np.int32), indptr),
                          shape=(len(ids), len(self.term_space)))
        return ProteinTermMatrix(np.asarray(ids, dtype=object), self.term_space, m, kind="scores",
                                 meta={"predictor": "neural", "floor": floor})

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.net is None:
            raise RuntimeError("fit or load first")
        out = self._predict_ids(self._view(proteins), np.asarray(proteins.ids, dtype=object), self.floor)
        out.meta.update(self.describe())
        return out

    def describe(self) -> dict[str, Any]:
        return {"name": "neural", "featurizer": self.featurizer_spec, "encoder": self.encoder_spec,
                "scorer": self.scorer_spec, "loss": self.loss_spec, "trainer": self.trainer_cfg.model_dump(),
                "keep_terms": list(self.keep_terms), "floor": self.floor, "ontology": self.term_space.ontology if self.term_space else None,
                "fit_info": self.fit_info}

    # ---- persistence --------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Directory with model.safetensors (weights) and config.json (specs, TermSpace, release id, history)."""
        if self.net is None:
            raise RuntimeError("nothing to save: fit first")
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        # mOWL exposes the same embedding through several names. Store tied weights once.
        save_model(self.net, str(p / "model.safetensors"))
        cfg = {"format": FORMAT, **self.describe(), "input_shape": list(self.input_shape),
               "term_space": {"ontology": self.term_space.ontology, "terms": self.term_space.terms.tolist()},
               "fit_info": self.fit_info}
        (p / "config.json").write_text(json.dumps(cfg, indent=1, default=str))

    @classmethod
    def load(cls, path: str | Path, ontology=None, metric=None) -> NeuralPredictor:
        p = Path(path)
        cfg = json.loads((p / "config.json").read_text())
        if cfg.get("format") != FORMAT:
            raise ValueError(f"unsupported format {cfg.get('format')}")
        ts = TermSpace(cfg["term_space"]["ontology"], np.asarray(cfg["term_space"]["terms"], dtype=object))
        if ontology is not None and getattr(ontology, "release_id", ts.ontology) != ts.ontology:
            raise OntologyMismatch(f"model trained on {ts.ontology}, given ontology {ontology.release_id}")
        tcfg = TrainerConfig(**cfg["trainer"])
        model_cls, extra = cls, {}
        if cfg.get("name") == "neural_zero_shot":
            from .el_zero import ZeroShotNeural

            if not cfg.get("full_terms"):
                raise ValueError("Zero-shot checkpoint lacks the full output vocabulary")
            model_cls, extra = ZeroShotNeural, {"hold_out": cfg["hold_out"]}
        obj = model_cls(
            cfg["featurizer"], cfg["encoder"], cfg["scorer"], cfg["loss"], tcfg, ontology, cfg["floor"],
            metric, keep_terms=cfg.get("keep_terms"), **extra,
        )
        obj.term_space = ts
        obj.input_shape = tuple(cfg["input_shape"])
        if extra:
            obj.full_space = TermSpace(ts.ontology, cfg["full_terms"])
            obj.held = tuple(t for t in obj.hold_out if t in obj.full_space.index())
        obj.net = obj._build_net(ts)
        load_model(obj.net, str(p / "model.safetensors"))
        obj.net.eval()
        obj.fit_info = cfg.get("fit_info", {})
        return obj
