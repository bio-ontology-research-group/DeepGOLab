"""CLEAN enzyme function prediction: contrastive projection training, centroid distances and EC calling."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

FILES = {
    "esm1b_t33_650M_UR50S.pt": "0569754efaff7dcb7e068c27367bc73f10afb4b450ea30aac30d9bc60783a8b1",
    "new.csv": "33e1ff5356c206b99449b3b2a3903bff41b1f30317be057f66f821d32534e259",
    "split100.csv": "daa045ea3ccf332b95ce1074cfacc0734481d4191ff1b496b61809cc1fd17ed0",
    "split100.pth": "02ba4f54d44cef4e5c3ff0b94e7cafeeeaaa649cd45dc109ed701ee01b8fad99",
    "100.pt": "a8dfe7e3401d356c771e84467d7649ee43ee80e2b688f0b4b9778536e693bcb8",
}

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"


def _check_relpath(value: str, field_name: str) -> str:
    if not value or value.strip() != value:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{field_name} must be a safe relative path without '..'")
    return value


def _check_stem(value: str, field_name: str) -> str:
    if not value or value.strip() != value or "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"{field_name} must be a simple split stem without path separators")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CleanFeaturesSpec(_StrictModel):
    backend: Literal["esm_checkpoint", "precomputed", "amino_acid_composition"] = "esm_checkpoint"
    esm_model: str = "esm1b_t33_650M_UR50S"
    checkpoint_file: str = "esm1b_t33_650M_UR50S.pt"
    embeddings_file: str | None = None
    layer: PositiveInt = 33
    max_seq_len: PositiveInt = 1022
    tokens_per_batch: PositiveInt = 4096
    input_dim: PositiveInt = 1280
    verify_checksums: bool = True

    @model_validator(mode="after")
    def _validate_features(self):
        _check_relpath(self.checkpoint_file, "features.checkpoint_file")
        if self.embeddings_file is not None:
            _check_relpath(self.embeddings_file, "features.embeddings_file")
        if self.backend == "precomputed" and not self.embeddings_file:
            raise ValueError("features.backend: precomputed requires features.embeddings_file")
        if self.backend == "amino_acid_composition" and self.input_dim > 420:
            raise ValueError("amino_acid_composition backend supports features.input_dim <= 420")
        return self


class CleanModelSpec(_StrictModel):
    architecture: Literal["layernorm", "batchnorm", "instancenorm", "vanilla"] = "layernorm"
    hidden_dim: PositiveInt = 512
    out_dim: PositiveInt = 128
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    activation: Literal["relu", "gelu", "elu"] = "relu"


class CleanTrainingSpec(_StrictModel):
    enabled: bool = False
    loss: Literal["triplet", "supcon_hard"] = "triplet"
    margin: PositiveFloat = 1.0
    temperature: PositiveFloat = 0.1
    n_pos: PositiveInt = 9
    n_neg: PositiveInt = 30
    knn_negatives: PositiveInt = 30
    adaptive_rate: PositiveInt = 100
    reset_optimizer_on_adapt: bool = True
    singleton_noise_std: float = Field(default=0.01, ge=0.0)
    exclude_incomplete_ec: bool = True
    optimizer: Literal["adam", "adamw"] = "adam"
    learning_rate: PositiveFloat = 5e-4
    weight_decay: float = Field(default=0.0, ge=0.0)
    batch_size: PositiveInt = 6000
    epochs: PositiveInt = 2000
    seed: int = 1234


class CleanCallingSpec(_StrictModel):
    method: Literal["max_separation", "pvalue", "top_k", "distance_threshold"] = "max_separation"
    top_k: PositiveInt = 10
    max_calls: PositiveInt = 5
    first_grad: bool = True
    use_max_grad: bool = False
    p_value: PositiveFloat = 1e-5
    nk_samples: PositiveInt = 20000
    weighted_background: bool = True
    max_distance: PositiveFloat = 1.0
    always_call_top1: bool = True
    seed: int = 1234

    @model_validator(mode="after")
    def _validate_calling(self):
        if self.method == "max_separation":
            if self.top_k < 3:
                raise ValueError("calling.top_k must be >= 3 for max_separation")
            if self.max_calls >= self.top_k:
                raise ValueError("calling.max_calls must be strictly less than calling.top_k")
        if self.method == "pvalue" and self.p_value >= 1.0:
            raise ValueError("calling.p_value must lie in (0, 1)")
        return self


class CleanInferenceSpec(_StrictModel):
    weights: Literal["released", "trained"] = "released"
    weights_file: str = "split100.pth"
    cluster_embeddings_file: str = "100.pt"
    distance_metric: Literal["euclidean", "dot"] = "euclidean"
    calling: CleanCallingSpec = Field(default_factory=CleanCallingSpec)

    @model_validator(mode="after")
    def _validate_paths(self):
        _check_relpath(self.weights_file, "inference.weights_file")
        _check_relpath(self.cluster_embeddings_file, "inference.cluster_embeddings_file")
        return self


class CleanEvaluationSpec(_StrictModel):
    metric: Literal["weighted_f1", "micro_f1", "macro_f1"] = "weighted_f1"
    tolerance: PositiveFloat = 0.005


def validate_clean_recipe(spec) -> None:
    _check_stem(spec.protocol, "protocol")
    _check_stem(spec.queries, "queries")

    if spec.layer is not None:
        if "layer" in spec.features.model_fields_set and spec.features.layer != spec.layer:
            raise ValueError("Conflicting top-level layer and features.layer")
        spec.features.layer = spec.layer
    if spec.tokens is not None:
        if (
            "tokens_per_batch" in spec.features.model_fields_set
            and spec.features.tokens_per_batch != spec.tokens
        ):
            raise ValueError("Conflicting top-level tokens and features.tokens_per_batch")
        spec.features.tokens_per_batch = spec.tokens

    if spec.training.enabled:
        if "weights" in spec.inference.model_fields_set and spec.inference.weights == "released":
            raise ValueError("Cannot combine training.enabled: true with inference.weights: released")
        spec.inference.weights = "trained"
    else:
        if spec.inference.weights != "released":
            raise ValueError("inference.weights: trained requires training.enabled: true")

    if spec.benchmark == "clean-split100":
        if spec.protocol != "split100" or spec.queries != "new":
            raise ValueError(
                "Benchmark clean-split100 requires protocol: split100 and queries: new; "
                "set benchmark: null for other splits"
            )
        if spec.evaluation.metric != "weighted_f1":
            raise ValueError("Benchmark clean-split100 targets evaluation.metric: weighted_f1")

    if spec.inference.weights == "released":
        errors: list[str] = []
        if spec.model.architecture != "layernorm":
            errors.append("model.architecture")
        if spec.model.hidden_dim != 512:
            errors.append("model.hidden_dim")
        if spec.model.out_dim != 128:
            errors.append("model.out_dim")
        if spec.model.activation != "relu":
            errors.append("model.activation")
        if spec.features.input_dim != 1280:
            errors.append("features.input_dim")
        if errors:
            raise ValueError(
                "Released CLEAN checkpoint uses 1280->512->512->128 LayerNorm with ReLU; "
                f"set training.enabled: true to change {', '.join(errors)}"
            )


class CleanConfig(_StrictModel):
    benchmark: str | None = None
    protocol: str = "split100"
    queries: str = "new"
    layer: PositiveInt | None = None
    tokens: PositiveInt | None = None
    features: CleanFeaturesSpec = Field(default_factory=CleanFeaturesSpec)
    model: CleanModelSpec = Field(default_factory=CleanModelSpec)
    training: CleanTrainingSpec = Field(default_factory=CleanTrainingSpec)
    inference: CleanInferenceSpec = Field(default_factory=CleanInferenceSpec)
    evaluation: CleanEvaluationSpec = Field(default_factory=CleanEvaluationSpec)

    @model_validator(mode="after")
    def _validate(self):
        validate_clean_recipe(self)
        return self


def _coerce_config(cfg=None) -> CleanConfig:
    if cfg is None:
        return CleanConfig()
    if isinstance(cfg, CleanConfig):
        return cfg
    if isinstance(cfg, BaseModel):
        data = cfg.model_dump()
        data.pop("method", None)
        return CleanConfig.model_validate(data)
    if isinstance(cfg, dict):
        data = dict(cfg)
        data.pop("method", None)
        return CleanConfig.model_validate(data)
    raise TypeError(f"Unsupported CLEAN configuration type: {type(cfg)!r}")


def _digest_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root: Path, name: str, *, verify_checksums: bool = True) -> None:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(path)
    if verify_checksums:
        expected = FILES.get(name)
        if expected is None:
            raise ValueError(
                f"No pinned CLEAN checksum for {name}; set features.verify_checksums: false for custom files"
            )
        if _digest_file(path) != expected:
            raise ValueError(f"Unexpected CLEAN input {name}")


def read(root: Path, name: str, *, verify_checksums: bool = True):
    verify(root, name, verify_checksums=verify_checksums)
    with (root / name).open() as f:
        rows = csv.reader(f, delimiter="\t")
        header = next(rows, None)
        if header is None:
            raise ValueError(f"Empty CLEAN table {name}")
        for row in rows:
            if not row:
                continue
            if len(row) < 3:
                raise ValueError(f"Expected 3 tab-separated columns in {name}, got {len(row)}")
            ecs = [ec.strip() for ec in row[1].split(";") if ec.strip()]
            seq = row[2].strip().upper()
            if not row[0].strip() or not ecs or not seq:
                raise ValueError(f"Invalid empty Entry, EC label or Sequence in {name}")
            yield row[0].strip(), ecs, seq


def prepare(root: Path, out: Path, cfg=None) -> None:
    cfg = _coerce_config(cfg)
    check_sums = cfg.features.verify_checksums
    train_csv = f"{cfg.protocol}.csv"
    query_csv = f"{cfg.queries}.csv"

    groups: dict[str, dict[str, None]] = {}
    train_records: dict[str, tuple[list[str], str]] = {}
    for key, terms, seq in read(root, train_csv, verify_checksums=check_sums):
        if key not in train_records:
            train_records[key] = (list(terms), seq)
        else:
            existing_terms, existing_seq = train_records[key]
            if existing_seq != seq:
                raise ValueError(f"Conflicting sequences for duplicate train ID {key!r} in {train_csv}")
            merged = list(dict.fromkeys([*existing_terms, *terms]))
            train_records[key] = (merged, existing_seq)
        for term in terms:
            groups.setdefault(term, {})[key] = None

    query_rows = list(read(root, query_csv, verify_checksums=check_sums))
    if not groups or not query_rows:
        raise ValueError("CLEAN train and query tables must be non-empty")
    ids, _, sequences = zip(*query_rows, strict=True)
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate query identifiers in {query_csv}")

    counts = [len(members) for members in groups.values()]
    if check_sums and cfg.protocol == "split100" and cfg.queries == "new":
        if (len(groups), sum(counts), len(set(ids)), len(ids)) != (5242, 241025, 392, 392):
            raise ValueError("Unexpected split size")

    payload: dict[str, object] = dict(
        ids=np.asarray(ids),
        sequences=np.asarray(sequences),
        terms=np.asarray(list(groups)),
        counts=np.asarray(counts, dtype=np.int64),
    )
    if cfg.training.enabled:
        train_ids = list(train_records.keys())
        id_to_idx = {pid: idx for idx, pid in enumerate(train_ids)}
        train_seqs = [train_records[pid][1] for pid in train_ids]
        train_ecs = [";".join(train_records[pid][0]) for pid in train_ids]
        member_indices = np.asarray(
            [id_to_idx[pid] for members in groups.values() for pid in members],
            dtype=np.int64,
        )
        payload.update(
            train_ids=np.asarray(train_ids),
            train_sequences=np.asarray(train_seqs),
            train_ecs=np.asarray(train_ecs),
            member_indices=member_indices,
        )

    np.savez(out / "inputs.npz", **payload)


def project(state, x):
    import torch.nn.functional as F

    def affine(name, x):
        return F.linear(x, state[name + ".weight"], state[name + ".bias"])

    for i in ["1", "2"]:
        h = affine("fc" + i, x)
        x = F.layer_norm(h, (h.shape[-1],), state["ln" + i + ".weight"], state["ln" + i + ".bias"]).relu()
    return affine("fc3", x)


def build_projection_model(cfg: CleanConfig):
    import torch
    from torch import nn

    act_map = {"relu": nn.ReLU, "gelu": nn.GELU, "elu": nn.ELU}
    if cfg.model.activation not in act_map:
        raise ValueError(f"Unsupported CLEAN activation {cfg.model.activation!r}")
    act_cls = act_map[cfg.model.activation]
    in_dim = cfg.features.input_dim
    hid = cfg.model.hidden_dim
    out_dim = cfg.model.out_dim
    arch = cfg.model.architecture
    drop = cfg.model.dropout

    class CleanProjectionNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.architecture = arch
            self.fc1 = nn.Linear(in_dim, hid)
            self.act = act_cls()
            if arch == "vanilla":
                self.fc2 = nn.Linear(hid, out_dim)
            else:
                self.fc2 = nn.Linear(hid, hid)
                self.fc3 = nn.Linear(hid, out_dim)
                self.dropout = nn.Dropout(p=drop)
                if arch == "layernorm":
                    self.ln1 = nn.LayerNorm(hid)
                    self.ln2 = nn.LayerNorm(hid)
                elif arch == "batchnorm":
                    self.bn1 = nn.BatchNorm1d(hid)
                    self.bn2 = nn.BatchNorm1d(hid)
                elif arch == "instancenorm":
                    self.in1 = nn.InstanceNorm1d(1, affine=False)
                    self.in2 = nn.InstanceNorm1d(1, affine=False)
                else:
                    raise ValueError(f"Unknown CLEAN architecture {arch!r}")

        def _norm(self, idx: int, h: torch.Tensor) -> torch.Tensor:
            if self.architecture == "layernorm":
                return (self.ln1 if idx == 1 else self.ln2)(h)
            if self.architecture == "batchnorm":
                return (self.bn1 if idx == 1 else self.bn2)(h)
            norm = self.in1 if idx == 1 else self.in2
            return norm(h.unsqueeze(1)).squeeze(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.architecture == "vanilla":
                return self.fc2(self.act(self.fc1(x)))
            h1 = self.act(self.dropout(self._norm(1, self.fc1(x))))
            h2 = self.act(self.dropout(self._norm(2, self.fc2(h1))))
            return self.fc3(h2)

    return CleanProjectionNet()


class LegacyESM:
    """Limit the original ESM-1b pre-zip checkpoint to its four known globals."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            import torch

            allowed = {
                ("collections", "OrderedDict"): OrderedDict,
                ("argparse", "Namespace"): argparse.Namespace,
                ("torch", "FloatStorage"): torch.FloatStorage,
                ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            }
            if (module, name) not in allowed:
                raise pickle.UnpicklingError("Unsupported global in ESM checkpoint")
            return allowed[module, name]

    @staticmethod
    def load(stream, **kwargs):
        return LegacyESM.Unpickler(stream, **kwargs).load()


def _composition_features(sequences: list[str], dim: int) -> np.ndarray:
    aa_index = {c: i for i, c in enumerate(STANDARD_AA)}
    feats = np.zeros((len(sequences), 420), dtype=np.float32)
    for row, seq in enumerate(sequences):
        n = max(1, len(seq))
        for ch in seq:
            idx = aa_index.get(ch)
            if idx is not None:
                feats[row, idx] += 1.0 / n
        if len(seq) > 1:
            denom = float(len(seq) - 1)
            for a, b in zip(seq[:-1], seq[1:], strict=True):
                ia, ib = aa_index.get(a), aa_index.get(b)
                if ia is not None and ib is not None:
                    feats[row, 20 + ia * 20 + ib] += 1.0 / denom
    sliced = feats[:, :dim]
    norms = np.linalg.norm(sliced, axis=1, keepdims=True)
    return sliced / np.maximum(norms, 1e-8)


def _extract_sequence_embeddings(
    root: Path,
    ids: list[str],
    sequences: list[str],
    cfg: CleanConfig,
    device: str,
):
    import torch

    backend = cfg.features.backend
    dim = cfg.features.input_dim

    if backend == "amino_acid_composition":
        arr = _composition_features(sequences, dim)
        return torch.as_tensor(arr, dtype=torch.float32)

    if backend == "precomputed":
        assert cfg.features.embeddings_file is not None
        emb_path = root / cfg.features.embeddings_file
        if emb_path.is_dir():
            rows = []
            for pid in ids:
                pt_file = emb_path / f"{pid}.pt"
                if not pt_file.is_file():
                    raise FileNotFoundError(f"Missing precomputed embedding file {pt_file}")
                obj = torch.load(pt_file, map_location="cpu", weights_only=True)
                if isinstance(obj, dict):
                    means = obj.get("mean_representations", {})
                    if cfg.features.layer not in means:
                        raise KeyError(f"Layer {cfg.features.layer} missing in {pt_file}")
                    vec = torch.as_tensor(means[cfg.features.layer], dtype=torch.float32)
                else:
                    vec = torch.as_tensor(obj, dtype=torch.float32)
                if vec.shape != (dim,) or not torch.isfinite(vec).all():
                    raise ValueError(f"Invalid precomputed vector shape {tuple(vec.shape)} for {pid}")
                rows.append(vec)
            return torch.stack(rows, dim=0)
        if not emb_path.is_file():
            raise FileNotFoundError(emb_path)
        with np.load(emb_path, allow_pickle=False) as archive:
            saved_ids = archive["ids"].tolist()
            mat = np.asarray(archive["embeddings"], dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] != dim or len(saved_ids) != mat.shape[0]:
            raise ValueError(
                f"Expected precomputed embeddings of shape (N, {dim}) in {emb_path.name}, got {mat.shape}"
            )
        lookup = dict(zip(saved_ids, mat, strict=True))
        missing = [pid for pid in ids if pid not in lookup]
        if missing:
            raise KeyError(f"Precomputed embeddings missing {len(missing)} IDs (first: {missing[0]!r})")
        out = np.asarray([lookup[pid] for pid in ids], dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Non-finite values in precomputed CLEAN embeddings")
        return torch.as_tensor(out, dtype=torch.float32)

    if backend == "esm_checkpoint":
        import esm

        ckpt_name = cfg.features.checkpoint_file
        verify(root, ckpt_name, verify_checksums=cfg.features.verify_checksums)
        raw = torch.load(
            root / ckpt_name,
            map_location="cpu",
            weights_only=False,
            pickle_module=LegacyESM,
        )
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(cfg.features.esm_model, raw)
        del raw
        model = model.to(device).eval()
        layer = cfg.features.layer
        dataset = esm.FastaBatchedDataset(ids, sequences)
        convert = alphabet.get_batch_converter(cfg.features.max_seq_len)
        reps = torch.empty((len(dataset), dim), dtype=torch.float32)
        with torch.inference_mode():
            for batch in dataset.get_batch_indices(cfg.features.tokens_per_batch, extra_toks_per_seq=2):
                _, seq, tokens = convert([dataset[i] for i in batch])
                values = model(tokens.to(device), repr_layers=[layer])["representations"][layer]
                if values.shape[-1] != dim:
                    raise ValueError(
                        f"ESM representation dim {values.shape[-1]} differs from features.input_dim {dim}"
                    )
                for row, i in enumerate(batch):
                    reps[i] = values[row, 1 : 1 + len(seq[row])].mean(0).cpu()
                print("batch", len(batch), tokens.shape, flush=True)
        return reps

    raise ValueError(f"Unsupported CLEAN feature backend {backend!r}")


def supcon_hard_loss(model_emb, temp: float, n_pos: int):
    """CLEAN Supervised Contrastive Hard-Negative loss (Yu et al., Science 2023)."""
    import torch
    import torch.nn.functional as F

    if model_emb.ndim != 3 or model_emb.shape[1] <= n_pos:
        raise ValueError("SupCon-Hard requires embeddings of shape [batch, 1 + n_pos + n_neg, dim]")
    features = F.normalize(model_emb, dim=-1, p=2)
    anchor = features[:, 0]
    anchor_dot = torch.bmm(anchor.unsqueeze(1), features.transpose(1, 2)).squeeze(1) / temp
    logits = anchor_dot - (1.0 / temp)
    exp_logits = torch.exp(logits[:, 1:])
    exp_logits_sum = n_pos * torch.log(exp_logits.sum(dim=1).clamp_min(1e-12))
    pos_logits_sum = logits[:, 1 : 1 + n_pos].sum(dim=1)
    log_prob = (pos_logits_sum - exp_logits_sum) / float(n_pos)
    return -log_prob.mean()


def _pairwise_distances(queries, centres, metric: str):
    import torch
    import torch.nn.functional as F

    if metric == "dot":
        q = F.normalize(queries, dim=-1, p=2)
        c = F.normalize(centres, dim=-1, p=2)
        return torch.cdist(q, c, p=2).pow(2)
    if metric == "euclidean":
        return torch.stack([(centres - v).norm(dim=1) for v in queries])
    raise ValueError(f"Unsupported CLEAN distance_metric: {metric!r}")


def _compute_centres(projected_train, member_indices: np.ndarray, counts: list[int]):
    import torch

    expanded = projected_train[torch.as_tensor(member_indices, dtype=torch.long)]
    return torch.stack([block.mean(0) for block in expanded.split(counts)])


def _mine_hard_negatives(
    centres, terms: list[str], knn: int, metric: str
) -> dict[str, tuple[list[str], np.ndarray]]:
    dist_mat = _pairwise_distances(centres, centres, metric).detach().cpu().numpy()
    mined: dict[str, tuple[list[str], np.ndarray]] = {}
    for idx, ec in enumerate(terms):
        row = dist_mat[idx]
        order = np.argsort(row, kind="stable")
        candidates = [j for j in order if j != idx and row[j] > 1e-12][:knn]
        if not candidates:
            candidates = [j for j in order if j != idx][: max(1, knn)]
        if not candidates:
            raise ValueError("CLEAN contrastive training requires at least 2 distinct EC classes")
        inv = np.asarray([1.0 / max(float(row[j]), 1e-8) for j in candidates], dtype=np.float64)
        weights = inv / inv.sum()
        mined[ec] = ([terms[j] for j in candidates], weights)
    return mined


def _recipe_signature(cfg: CleanConfig) -> dict:
    return cfg.model_dump(exclude={"inference", "evaluation", "layer", "tokens"})


def train(root: Path, out: Path, cfg, *, check: bool = False, pilot: bool = False) -> dict:
    import torch
    import torch.nn.functional as F

    cfg = _coerce_config(cfg)
    if not cfg.training.enabled:
        raise ValueError("CLEAN recipe has training.enabled: false")

    inputs_path = out / "inputs.npz"
    if not inputs_path.is_file():
        raise FileNotFoundError(f"Prepared CLEAN inputs not found at {inputs_path}; run prepare first")
    inputs = dict(np.load(inputs_path))
    if "train_ids" not in inputs or "member_indices" not in inputs:
        raise ValueError(
            "Prepared CLEAN inputs lack training split arrays; re-run prepare with training.enabled: true"
        )

    train_ids = inputs["train_ids"].tolist()
    train_seqs = inputs["train_sequences"].tolist()
    train_ecs_raw = [s.split(";") for s in inputs["train_ecs"].tolist()]
    terms = inputs["terms"].tolist()
    counts = inputs["counts"].tolist()
    member_indices = np.asarray(inputs["member_indices"], dtype=np.int64)

    anchor_ecs = [ec for ec in terms if (not cfg.training.exclude_incomplete_ec or "-" not in ec)]
    if len(anchor_ecs) < 2 or len(terms) < 2:
        raise ValueError("CLEAN contrastive training requires at least 2 valid anchor EC classes")

    ec_to_members: dict[str, list[int]] = {}
    offset = 0
    for ec, cnt in zip(terms, counts, strict=True):
        ec_to_members[ec] = member_indices[offset : offset + cnt].tolist()
        offset += cnt
    prot_ec_sets = [set(ecs) for ecs in train_ecs_raw]
    all_ecs_set = set(terms)
    for idx, ec_set in enumerate(prot_ec_sets):
        if ec_set >= all_ecs_set:
            raise ValueError(
                f"Training protein {train_ids[idx]!r} has every EC class, leaving no negative class"
            )

    device = "cpu" if check else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.training.seed)
    rng = np.random.default_rng(cfg.training.seed)

    x_train = _extract_sequence_embeddings(root, train_ids, train_seqs, cfg, device)
    model = build_projection_model(cfg).to(device)
    opt_cls = torch.optim.AdamW if cfg.training.optimizer == "adamw" else torch.optim.Adam

    def _make_optimizer():
        return opt_cls(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

    optimizer = _make_optimizer()

    def _refresh_mining(use_model: bool):
        if use_model:
            model.eval()
            with torch.no_grad():
                chunks = [model(x_train[i : i + 4096].to(device)).cpu() for i in range(0, len(x_train), 4096)]
                proj = torch.cat(chunks, dim=0)
        else:
            proj = x_train
        centres = _compute_centres(proj, member_indices, counts)
        return _mine_hard_negatives(
            centres,
            terms,
            cfg.training.knn_negatives,
            cfg.inference.distance_metric,
        )

    def _sample_positive_vec(anchor_idx: int) -> torch.Tensor:
        pos_ec = train_ecs_raw[anchor_idx][int(rng.integers(len(train_ecs_raw[anchor_idx])))]
        members = ec_to_members[pos_ec]
        if len(members) == 1:
            vec = x_train[anchor_idx]
            if cfg.training.singleton_noise_std > 0.0:
                noise = torch.as_tensor(
                    rng.normal(0.0, cfg.training.singleton_noise_std, size=vec.shape),
                    dtype=torch.float32,
                )
                return vec + noise
            return vec
        candidates = [m for m in members if m != anchor_idx]
        chosen = candidates[int(rng.integers(len(candidates)))]
        return x_train[chosen]

    def _sample_negative_vec(anchor_idx: int, mined: dict[str, tuple[list[str], np.ndarray]]) -> torch.Tensor:
        forbidden = prot_ec_sets[anchor_idx]
        pos_ec = train_ecs_raw[anchor_idx][int(rng.integers(len(train_ecs_raw[anchor_idx])))]
        neg_ecs, weights = mined[pos_ec]
        valid = [(ec, w) for ec, w in zip(neg_ecs, weights, strict=True) if ec not in forbidden]
        if valid:
            ecs_filtered, w_filtered = zip(*valid, strict=True)
            probs = np.asarray(w_filtered, dtype=np.float64)
            probs /= probs.sum()
            chosen_ec = ecs_filtered[int(rng.choice(len(ecs_filtered), p=probs))]
        else:
            fallback = [ec for ec in terms if ec not in forbidden]
            chosen_ec = fallback[int(rng.integers(len(fallback)))]
        neg_members = ec_to_members[chosen_ec]
        chosen_idx = neg_members[int(rng.integers(len(neg_members)))]
        return x_train[chosen_idx]

    mined = _refresh_mining(use_model=False)

    def _run_batch(batch_ecs: list[str], mined_map):
        if cfg.training.loss == "triplet":
            anchors, positives, negatives = [], [], []
            for ec in batch_ecs:
                members = ec_to_members[ec]
                a_idx = members[int(rng.integers(len(members)))]
                anchors.append(x_train[a_idx])
                positives.append(_sample_positive_vec(a_idx))
                negatives.append(_sample_negative_vec(a_idx, mined_map))
            a_out = model(torch.stack(anchors).to(device))
            p_out = model(torch.stack(positives).to(device))
            n_out = model(torch.stack(negatives).to(device))
            return F.triplet_margin_loss(a_out, p_out, n_out, margin=cfg.training.margin, reduction="mean")

        n_pos = cfg.training.n_pos
        n_neg = cfg.training.n_neg
        groups_batch = []
        for ec in batch_ecs:
            members = ec_to_members[ec]
            a_idx = members[int(rng.integers(len(members)))]
            items = [x_train[a_idx]]
            for _ in range(n_pos):
                items.append(_sample_positive_vec(a_idx))
            for _ in range(n_neg):
                items.append(_sample_negative_vec(a_idx, mined_map))
            groups_batch.append(torch.stack(items))
        packed = torch.stack(groups_batch).to(device)
        bsz, n_all, feat_dim = packed.shape
        out_emb = model(packed.view(bsz * n_all, feat_dim)).view(bsz, n_all, cfg.model.out_dim)
        return supcon_hard_loss(out_emb, cfg.training.temperature, n_pos)

    if check:
        model.train()
        sample_ecs = anchor_ecs[: max(2, min(len(anchor_ecs), cfg.training.batch_size))]
        optimizer.zero_grad(set_to_none=True)
        loss = _run_batch(sample_ecs, mined)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite CLEAN training loss during check")
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
                raise ValueError(f"Non-finite gradient for CLEAN parameter {name}")
        return {"checked": True, "loss": float(loss.item()), "batch": len(sample_ecs)}

    dest_ckpt = out / "model.pth"
    if not pilot and dest_ckpt.exists():
        raise FileExistsError(dest_ckpt)

    epochs = cfg.training.epochs
    batch_size = cfg.training.batch_size
    tail_start = max(1, int(0.8 * epochs)) if epochs > 5 else 1
    best_loss = float("inf")
    best_epoch = epochs
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        if epoch > 1 and cfg.training.adaptive_rate > 0 and epoch % cfg.training.adaptive_rate == 0:
            if cfg.training.reset_optimizer_on_adapt:
                optimizer = _make_optimizer()
            mined = _refresh_mining(use_model=True)

        model.train()
        perm = [anchor_ecs[i] for i in rng.permutation(len(anchor_ecs))]
        loss_sum = 0.0
        n_batches = 0
        for start in range(0, len(perm), batch_size):
            batch_ecs = perm[start : start + batch_size]
            if len(batch_ecs) == 1 and cfg.model.architecture == "batchnorm":
                batch_ecs = [batch_ecs[0], perm[0]]
            optimizer.zero_grad(set_to_none=True)
            loss = _run_batch(batch_ecs, mined)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite CLEAN loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1
            if pilot and epoch >= 2 and n_batches >= 5:
                return {"pilot": True, "epochs_run": epoch}

        if pilot and epoch >= 2:
            return {"pilot": True, "epochs_run": epoch}

        avg_loss = loss_sum / max(1, n_batches)
        history.append({"epoch": epoch, "train_loss": avg_loss})
        if epoch >= tail_start and avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    part = dest_ckpt.with_suffix(".partial")
    torch.save(best_state, part)
    os.replace(part, dest_ckpt)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        proj_chunks = [model(x_train[i : i + 4096].to(device)).cpu() for i in range(0, len(x_train), 4096)]
        train_proj = torch.cat(proj_chunks, dim=0)
    proj_path = out / "train_projected.pt"
    torch.save(train_proj, proj_path)

    ckpt_sha = _digest_file(dest_ckpt)
    proj_sha = _digest_file(proj_path)
    meta = {
        "sha256": ckpt_sha,
        "train_projected_sha256": proj_sha,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "recipe": _recipe_signature(cfg),
        "history": history,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


def _sample_pvalue_background(
    train_proj,
    centres,
    cfg: CleanConfig,
    *,
    train_ecs_raw: list[list[str]] | None = None,
    ec_sizes: dict[str, int] | None = None,
):
    n_pool = len(train_proj)
    nk = min(cfg.inference.calling.nk_samples, n_pool)
    rng = np.random.default_rng(cfg.inference.calling.seed)
    if cfg.inference.calling.weighted_background and train_ecs_raw is not None and ec_sizes is not None:
        weights = np.asarray(
            [1.0 / max(ec_sizes[ec] for ec in ecs) for ecs in train_ecs_raw],
            dtype=np.float64,
        )
        weights /= weights.sum()
        chosen = np.sort(rng.choice(n_pool, size=nk, replace=True, p=weights))
    else:
        replace = nk > n_pool
        chosen = np.sort(rng.choice(n_pool, size=nk, replace=replace))
    bg_vecs = train_proj[chosen]
    return _pairwise_distances(bg_vecs, centres, cfg.inference.distance_metric).cpu().numpy()


def predict(root: Path, out: Path, cfg=None, *, released: bool | None = None) -> None:
    import torch

    cfg = _coerce_config(cfg)
    use_released = (cfg.inference.weights == "released") if released is None else released
    if use_released and cfg.training.enabled:
        raise ValueError("Cannot predict with released weights when training.enabled is true")
    if not use_released and not cfg.training.enabled:
        raise ValueError("Predicting without released weights requires training.enabled: true")

    inputs = dict(np.load(out / "inputs.npz"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = inputs["ids"].tolist()
    sequences = inputs["sequences"].tolist()
    counts = inputs["counts"].tolist()
    terms = inputs["terms"].tolist()

    reps = _extract_sequence_embeddings(root, ids, sequences, cfg, device)

    bg_distances = None
    if use_released:
        weights_name = cfg.inference.weights_file
        clusters_name = cfg.inference.cluster_embeddings_file
        for fname in (clusters_name, weights_name):
            verify(root, fname, verify_checksums=cfg.features.verify_checksums)
        weights_sha = _digest_file(root / weights_name)
        with torch.inference_mode():
            weights = torch.load(root / weights_name, map_location="cpu", weights_only=True)
            train_clusters = torch.load(root / clusters_name, map_location="cpu", weights_only=True)
            if sum(counts) != len(train_clusters):
                raise ValueError("Cluster embedding row count does not match prepared EC counts")
            centres = torch.stack([block.mean(0) for block in train_clusters.split(counts)])
            queries = project(weights, reps)
            distances = _pairwise_distances(queries, centres, cfg.inference.distance_metric)
            if cfg.inference.calling.method == "pvalue":
                bg_distances = _sample_pvalue_background(train_clusters, centres, cfg)
        training_source = "released"
    else:
        meta_path = out / "model.json"
        ckpt_path = out / "model.pth"
        proj_path = out / "train_projected.pt"
        if not meta_path.is_file() or not ckpt_path.is_file() or not proj_path.is_file():
            raise FileNotFoundError(f"Missing trained CLEAN checkpoint in {out}; run train first")
        meta = json.loads(meta_path.read_text())
        weights_sha = _digest_file(ckpt_path)
        if meta.get("sha256") != weights_sha or meta.get("train_projected_sha256") != _digest_file(proj_path):
            raise ValueError(
                "Trained CLEAN weights or projected centres changed since model.json was written"
            )
        if meta.get("recipe") != _recipe_signature(cfg):
            raise ValueError("Trained CLEAN model configuration differs from the prediction recipe")

        model = build_projection_model(cfg)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model = model.to(device).eval()

        train_proj = torch.load(proj_path, map_location="cpu", weights_only=True)
        member_indices = np.asarray(inputs["member_indices"], dtype=np.int64)
        with torch.inference_mode():
            centres = _compute_centres(train_proj, member_indices, counts)
            q_chunks = [model(reps[i : i + 4096].to(device)).cpu() for i in range(0, len(reps), 4096)]
            queries = torch.cat(q_chunks, dim=0)
            distances = _pairwise_distances(queries, centres, cfg.inference.distance_metric)
            if cfg.inference.calling.method == "pvalue":
                train_ecs_raw = [s.split(";") for s in inputs["train_ecs"].tolist()]
                ec_sizes = dict(zip(terms, counts, strict=True))
                bg_distances = _sample_pvalue_background(
                    train_proj,
                    centres,
                    cfg,
                    train_ecs_raw=train_ecs_raw,
                    ec_sizes=ec_sizes,
                )
        training_source = "retrained"

    dist_np = distances.numpy()
    if not np.isfinite(dist_np).all() or np.any(dist_np < 0):
        raise ValueError("Invalid CLEAN distances")

    payload: dict[str, object] = dict(
        ids=inputs["ids"],
        terms=inputs["terms"],
        distances=dist_np,
        training_source=training_source,
        weights_sha256=weights_sha,
        distance_metric=cfg.inference.distance_metric,
        recipe=json.dumps(cfg.model_dump(), sort_keys=True),
    )
    if bg_distances is not None:
        payload["background_distances"] = bg_distances
    np.savez(out / "distances.npz", **payload)


def call_max_separation(
    distances: np.ndarray,
    *,
    top_k: int = 10,
    max_calls: int = 5,
    first_grad: bool = True,
    use_max_grad: bool = False,
) -> np.ndarray:
    """Generalized CLEAN maximum-separation caller matching upstream evaluate.py variants."""
    from .replay import maximum_separation

    if top_k == 10 and max_calls == 5 and first_grad and not use_max_grad:
        return maximum_separation(distances)

    x = np.asarray(distances, dtype=float)
    if x.ndim != 2 or x.shape[1] < top_k or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError(f"Expected at least {top_k} finite, nonnegative distances per row")
    order = x.argsort(kind="stable", axis=1)[:, :top_k]
    top = np.take_along_axis(x, order, axis=1)
    centre = (top[:, 1:].sum(axis=1) + top_k * top[:, -1]) / float((top_k - 1) + top_k)
    gaps = np.abs(np.diff(np.abs(top - centre[:, None]), axis=1))

    if use_max_grad:
        chosen = gaps.argmax(axis=1)
    else:
        above = gaps > gaps.mean(axis=1, keepdims=True)
        has_above = above.any(axis=1)
        if first_grad:
            idx = above.argmax(axis=1)
        else:
            rev = above[:, ::-1].argmax(axis=1)
            idx = (gaps.shape[1] - 1) - rev
        chosen = np.where(has_above, idx, max_calls)

    count = np.where(chosen < max_calls, chosen + 1, 1)
    calls = np.zeros_like(x, dtype=bool)
    np.put_along_axis(calls, order, np.arange(top_k) < count[:, None], axis=1)
    return calls


def call_pvalue(
    distances: np.ndarray,
    background_distances: np.ndarray,
    *,
    p_value: float = 1e-5,
    top_k: int = 10,
) -> np.ndarray:
    """CLEAN empirical background p-value EC caller matching upstream write_pvalue_choices."""
    x = np.asarray(distances, dtype=float)
    bg = np.asarray(background_distances, dtype=float)
    if x.ndim != 2 or bg.ndim != 2 or x.shape[1] != bg.shape[1] or bg.shape[0] < 1:
        raise ValueError("Invalid query or background distance matrix for CLEAN p-value calling")
    if not np.isfinite(x).all() or not np.isfinite(bg).all():
        raise ValueError("Non-finite distances in CLEAN p-value calling")
    k = min(top_k, x.shape[1])
    sorted_bg = np.sort(bg, axis=0)
    threshold = p_value * float(bg.shape[0])
    order = x.argsort(kind="stable", axis=1)[:, :k]
    calls = np.zeros_like(x, dtype=bool)
    for row in range(x.shape[0]):
        for rank_pos in range(k):
            ec_col = int(order[row, rank_pos])
            dist_val = x[row, ec_col]
            bg_rank = int(np.searchsorted(sorted_bg[:, ec_col], dist_val))
            if rank_pos == 0 or bg_rank <= threshold:
                calls[row, ec_col] = True
            else:
                break
    return calls


def _select_ec_calls(data: dict, calling: CleanCallingSpec) -> np.ndarray:
    distances = np.asarray(data["distances"], dtype=float)
    if calling.method == "max_separation":
        return call_max_separation(
            distances,
            top_k=calling.top_k,
            max_calls=calling.max_calls,
            first_grad=calling.first_grad,
            use_max_grad=calling.use_max_grad,
        )
    if calling.method == "pvalue":
        if "background_distances" not in data:
            raise ValueError(
                "distances.npz lacks background_distances for calling.method: pvalue; "
                "re-run predict with calling.method: pvalue"
            )
        return call_pvalue(
            distances,
            data["background_distances"],
            p_value=calling.p_value,
            top_k=calling.top_k,
        )
    if calling.method == "top_k":
        k = min(calling.top_k, distances.shape[1])
        order = distances.argsort(kind="stable", axis=1)[:, :k]
        calls = np.zeros_like(distances, dtype=bool)
        np.put_along_axis(calls, order, True, axis=1)
        return calls
    if calling.method == "distance_threshold":
        calls = distances <= calling.max_distance
        if calling.always_call_top1:
            empty = ~calls.any(axis=1)
            if empty.any():
                nearest = distances[empty].argmin(axis=1)
                calls[np.flatnonzero(empty), nearest] = True
        return calls
    raise ValueError(f"Unsupported CLEAN calling method: {calling.method!r}")


def _flat_f1_variants(pred_bin: np.ndarray, true_bin: np.ndarray) -> dict[str, float]:
    tp = (pred_bin & true_bin).sum(axis=0).astype(np.float64)
    fp = (pred_bin & ~true_bin).sum(axis=0).astype(np.float64)
    fn = (~pred_bin & true_bin).sum(axis=0).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    per_class = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    support = true_bin.sum(axis=0).astype(np.float64)
    weighted = float((per_class * support).sum() / max(support.sum(), 1.0))
    macro = float(per_class[support > 0].mean()) if (support > 0).any() else 0.0
    tp_tot, fp_tot, fn_tot = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_denom = 2.0 * tp_tot + fp_tot + fn_tot
    micro = float(2.0 * tp_tot / micro_denom) if micro_denom > 0 else 0.0
    return {"weighted_f1": weighted, "macro_f1": macro, "micro_f1": micro}


def score(
    root: Path,
    out: Path,
    target: float | None = None,
    cfg=None,
    *,
    released: bool | None = None,
) -> dict:
    from .datasets._convert import sets_to_matrix
    from .metrics import weighted_f1
    from .types import ProteinTermMatrix, TermSpace

    cfg = _coerce_config(cfg)
    use_released = (cfg.inference.weights == "released") if released is None else released
    data = dict(np.load(out / "distances.npz"))
    query_csv = f"{cfg.queries}.csv"
    truth = {
        pid: set(terms)
        for pid, terms, _ in read(root, query_csv, verify_checksums=cfg.features.verify_checksums)
    }
    ids = data["ids"].tolist()
    if ids != list(truth) or data["terms"].tolist() != np.load(out / "inputs.npz")["terms"].tolist():
        raise ValueError("Different query or class order")

    recorded_source = str(data["training_source"]) if "training_source" in data else "released"
    if use_released:
        if recorded_source != "released":
            raise ValueError(f"Expected released CLEAN distances, found {recorded_source!r}")
    else:
        if recorded_source != "retrained":
            raise ValueError(f"Expected retrained CLEAN distances, found {recorded_source!r}")
        meta_path = out / "model.json"
        ckpt_path = out / "model.pth"
        if not meta_path.is_file() or not ckpt_path.is_file():
            raise ValueError("Scoring retrained CLEAN distances requires model.json and model.pth")
        meta = json.loads(meta_path.read_text())
        ckpt_sha = _digest_file(ckpt_path)
        if meta.get("sha256") != ckpt_sha or str(data.get("weights_sha256", "")) != ckpt_sha:
            raise ValueError("CLEAN distances do not match the trained model checkpoint")
        if meta.get("recipe") != _recipe_signature(cfg):
            raise ValueError("Trained CLEAN model configuration differs from the scoring recipe")

    if "distance_metric" in data and str(data["distance_metric"]) != cfg.inference.distance_metric:
        raise ValueError(
            f"Saved distances used distance_metric={str(data['distance_metric'])!r}, "
            f"recipe requested {cfg.inference.distance_metric!r}"
        )

    calls = _select_ec_calls(data, cfg.inference.calling)
    pred = ProteinTermMatrix(ids, TermSpace("clean", data["terms"]), calls)
    space = TermSpace("clean", sorted(set.union(*truth.values())))
    labels = ProteinTermMatrix(ids, space, sets_to_matrix(ids, truth, space.terms), kind="labels")
    selected_pred = pred.select_terms(space, missing="empty")

    wf1 = weighted_f1(selected_pred, labels)["all"]
    extra = _flat_f1_variants(
        selected_pred.matrix.toarray() > 0.5,
        labels.matrix.toarray() > 0.5,
    )
    metric_value = wf1 if cfg.evaluation.metric == "weighted_f1" else extra[cfg.evaluation.metric]

    result = dict(
        source="released" if use_released else "retrained",
        calling_method=cfg.inference.calling.method,
        distance_metric=cfg.inference.distance_metric,
        proteins=len(ids),
        classes=len(space),
        centres=len(data["terms"]),
        mean_calls=float(calls.sum(axis=1).mean()),
        metric=cfg.evaluation.metric,
        weighted_f1=wf1,
        micro_f1=extra["micro_f1"],
        macro_f1=extra["macro_f1"],
    )
    if cfg.evaluation.metric != "weighted_f1":
        result[cfg.evaluation.metric] = metric_value
    if target is not None:
        result["published"] = target
        result["within_tolerance"] = abs(metric_value - target) <= cfg.evaluation.tolerance
    return result
