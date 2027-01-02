"""deepNF multimodal deep autoencoder network fusion and SVM prediction (Gligorijevic et al. 2018).

Reference
---------
Vladimir Gligorijevic, Meet Barot, Richard Bonneau (2018). "deepNF: deep network fusion for
protein function prediction." *Bioinformatics*, 34(22), 3873-3881.
DOI: 10.1093/bioinformatics/bty440
Upstream repository: https://github.com/VGligorijevic/deepNF
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from .mashup import (
    _validate_common_svm_and_replay_params,
    check_training_allowed,
    evaluate_saved_predictions,
    load_aspect_annotations,
    load_multinetwork_inputs,
    minmax_scale_columns,
    prepare_adjacency,
    save_method_outputs,
    select_and_evaluate_svm,
)

MDA_ACTIVATIONS: tuple[str, ...] = ("sigmoid", "relu", "tanh", "elu")
MDA_LOSSES: tuple[str, ...] = ("bce", "mse")
MDA_OPTIMIZERS: tuple[str, ...] = ("sgd", "adam", "adamw")

DEFAULT_PARAMS: dict[str, Any] = {
    "walk_steps": 3,
    "alpha": 0.98,
    "branch_dim": 2000,
    "shared_dims": [],
    "bottleneck_dim": 600,
    "activation": "sigmoid",
    "loss": "bce",
    "noise_factor": 0.5,
    "noise_std": 1.0,
    "epochs": 80,
    "batch_size": 64,
    "learning_rate": 0.01,
    "momentum": 0.9,
    "nesterov": False,
    "weight_decay": 0.0,
    "optimizer": "sgd",
    "valid_fraction": 0.2,
    "patience": 5,
    "min_delta": 0.0001,
    "scale_embeddings": True,
    "svm_kernel": "rbf",
    "svm_c_grid": [0.1, 1.0, 10.0, 100.0],
    "svm_gamma_grid": [0.001, 0.01, 0.1, 1.0],
    "cv_folds": 5,
    "top_k_f1": 3,
    "decision_threshold": 0.5,
    "split": "auto",
    "use_precomputed_embeddings": False,
    "evaluate_only": False,
    "device": "cpu",
    "seed": 123,
}

_MDA_ONLY_KEYS: tuple[str, ...] = (
    "walk_steps",
    "alpha",
    "branch_dim",
    "shared_dims",
    "activation",
    "loss",
    "noise_factor",
    "noise_std",
    "epochs",
    "batch_size",
    "learning_rate",
    "momentum",
    "nesterov",
    "weight_decay",
    "optimizer",
    "valid_fraction",
    "patience",
    "min_delta",
)


def _mda_act(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "relu":
        return F.relu(x)
    if name == "tanh":
        return torch.tanh(x)
    if name == "elu":
        return F.elu(x)
    raise ValueError(f"Unsupported deepNF activation {name!r}; expected one of {MDA_ACTIVATIONS}")


def validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate deepNF configuration keys, types, domains, and no-op combinations."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = sorted(set(raw) - set(DEFAULT_PARAMS))
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {unknown}")
    merged: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULT_PARAMS.items()}
    merged.update(raw)
    _validate_common_svm_and_replay_params(merged, raw, DEFAULT_PARAMS)

    if not isinstance(merged["nesterov"], bool):
        raise ValueError(f"nesterov must be a boolean, got {merged['nesterov']!r}")

    for pos_int in ("walk_steps", "branch_dim", "bottleneck_dim", "epochs", "batch_size"):
        v = merged[pos_int]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{pos_int} must be a positive integer, got {v!r}")

    if isinstance(merged["patience"], bool) or not isinstance(merged["patience"], int) or merged["patience"] < 0:
        raise ValueError("patience must be a non-negative integer")

    sdims = merged["shared_dims"]
    if isinstance(sdims, (str, bytes)) or not isinstance(sdims, Sequence):
        raise ValueError("shared_dims must be a list of positive integers")
    clean_sdims: list[int] = []
    for d in sdims:
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"shared_dims entries must be positive integers, got {d!r}")
        clean_sdims.append(int(d))
    merged["shared_dims"] = clean_sdims

    for fkey in (
        "alpha",
        "noise_factor",
        "noise_std",
        "learning_rate",
        "momentum",
        "weight_decay",
        "valid_fraction",
        "min_delta",
    ):
        v = merged[fkey]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)):
            raise ValueError(f"{fkey} must be a finite number, got {v!r}")
        merged[fkey] = float(v)

    if not (0.0 < merged["alpha"] <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if merged["noise_factor"] < 0.0 or merged["noise_std"] < 0.0:
        raise ValueError("noise_factor and noise_std must be >= 0")
    if merged["learning_rate"] <= 0.0:
        raise ValueError("learning_rate must be > 0")
    if not (0.0 <= merged["momentum"] < 1.0):
        raise ValueError("momentum must lie in [0, 1)")
    if merged["weight_decay"] < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if not (0.0 <= merged["valid_fraction"] < 1.0):
        raise ValueError("valid_fraction must lie in [0, 1)")
    if merged["min_delta"] < 0.0:
        raise ValueError("min_delta must be >= 0")

    if merged["activation"] not in MDA_ACTIVATIONS:
        raise ValueError(f"activation must be one of {MDA_ACTIVATIONS}, got {merged['activation']!r}")
    if merged["loss"] not in MDA_LOSSES:
        raise ValueError(f"loss must be one of {MDA_LOSSES}, got {merged['loss']!r}")
    opt_key = str(merged["optimizer"]).lower()
    if opt_key not in MDA_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {MDA_OPTIMIZERS}, got {merged['optimizer']!r}")
    merged["optimizer"] = opt_key
    if not isinstance(merged["device"], str) or not merged["device"].strip():
        raise ValueError("device must be a non-empty string")

    if opt_key != "sgd":
        if "momentum" in raw and merged["momentum"] != DEFAULT_PARAMS["momentum"]:
            raise ValueError(f"momentum only applies when optimizer='sgd', not {opt_key!r}")
        if "nesterov" in raw and merged["nesterov"]:
            raise ValueError(f"nesterov only applies when optimizer='sgd', not {opt_key!r}")
    elif merged["nesterov"] and merged["momentum"] <= 0.0:
        raise ValueError("nesterov=True requires momentum > 0")

    if merged["use_precomputed_embeddings"]:
        ignored = sorted(
            k for k in _MDA_ONLY_KEYS if k in raw and merged[k] != DEFAULT_PARAMS[k]
        )
        if ignored:
            raise ValueError(
                f"use_precomputed_embeddings=True skips RWR/MDA fitting and cannot apply {ignored}"
            )
    return merged

LIMITATIONS: tuple[str, ...] = (
    "Transductive single-species representation: the Multimodal Deep Autoencoder (MDA) takes "
    "n-dimensional PPMI profiles over the fixed node set, so unseen proteins cannot be embedded inductively.",
    "Dense PPMI preprocessing scales as O(M * n^2) memory for M networks over n proteins.",
    "Unfiltered STRING channels (such as textmining or database) share pathway/literature edges across "
    "train and test proteins during unsupervised MDA training and SVM evaluation unless pre-filtered.",
    "Upstream RWR recurrence P <- alpha * P * A_hat + (1 - alpha) * I uses alpha=0.98 as the walk "
    "continuation weight (restart probability 0.02), despite paper Section 4.1 prose calling alpha restart.",
    "Per-term One-vs-Rest SVMs predict labels independently without GO DAG hierarchy constraints, and "
    "upstream trapezoidal PR integration caps a term with P test positives at (P-1)/P.",
)


def scale_similarity_matrix(mat: np.ndarray) -> np.ndarray:
    """Zero diagonal, place unit self-loops on zero-sum columns, and scale rows by column sums.

    Matches ``_scaleSimMat`` in ``VGligorijevic/deepNF/preprocessing/_preprocessing.py`` exactly.
    """
    a = np.asarray(mat, dtype=np.float64).copy()
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"Expected non-empty square matrix, got shape {a.shape}")
    np.fill_diagonal(a, 0.0)
    col_zero = a.sum(axis=0) == 0.0
    if np.any(col_zero):
        a[col_zero, col_zero] = 1.0
    col_sum = a.sum(axis=0)
    return a / col_sum[:, None]


def rwr(
    adj: np.ndarray | sp.spmatrix,
    walk_steps: int = 3,
    alpha: float = 0.98,
) -> np.ndarray:
    """Finite-horizon Random Walk with Restart co-occurrence matrix matching ``deepNF`` ``RWR``.

    Computes ``M = sum_{t=1}^{walk_steps} P^(t)`` where ``P^(0) = I`` and
    ``P^(t) = alpha * P^(t-1) @ A_hat + (1 - alpha) * I``.
    """
    if walk_steps < 1:
        raise ValueError(f"walk_steps must be >= 1, got {walk_steps}")
    if not (0.0 < alpha <= 1.0) or not np.isfinite(alpha):
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    sym, _, _ = prepare_adjacency(adj)
    a_hat = scale_similarity_matrix(sym)
    n = a_hat.shape[0]
    p0 = np.eye(n, dtype=np.float64)
    p = p0.copy()
    accum = np.zeros((n, n), dtype=np.float64)
    w = float(alpha)
    for _ in range(int(walk_steps)):
        p = w * (p @ a_hat) + (1.0 - w) * p0
        accum += p
    return accum


def ppmi_matrix(cooccurrence: np.ndarray) -> np.ndarray:
    """Positive Pointwise Mutual Information matrix matching ``deepNF`` ``PPMI_matrix``."""
    m = scale_similarity_matrix(cooccurrence)
    col = m.sum(axis=0, keepdims=True)
    row = m.sum(axis=1, keepdims=True)
    total = float(col.sum())
    denom = row @ col
    ratio = np.zeros_like(m, dtype=np.float64)
    valid = (m > 0.0) & (denom > 0.0)
    np.divide(total * m, denom, out=ratio, where=valid)
    ppmi = np.zeros_like(m, dtype=np.float64)
    pos = valid & (ratio > 1.0)
    ppmi[pos] = np.log(ratio[pos])
    return ppmi


def preprocess_networks(
    adjacencies: Sequence[np.ndarray | sp.spmatrix],
    *,
    walk_steps: int = 3,
    alpha: float = 0.98,
) -> list[np.ndarray]:
    """Convert raw interaction adjacencies to column-wise [0, 1]-scaled RWR-PPMI matrices."""
    if not adjacencies:
        raise ValueError("Expected at least one network adjacency matrix")
    out: list[np.ndarray] = []
    n0: int | None = None
    for adj in adjacencies:
        cooc = rwr(adj, walk_steps=walk_steps, alpha=alpha)
        if n0 is None:
            n0 = cooc.shape[0]
        elif cooc.shape != (n0, n0):
            raise ValueError("All networks must have identical node dimension")
        ppmi = ppmi_matrix(cooc)
        out.append(minmax_scale_columns(ppmi).astype(np.float32))
    return out


class MultimodalAutoencoder(nn.Module):
    """deepNF Multimodal Deep Autoencoder (MDA) for M >= 1 network PPMI profiles.

    For ``M > 1``, each network ``j`` passes through its own sigmoid encoder layer of width
    ``branch_dim``, all ``M`` branch encodings are concatenated into width ``M * branch_dim``,
    mapped through optional ``shared_dims`` into the shared sigmoid ``bottleneck_dim`` layer,
    and symmetrically decoded back to ``M`` sigmoid reconstructions in ``(0, 1)^n``.
    For ``M == 1``, reduces to the single-network deep autoencoder (``build_AE`` in ``deepNF.py``).
    """

    def __init__(
        self,
        n_nodes: int,
        n_networks: int,
        *,
        branch_dim: int = 2000,
        shared_dims: Sequence[int] = (),
        bottleneck_dim: int = 600,
        activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        if n_nodes < 1 or n_networks < 1:
            raise ValueError("n_nodes and n_networks must be >= 1")
        if branch_dim < 1 or bottleneck_dim < 1 or any(int(d) < 1 for d in shared_dims):
            raise ValueError("All autoencoder layer dimensions must be >= 1")
        if activation not in MDA_ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation!r}; expected one of {MDA_ACTIVATIONS}")

        self.n_nodes = int(n_nodes)
        self.n_networks = int(n_networks)
        self.branch_dim = int(branch_dim)
        self.shared_dims = [int(d) for d in shared_dims]
        self.bottleneck_dim = int(bottleneck_dim)
        self.activation = str(activation)

        self.branch_encoders = nn.ModuleList(
            [nn.Linear(self.n_nodes, self.branch_dim) for _ in range(self.n_networks)]
        )
        concat_dim = self.n_networks * self.branch_dim

        enc_widths = [concat_dim, *self.shared_dims]
        self.shared_encoders = nn.ModuleList(
            [nn.Linear(enc_widths[i], enc_widths[i + 1]) for i in range(len(enc_widths) - 1)]
        )
        self.bottleneck = nn.Linear(enc_widths[-1], self.bottleneck_dim)

        dec_widths = [self.bottleneck_dim, *reversed(self.shared_dims)]
        self.shared_decoders = nn.ModuleList(
            [nn.Linear(dec_widths[i], dec_widths[i + 1]) for i in range(len(dec_widths) - 1)]
        )

        if self.n_networks > 1:
            self.concat_decoder: nn.Linear | None = nn.Linear(dec_widths[-1], concat_dim)
            self.branch_decoders: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(concat_dim, self.branch_dim) for _ in range(self.n_networks)]
            )
        else:
            self.concat_decoder = None
            self.branch_decoders = nn.ModuleList([nn.Linear(dec_widths[-1], self.branch_dim)])

        self.output_layers = nn.ModuleList(
            [nn.Linear(self.branch_dim, self.n_nodes) for _ in range(self.n_networks)]
        )

    def encode(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return shared bottleneck embeddings of shape ``(batch, bottleneck_dim)``."""
        if len(inputs) != self.n_networks:
            raise ValueError(f"Expected {self.n_networks} network tensors, got {len(inputs)}")
        branches = [_mda_act(layer(x), self.activation) for layer, x in zip(self.branch_encoders, inputs, strict=True)]
        hidden = branches[0] if self.n_networks == 1 else torch.cat(branches, dim=-1)
        for layer in self.shared_encoders:
            hidden = _mda_act(layer(hidden), self.activation)
        return _mda_act(self.bottleneck(hidden), self.activation)

    def decode(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Decode bottleneck embeddings into per-network PPMI reconstructions in ``(0, 1)``."""
        hidden = z
        for layer in self.shared_decoders:
            hidden = _mda_act(layer(hidden), self.activation)
        if self.concat_decoder is not None:
            hidden = _mda_act(self.concat_decoder(hidden), self.activation)
        assert self.branch_decoders is not None
        outputs: list[torch.Tensor] = []
        for dec_layer, out_layer in zip(self.branch_decoders, self.output_layers, strict=True):
            h_j = _mda_act(dec_layer(hidden), self.activation)
            outputs.append(torch.sigmoid(out_layer(h_j)))
        return outputs

    def forward(self, inputs: Sequence[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        z = self.encode(inputs)
        return self.decode(z), z


def train_autoencoder(
    ppmi_matrices: Sequence[np.ndarray],
    *,
    branch_dim: int = 2000,
    shared_dims: Sequence[int] = (),
    bottleneck_dim: int = 600,
    activation: str = "sigmoid",
    loss_name: str = "bce",
    noise_factor: float = 0.5,
    noise_std: float = 1.0,
    epochs: int = 80,
    batch_size: int = 64,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    nesterov: bool = False,
    weight_decay: float = 0.0,
    optimizer_name: str = "sgd",
    valid_fraction: float = 0.2,
    patience: int = 5,
    min_delta: float = 0.0001,
    device: str = "cpu",
    seed: int = 123,
) -> tuple[np.ndarray, MultimodalAutoencoder, dict[str, float | int]]:
    """Train the denoising MDA on [0, 1]-scaled PPMI matrices and extract bottleneck embeddings."""
    check_training_allowed()
    if not ppmi_matrices:
        raise ValueError("Expected at least one PPMI matrix")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if noise_factor < 0.0 or noise_std < 0.0:
        raise ValueError("noise_factor and noise_std must be non-negative")
    if not (0.0 <= valid_fraction < 1.0):
        raise ValueError("valid_fraction must lie in [0, 1)")
    if loss_name not in MDA_LOSSES:
        raise ValueError(f"Unsupported loss {loss_name!r}; expected one of {MDA_LOSSES}")

    n_nodes = ppmi_matrices[0].shape[0]
    n_nets = len(ppmi_matrices)
    if any(m.shape != (n_nodes, n_nodes) for m in ppmi_matrices):
        raise ValueError("All PPMI matrices must have shape (n_nodes, n_nodes)")

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)

    model = MultimodalAutoencoder(
        n_nodes=n_nodes,
        n_networks=n_nets,
        branch_dim=branch_dim,
        shared_dims=shared_dims,
        bottleneck_dim=bottleneck_dim,
        activation=activation,
    ).to(dev)

    opt_key = optimizer_name.lower()
    if opt_key == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(learning_rate),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            weight_decay=float(weight_decay),
        )
    elif opt_key == "adam":
        opt = torch.optim.Adam(
            model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
    elif opt_key == "adamw":
        opt = torch.optim.AdamW(
            model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
    else:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; expected one of {MDA_OPTIMIZERS}")

    clean = [np.clip(np.asarray(m, dtype=np.float32), 0.0, 1.0) for m in ppmi_matrices]
    noisy = [
        np.clip(
            m + float(noise_factor) * rng.normal(0.0, float(noise_std), size=m.shape).astype(np.float32),
            0.0,
            1.0,
        )
        for m in clean
    ]

    perm = rng.permutation(n_nodes)
    n_val = int(round(n_nodes * float(valid_fraction))) if n_nodes >= 5 and valid_fraction > 0.0 else 0
    if 0 < n_val < n_nodes:
        val_rows = perm[:n_val]
        train_rows = perm[n_val:]
    else:
        val_rows = np.empty(0, dtype=np.int64)
        train_rows = perm

    clean_tensors = [torch.as_tensor(m, dtype=torch.float32, device=dev) for m in clean]
    noisy_tensors = [torch.as_tensor(m, dtype=torch.float32, device=dev) for m in noisy]

    def recon_loss_sum(recons: Sequence[torch.Tensor], targets: Sequence[torch.Tensor]) -> torch.Tensor:
        if loss_name == "mse":
            losses = [F.mse_loss(r_j, t_j, reduction="mean") for r_j, t_j in zip(recons, targets, strict=True)]
        else:
            losses = [
                F.binary_cross_entropy(r_j, t_j, reduction="mean")
                for r_j, t_j in zip(recons, targets, strict=True)
            ]
        return torch.stack(losses).sum()

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    initial_loss: float | None = None
    final_train_loss = 0.0
    epochs_ran = 0

    for _epoch in range(int(epochs)):
        epochs_ran += 1
        model.train()
        order = train_rows[rng.permutation(len(train_rows))]
        total_loss = 0.0
        total_items = 0
        for start in range(0, len(order), int(batch_size)):
            batch_idx = torch.as_tensor(order[start : start + int(batch_size)], dtype=torch.long, device=dev)
            x_noisy = [t[batch_idx] for t in noisy_tensors]
            x_clean = [t[batch_idx] for t in clean_tensors]
            opt.zero_grad(set_to_none=True)
            recons, _ = model(x_noisy)
            loss = recon_loss_sum(recons, x_clean)
            loss.backward()
            opt.step()
            bs = int(batch_idx.numel())
            total_loss += float(loss.item()) * bs
            total_items += bs

        final_train_loss = total_loss / max(total_items, 1)
        if initial_loss is None:
            initial_loss = final_train_loss

        if len(val_rows) > 0:
            model.eval()
            with torch.no_grad():
                val_idx = torch.as_tensor(val_rows, dtype=torch.long, device=dev)
                v_recons, _ = model([t[val_idx] for t in noisy_tensors])
                monitored = float(recon_loss_sum(v_recons, [t[val_idx] for t in clean_tensors]).item())
        else:
            monitored = final_train_loss

        if monitored < best_loss - float(min_delta):
            best_loss = monitored
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        chunks: list[np.ndarray] = []
        for start in range(0, n_nodes, max(int(batch_size), 1)):
            sl = slice(start, min(start + int(batch_size), n_nodes))
            z_chunk = model.encode([t[sl] for t in clean_tensors])
            chunks.append(z_chunk.cpu().numpy())
        embeddings = np.vstack(chunks).astype(np.float64)

    stats: dict[str, float | int] = {
        "epochs_trained": int(epochs_ran),
        "initial_train_loss": float(initial_loss if initial_loss is not None else final_train_loss),
        "final_train_loss": float(final_train_loss),
        "best_monitored_loss": float(best_loss if np.isfinite(best_loss) else final_train_loss),
        "autoencoder_train_nodes": int(len(train_rows)),
        "autoencoder_valid_nodes": int(len(val_rows)),
    }
    return embeddings, model, stats


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run deepNF RWR+PPMI preprocessing, MDA fusion, and multi-label SVM prediction."""
    started = time.time()
    root_path, out_path = Path(root), Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_cfg = dict(config or {})
    params = validate_params(raw_cfg)

    if bool(params["evaluate_only"]):
        return evaluate_saved_predictions(
            root_path,
            out_path,
            aspect,
            method_name="deepnf",
            params=params,
            limitations=LIMITATIONS,
            started=started,
        )

    check_training_allowed()

    ae_stats: dict[str, float | int] | None = None
    if bool(params["use_precomputed_embeddings"]):
        emb_file = root_path / "embeddings.npz"
        with np.load(emb_file, allow_pickle=False) as z:
            proteins = [str(p) for p in z["proteins"].tolist()]
            embeddings = np.asarray(z["embeddings"], dtype=np.float64)
            network_names = (
                [str(n) for n in z["network_names"].tolist()]
                if "network_names" in z
                else ["precomputed"]
            )
        if "bottleneck_dim" in raw_cfg and embeddings.shape[1] != int(params["bottleneck_dim"]):
            raise ValueError(
                f"Configured bottleneck_dim={params['bottleneck_dim']} does not match precomputed embeddings width {embeddings.shape[1]}"
            )
        edges_by_net: dict[str, int] = {}
        isolated_by_net: dict[str, int] = {}
    else:
        net_data = load_multinetwork_inputs(root_path)
        proteins = net_data.proteins
        network_names = net_data.network_names
        edges_by_net = {}
        isolated_by_net = {}
        for name, mat in zip(network_names, net_data.adjacencies, strict=True):
            _, n_edges, n_iso = prepare_adjacency(mat)
            edges_by_net[name] = int(n_edges)
            isolated_by_net[name] = int(n_iso)

        ppmi_list = preprocess_networks(
            net_data.adjacencies,
            walk_steps=int(params["walk_steps"]),
            alpha=float(params["alpha"]),
        )
        embeddings, _, ae_stats = train_autoencoder(
            ppmi_list,
            branch_dim=int(params["branch_dim"]),
            shared_dims=[int(d) for d in params["shared_dims"]],
            bottleneck_dim=int(params["bottleneck_dim"]),
            activation=str(params["activation"]),
            loss_name=str(params["loss"]),
            noise_factor=float(params["noise_factor"]),
            noise_std=float(params["noise_std"]),
            epochs=int(params["epochs"]),
            batch_size=int(params["batch_size"]),
            learning_rate=float(params["learning_rate"]),
            momentum=float(params["momentum"]),
            nesterov=bool(params["nesterov"]),
            weight_decay=float(params["weight_decay"]),
            optimizer_name=str(params["optimizer"]),
            valid_fraction=float(params["valid_fraction"]),
            patience=int(params["patience"]),
            min_delta=float(params["min_delta"]),
            device=str(params["device"]),
            seed=int(params["seed"]),
        )

    scaled_embeddings = (
        minmax_scale_columns(embeddings) if bool(params["scale_embeddings"]) else embeddings.copy()
    )
    annot = load_aspect_annotations(root_path, aspect, proteins)
    svm_result = select_and_evaluate_svm(
        scaled_embeddings,
        proteins,
        annot,
        kernel=str(params["svm_kernel"]),
        c_grid=[float(c) for c in params["svm_c_grid"]],
        gamma_grid=[float(g) for g in params["svm_gamma_grid"]],
        cv_folds=int(params["cv_folds"]),
        top_k_f1=int(params["top_k_f1"]),
        split_mode=str(params["split"]),
        seed=int(params["seed"]),
    )

    summary: dict[str, Any] = {
        "method": "deepnf",
        "protocol": "reference",
        "aspect": str(aspect),
        "mode": (
            "precomputed_embeddings_svm"
            if bool(params["use_precomputed_embeddings"])
            else "train_and_predict"
        ),
        "split_mode": str(svm_result["split_mode"]),
        "embedding_mode": (
            "precomputed"
            if bool(params["use_precomputed_embeddings"])
            else ("ae" if len(network_names) == 1 else "mda")
        ),
        "embedding_dim": int(embeddings.shape[1]),
        "counts": {
            "proteins": int(len(proteins)),
            "networks": int(len(network_names)),
            "edges_per_network": edges_by_net,
            "isolated_nodes_per_network": isolated_by_net,
            "terms": int(len(annot.terms)),
            "fitted_terms": int(svm_result["fitted_terms"]),
            "train_proteins": int(svm_result["train_count"]),
            "valid_proteins": int(svm_result["valid_count"]),
            "test_proteins": int(svm_result["test_count"]),
            "annotations_total": int(annot.labels.sum()),
        },
        "params": params,
        "selected_svm": svm_result["selected_svm"],
        "metrics": svm_result["metrics"],
        "artifacts": ["embeddings.npz", "predictions.npz", "scores.json"],
        "elapsed_seconds": float(time.time() - started),
        "limitations": list(LIMITATIONS),
    }
    if ae_stats is not None:
        summary["autoencoder"] = ae_stats
    if "oof_metrics" in svm_result:
        summary["oof_metrics"] = svm_result["oof_metrics"]

    save_method_outputs(
        out_path,
        proteins=proteins,
        network_names=network_names,
        embeddings=embeddings,
        scaled_embeddings=scaled_embeddings,
        terms=annot.terms,
        svm_result=svm_result,
        summary=summary,
    )
    return summary
