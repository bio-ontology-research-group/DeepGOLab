"""PFresGO protocol: declarative data preparation, cross-attention training, inference and scoring."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

BASE = "nrPDB-GO_2019.06.18_"
CHECKSUMS = {
    BASE + "annot.tsv": "0102ee3119eca752f0c5fa397e694e1c881865c0f2b8413b3e7bcc152bf1af75",
    BASE + "sequences.fasta": "35b1e38a98a21d39725eecd7d0fbbec4ac9cd7c20ddd41c689958d58a26cc719",
    BASE + "test.csv": "0040f604ddb7e6cb4b05436e1956d5fe91a1a68067a5dfc13a8932eb4bdf6e49",
    BASE + "train.txt": "07665d1e4eb31618c373fd963943c92df6be7ce91303f2d68125b03e4b2be792",
    BASE + "valid.txt": "3cb56979605cc4b06c424c686bc957bb77c0907346c4cf00ebfa74dc592ae775",
    BASE + "test.txt": "662d9f86e41c738f605212dc682477d0bd9b427187250bc9626142c5742c3362",
    "label-embedding-128.npy": "b21b6b7be823caa940016f49515a9d7ca23c3810a35d632a2457ca295ce60dfd",
    "go-basic.obo": "fdd73677e8c9e9b4be2d179dc07727c492b2d07aa2a34ad73ea09747130b20c9",
    "per_protein_embeddings.h5": "0149cd585df29c5d227ddbbc6d0d411b5eb43d99fa838adcf2a2ecd04aae1782",
    "MF_PFresGO_best_train_model.h5": "691584e0275e76bddd3c4e0532bc81ec9371620e5e631cad0e989af5cac53923",
    "CC_PFresGO_best_train_model.h5": "81e8a05a2c33993ad54de3c5c1fc7acfc3a6a1d9534f1498e80ed4219e71e59c",
    "BP_PFresGO_best_train_model.h5": "3fe1137ce98559da3f8c11826d43e17bf0b53d4989af2bbcbb41600023cd1586",
}
ALPHABET = "-DGULNTKHYWCPVSOIEFXQABZRM"
ASPECTS = ("mf", "bp", "cc")
DEFAULT_RELATIONS = (
    "is_a",
    "part_of",
    "regulates",
    "positively_regulates",
    "negatively_regulates",
)
RELEASED_LAYERS = {"mf": 2, "bp": 1, "cc": 2}


def _check_relpath(value: str, field_name: str) -> str:
    if not value or value.strip() != value:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{field_name} must be a safe relative path without '..'")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PFresGOFeaturesSpec(_StrictModel):
    sequences_file: str = BASE + "sequences.fasta"
    annotations_file: str = BASE + "annot.tsv"
    ontology_file: str = "go-basic.obo"
    alphabet: str = ALPHABET
    residue_source: Literal["per_residue", "per_protein", "sequence_only"] = "per_residue"
    residue_embeddings_file: str = "per_residue_embeddings.h5"
    protein_embeddings_file: str = "per_protein_embeddings.h5"
    embedding_key_suffix: str = " nrPDB"
    residue_dim: PositiveInt = 1024
    label_embedding_source: Literal["precomputed", "ontology_svd", "random_init"] = "precomputed"
    label_embeddings_file: str = "label-embedding-128.npy"
    verify_checksums: bool = True

    @model_validator(mode="after")
    def _validate_features(self):
        for fname in (
            "sequences_file",
            "annotations_file",
            "ontology_file",
            "residue_embeddings_file",
            "protein_embeddings_file",
            "label_embeddings_file",
        ):
            _check_relpath(getattr(self, fname), fname)
        if len(self.alphabet) < 2 or len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("features.alphabet must contain at least 2 distinct characters")
        return self


class PFresGOSplitSpec(_StrictModel):
    train_file: str = BASE + "train.txt"
    valid_file: str = BASE + "valid.txt"
    test_file: str = BASE + "test.csv"
    test_cutoff: Literal["<30%", "<40%", "<50%", "<70%", "<95%", "all"] = "<95%"

    @model_validator(mode="after")
    def _validate_paths(self):
        for fname in ("train_file", "valid_file", "test_file"):
            _check_relpath(getattr(self, fname), fname)
        return self


class PFresGOModelSpec(_StrictModel):
    hidden_size: PositiveInt = 128
    num_layers: PositiveInt | dict[Literal["mf", "bp", "cc"], PositiveInt] = Field(
        default_factory=lambda: dict(RELEASED_LAYERS)
    )
    num_heads: PositiveInt = 8
    dff: PositiveInt = 1024
    encoder_dims: list[PositiveInt] = Field(default_factory=lambda: [1024, 256])
    embed_dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    decoder_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    activation: Literal["relu", "gelu", "elu"] = "relu"
    learn_queries: bool = False
    use_dense_output: bool = True

    @model_validator(mode="after")
    def _validate_model(self):
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"model.hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        if isinstance(self.num_layers, dict) and set(self.num_layers) != set(ASPECTS):
            raise ValueError("model.num_layers mapping must specify mf, bp and cc")
        return self

    def layers_for(self, aspect: str) -> int:
        if isinstance(self.num_layers, dict):
            return int(self.num_layers[aspect])
        return int(self.num_layers)


class PFresGOTrainingSpec(_StrictModel):
    enabled: bool = False
    pretrain_autoencoder_epochs: int = Field(default=0, ge=0)
    autoencoder_batch_size: PositiveInt = 256
    autoencoder_lr: PositiveFloat = 1e-4
    loss: Literal["bce", "focal"] = "bce"
    focal_gamma: PositiveFloat = 2.0
    optimizer: Literal["adam", "adamw"] = "adam"
    learning_rate: PositiveFloat = 1e-4
    betas: list[float] = Field(default_factory=lambda: [0.95, 0.95], min_length=2, max_length=2)
    weight_decay: float = Field(default=0.0, ge=0.0)
    batch_size: PositiveInt = 32
    epochs: PositiveInt = 100
    patience: PositiveInt = 5
    selection_metric: Literal["val_loss", "val_fmax"] = "val_loss"
    max_len: PositiveInt | None = 1000
    seed: int = 42

    @model_validator(mode="after")
    def _validate_betas(self):
        if any(b <= 0.0 or b >= 1.0 for b in self.betas):
            raise ValueError("training.betas must lie strictly in (0, 1)")
        return self


class PFresGOInferenceSpec(_StrictModel):
    weights: Literal["released", "trained"] = "released"
    batch_size: PositiveInt = 16
    propagate: bool = False


class PFresGOEvaluationSpec(_StrictModel):
    metric: Literal["pfresgo_fmax", "cafa_fmax"] = "pfresgo_fmax"
    ontology_relations: list[
        Literal[
            "is_a",
            "part_of",
            "regulates",
            "positively_regulates",
            "negatively_regulates",
            "has_part",
            "occurs_in",
        ]
    ] = Field(default_factory=lambda: list(DEFAULT_RELATIONS), min_length=1)
    tolerance: PositiveFloat = 0.005


def validate_pfresgo_recipe(spec) -> None:
    """Validate cross-section consistency on PFresGORecipe."""
    if spec.batch_size is not None:
        if "batch_size" in spec.inference.model_fields_set and spec.inference.batch_size != spec.batch_size:
            raise ValueError("Conflicting top-level batch_size and inference.batch_size")
        spec.inference.batch_size = spec.batch_size

    if spec.training.enabled:
        if "weights" in spec.inference.model_fields_set and spec.inference.weights == "released":
            raise ValueError("Cannot combine training.enabled: true with inference.weights: released")
        spec.inference.weights = "trained"
    else:
        if spec.inference.weights != "released":
            raise ValueError("inference.weights: trained requires training.enabled: true")

    if spec.features.label_embedding_source == "random_init" and not spec.model.learn_queries:
        raise ValueError("features.label_embedding_source: random_init requires model.learn_queries: true")

    if spec.features.residue_source == "sequence_only" and spec.training.pretrain_autoencoder_epochs > 0:
        raise ValueError("Autoencoder pretraining requires residue or protein PLM embeddings")

    if spec.benchmark == "pfresgo-nrpdb":
        if spec.protocol != "nrpdb95":
            raise ValueError("Benchmark pfresgo-nrpdb requires protocol: nrpdb95")
        if spec.split.test_cutoff != "<95%":
            raise ValueError(
                "Benchmark pfresgo-nrpdb targets the <95% test cutoff; set benchmark: null for other cutoffs"
            )

    if spec.inference.weights == "released":
        errors: list[str] = []
        if spec.features.alphabet != ALPHABET:
            errors.append("features.alphabet")
        if spec.features.residue_source != "per_residue":
            errors.append("features.residue_source")
        if spec.features.residue_dim != 1024:
            errors.append("features.residue_dim")
        if spec.features.label_embedding_source != "precomputed":
            errors.append("features.label_embedding_source")
        if spec.model.hidden_size != 128:
            errors.append("model.hidden_size")
        if spec.model.num_heads != 8:
            errors.append("model.num_heads")
        if spec.model.dff != 1024:
            errors.append("model.dff")
        if list(spec.model.encoder_dims) != [1024, 256]:
            errors.append("model.encoder_dims")
        if spec.model.activation != "relu":
            errors.append("model.activation")
        if not spec.model.use_dense_output:
            errors.append("model.use_dense_output")
        for a, expected_depth in RELEASED_LAYERS.items():
            if spec.model.layers_for(a) != expected_depth:
                errors.append(f"model.num_layers[{a}]")
        if errors:
            joined = ", ".join(errors)
            raise ValueError(
                "Released PFresGO checkpoints have fixed architecture; "
                f"set training.enabled: true to change {joined}"
            )


class PFresGOConfig(_StrictModel):
    protocol: Literal["nrpdb95", "custom"] = "nrpdb95"
    batch_size: PositiveInt | None = None
    features: PFresGOFeaturesSpec = Field(default_factory=PFresGOFeaturesSpec)
    split: PFresGOSplitSpec = Field(default_factory=PFresGOSplitSpec)
    model: PFresGOModelSpec = Field(default_factory=PFresGOModelSpec)
    training: PFresGOTrainingSpec = Field(default_factory=PFresGOTrainingSpec)
    inference: PFresGOInferenceSpec = Field(default_factory=PFresGOInferenceSpec)
    evaluation: PFresGOEvaluationSpec = Field(default_factory=PFresGOEvaluationSpec)
    benchmark: str | None = None

    @model_validator(mode="after")
    def _validate(self):
        validate_pfresgo_recipe(self)
        return self


def _coerce_config(cfg=None) -> PFresGOConfig:
    if cfg is None:
        return PFresGOConfig()
    if isinstance(cfg, PFresGOConfig):
        return cfg
    if isinstance(cfg, int):
        return PFresGOConfig(batch_size=cfg)
    if isinstance(cfg, BaseModel):
        data = cfg.model_dump()
        data.pop("method", None)
        return PFresGOConfig.model_validate(data)
    if isinstance(cfg, dict):
        data = dict(cfg)
        data.pop("method", None)
        return PFresGOConfig.model_validate(data)
    raise TypeError(f"Unsupported PFresGO configuration type: {type(cfg)!r}")


def _data_folder(root: Path) -> Path:
    datasets = root / "Datasets"
    return datasets if datasets.is_dir() else root


def _digest_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path: Path, *, verify_checksums: bool = True) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    if verify_checksums:
        expected = CHECKSUMS.get(path.name)
        if expected is None:
            raise ValueError(
                f"No pinned PFresGO checksum for {path.name}; "
                "set features.verify_checksums: false for custom files"
            )
        if _digest_file(path) != expected:
            raise ValueError(f"Unexpected PFresGO file {path.name}")
    return path


def _read_id_list(path: Path) -> list[str]:
    ids = [line.strip().split(",")[0] for line in path.read_text().splitlines() if line.strip()]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Expected non-empty unique protein IDs in {path.name}")
    return ids


def test_ids(
    folder: Path,
    *,
    cutoff: str = "<95%",
    test_file: str = BASE + "test.csv",
    verify_checksums: bool = True,
) -> list[str]:
    path = checked(folder / test_file, verify_checksums=verify_checksums)
    if path.suffix == ".txt":
        return _read_id_list(path)
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "PDB-chain" not in reader.fieldnames:
            raise ValueError(f"Missing PDB-chain header in {path.name}")
        if cutoff != "all" and cutoff not in reader.fieldnames:
            raise ValueError(f"Cutoff column {cutoff!r} not found in {path.name}")
        ids = [r["PDB-chain"] for r in reader if cutoff == "all" or r[cutoff] == "1"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Unexpected PFresGO test set")
    if verify_checksums and test_file == BASE + "test.csv" and cutoff == "<95%" and len(ids) != 3416:
        raise ValueError("Unexpected PFresGO test set")
    return ids


def annotations(
    folder: Path,
    aspect: str,
    ids=None,
    *,
    annot_file: str = BASE + "annot.tsv",
    verify_checksums: bool = True,
):
    i = ASPECTS.index(aspect)
    path = checked(folder / annot_file, verify_checksums=verify_checksums)
    with path.open() as f:
        rows = csv.reader(f, delimiter="\t")
        header = [next(rows) for _ in range(13)]
        terms = [t for t in header[4 * i + 1] if t]
        if not terms or len(set(terms)) != len(terms):
            raise ValueError(f"Invalid GO vocabulary for {aspect} in {path.name}")
        if ids is None:
            return terms
        wanted = set(ids)
        truth = {r[0]: set(r[i + 1].split(",")) - {""} for r in rows if r and r[0] in wanted}
    if set(truth) != wanted:
        missing = sorted(wanted - set(truth))[:5]
        raise ValueError(f"Missing labels for proteins: {missing}")
    all_assigned = set().union(*truth.values()) if truth else set()
    if not all_assigned <= set(terms):
        raise ValueError("Missing labels or inconsistent vocabulary")
    return terms, truth


def _read_fasta(path: Path, alphabet: str) -> dict[str, str]:
    seq: dict[str, str] = {}
    key: str | None = None
    chunks: list[str] = []
    with path.open() as f:
        for line in f:
            if line.startswith(">"):
                if key is not None:
                    seq[key] = "".join(chunks)
                key = line[1:].split()[0]
                if key in seq:
                    raise ValueError(f"Duplicate FASTA identifier {key}")
                chunks = []
            elif key is not None:
                chunks.append(line.strip().upper())
        if key is not None:
            seq[key] = "".join(chunks)
    return seq


def _validate_sequences(seq_map: dict[str, str], ids: list[str], alphabet: str) -> list[str]:
    allowed = set(alphabet)
    missing = [k for k in ids if k not in seq_map]
    if missing:
        raise ValueError(f"Missing FASTA sequences for proteins: {missing[:5]}")
    sequences = [seq_map[k] for k in ids]
    if any(not s or "-" in s or (set(s) - allowed) for s in sequences):
        raise ValueError("Unexpected residue")
    return sequences


def _compute_label_embeddings(folder: Path, terms: list[str], cfg: PFresGOConfig) -> np.ndarray:
    width = cfg.model.hidden_size
    source = cfg.features.label_embedding_source
    if source == "precomputed":
        path = folder / cfg.features.label_embeddings_file
        if path.suffix == ".npz":
            checked(path, verify_checksums=False)
            with np.load(path, allow_pickle=False) as archive:
                saved_terms = archive["terms"].tolist()
                mat = np.asarray(archive["vectors"], dtype=np.float32)
            if mat.ndim != 2 or len(saved_terms) != mat.shape[0]:
                raise ValueError("Invalid label embeddings .npz layout")
            mapping = dict(zip(saved_terms, mat, strict=True))
            missing = [t for t in terms if t not in mapping]
            if missing:
                raise ValueError(f"Missing precomputed label embeddings for terms: {missing[:5]}")
            labels = np.asarray([mapping[t] for t in terms], dtype=np.float32)
        elif cfg.features.verify_checksums and path.name in CHECKSUMS:
            checked(path, verify_checksums=True)
            vectors = np.load(path, allow_pickle=True).item()
            missing = [t for t in terms if t not in vectors]
            if missing:
                raise ValueError(f"Missing precomputed label embeddings for terms: {missing[:5]}")
            labels = np.asarray([vectors[t] for t in terms], dtype=np.float32)
        else:
            if not path.is_file():
                raise FileNotFoundError(path)
            try:
                raw = np.load(path, allow_pickle=False)
            except ValueError as exc:
                raise ValueError(
                    "Custom precomputed label embeddings must use safe .npz (terms, vectors) "
                    "or numeric .npy without Python pickle"
                ) from exc
            labels = np.asarray(raw, dtype=np.float32)
        if labels.shape != (len(terms), width) or not np.isfinite(labels).all():
            raise ValueError("Unexpected label embeddings")
        return labels

    if source == "ontology_svd":
        from .ontology import Ontology

        obo_path = checked(
            folder / cfg.features.ontology_file, verify_checksums=cfg.features.verify_checksums
        )
        ont = Ontology.load(obo_path, relations=tuple(cfg.evaluation.ontology_relations))
        ancestor_sets = []
        vocab: set[str] = set()
        for t in terms:
            resolved = ont.resolve(t)
            if resolved is None:
                raise ValueError(f"Unknown or obsolete GO term {t!r}")
            anc = ont.ancestors(resolved, reflexive=True)
            ancestor_sets.append(anc)
            vocab.update(anc)
        ordered_anc = sorted(vocab)
        col_index = {a: idx for idx, a in enumerate(ordered_anc)}
        incidence = np.zeros((len(terms), len(ordered_anc)), dtype=np.float32)
        for row_idx, anc in enumerate(ancestor_sets):
            cols = [col_index[a] for a in anc]
            incidence[row_idx, cols] = 1.0
        norms = np.linalg.norm(incidence, axis=1, keepdims=True)
        incidence = incidence / np.maximum(norms, 1e-8)
        u, s, _ = np.linalg.svd(incidence, full_matrices=False)
        k = min(width, u.shape[1])
        labels = np.zeros((len(terms), width), dtype=np.float32)
        labels[:, :k] = (u[:, :k] * np.sqrt(np.maximum(s[:k], 0.0))).astype(np.float32)
        return labels

    if source == "random_init":
        rng = np.random.default_rng(cfg.training.seed)
        return rng.normal(0.0, 0.2, size=(len(terms), width)).astype(np.float32)

    raise ValueError(f"Unsupported label_embedding_source: {source!r}")


def prepare(root: Path, out: Path, aspect: str, cfg=None) -> None:
    cfg = _coerce_config(cfg)
    folder = _data_folder(root)
    verify = cfg.features.verify_checksums
    ids = test_ids(
        folder,
        cutoff=cfg.split.test_cutoff,
        test_file=cfg.split.test_file,
        verify_checksums=verify,
    )
    seq_path = checked(folder / cfg.features.sequences_file, verify_checksums=verify)
    seq_map = _read_fasta(seq_path, cfg.features.alphabet)
    sequences = _validate_sequences(seq_map, ids, cfg.features.alphabet)
    terms = annotations(
        folder,
        aspect,
        annot_file=cfg.features.annotations_file,
        verify_checksums=verify,
    )
    labels = _compute_label_embeddings(folder, terms, cfg)

    payload: dict[str, object] = dict(
        ids=np.asarray(ids),
        sequences=np.asarray(sequences),
        terms=np.asarray(terms),
        vectors=labels,
    )

    if cfg.training.enabled:
        from .datasets._convert import sets_to_matrix

        train_path = checked(folder / cfg.split.train_file, verify_checksums=verify)
        valid_path = checked(folder / cfg.split.valid_file, verify_checksums=verify)
        tr_ids = _read_id_list(train_path)
        va_ids = _read_id_list(valid_path)
        if set(tr_ids) & set(va_ids) or set(tr_ids) & set(ids) or set(va_ids) & set(ids):
            raise ValueError("Overlapping PFresGO train, valid or test protein identifiers")
        tr_seqs = _validate_sequences(seq_map, tr_ids, cfg.features.alphabet)
        va_seqs = _validate_sequences(seq_map, va_ids, cfg.features.alphabet)
        _, tr_truth = annotations(
            folder,
            aspect,
            tr_ids,
            annot_file=cfg.features.annotations_file,
            verify_checksums=verify,
        )
        _, va_truth = annotations(
            folder,
            aspect,
            va_ids,
            annot_file=cfg.features.annotations_file,
            verify_checksums=verify,
        )
        tr_mat = sets_to_matrix(tr_ids, tr_truth, terms).toarray().astype(np.float32)
        va_mat = sets_to_matrix(va_ids, va_truth, terms).toarray().astype(np.float32)
        payload.update(
            train_ids=np.asarray(tr_ids),
            train_sequences=np.asarray(tr_seqs),
            train_labels=tr_mat,
            valid_ids=np.asarray(va_ids),
            valid_sequences=np.asarray(va_seqs),
            valid_labels=va_mat,
        )

    np.savez(out / "inputs.npz", **payload)


def _build_decoder(vectors: np.ndarray, aspect: str, cfg: PFresGOConfig):
    from .nn.pfresgo import FunctionDecoder

    return FunctionDecoder(
        vectors,
        cfg.model.layers_for(aspect),
        n_channels=len(cfg.features.alphabet),
        residue_dim=cfg.features.residue_dim,
        encoder_dims=tuple(cfg.model.encoder_dims),
        num_heads=cfg.model.num_heads,
        dff=cfg.model.dff,
        embed_dropout=cfg.model.embed_dropout if cfg.training.enabled else 0.0,
        decoder_dropout=cfg.model.decoder_dropout,
        activation=cfg.model.activation,
        learn_queries=cfg.model.learn_queries,
        use_dense_output=cfg.model.use_dense_output,
        use_residue_encoder=cfg.features.residue_source != "sequence_only",
    )


def load_model(root: Path, aspect: str, vectors: np.ndarray, cfg=None):
    import h5py

    from .nn.pfresgo import FunctionDecoder

    cfg = _coerce_config(cfg)
    ckpt = checked(
        root / (aspect.upper() + "_PFresGO_best_train_model.h5"),
        verify_checksums=cfg.features.verify_checksums,
    )
    with h5py.File(ckpt) as f:
        layers = json.loads(f.attrs["model_config"])["config"]["layers"]
        dec_cfg = next(layer["config"] for layer in layers if layer["class_name"] == "Decoder")
        if cfg is not None and dec_cfg["num_layers"] != cfg.model.layers_for(aspect):
            raise ValueError(
                f"Released {aspect.upper()} checkpoint has {dec_cfg['num_layers']} decoder layers, "
                f"recipe specified {cfg.model.layers_for(aspect)}"
            )
        model = FunctionDecoder(vectors, dec_cfg["num_layers"])
        model.load_keras(f["model_weights"])
    return model.eval()


def _resolve_embedding_h5(root: Path, cfg: PFresGOConfig) -> Path:
    name = (
        cfg.features.residue_embeddings_file
        if cfg.features.residue_source == "per_residue"
        else cfg.features.protein_embeddings_file
    )
    candidates = [root / name, _data_folder(root) / name]
    for path in candidates:
        if path.is_file():
            if cfg.features.verify_checksums and path.name in CHECKSUMS:
                checked(path, verify_checksums=True)
            return path
    raise FileNotFoundError(
        f"Missing PFresGO embedding archive {name!r} under {root}. "
        "Note: upstream BioColLab/PFresGO omits per_residue_embeddings.h5; "
        "extract ProtT5 residue vectors first or set features.residue_source: per_protein / sequence_only."
    )


def _read_protein_embedding(h5_file, pid: str, seq_len: int, cfg: PFresGOConfig) -> np.ndarray:
    suffix = cfg.features.embedding_key_suffix
    key = pid + suffix if (pid + suffix) in h5_file else pid
    if key not in h5_file:
        raise KeyError(
            f"Embedding key {pid + suffix!r} (or {pid!r}) missing from {h5_file.filename}. "
            "Ensure embeddings cover all requested split proteins."
        )
    vals = np.asarray(h5_file[key][:], dtype=np.float32)
    dim = cfg.features.residue_dim
    if cfg.features.residue_source == "per_residue":
        if vals.ndim != 2 or vals.shape[1] != dim or vals.shape[0] < seq_len or not np.isfinite(vals).all():
            raise ValueError(
                f"Invalid residue embedding shape {vals.shape} for {pid} (expected ({seq_len}, {dim}))"
            )
        return vals[:seq_len]
    if vals.shape == (dim,):
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite protein embedding for {pid}")
        return np.broadcast_to(vals[None, :], (seq_len, dim)).copy()
    if vals.ndim == 2 and vals.shape[1] == dim:
        pooled = vals[:seq_len].mean(axis=0, dtype=np.float32)
        if not np.isfinite(pooled).all():
            raise ValueError(f"Non-finite protein embedding for {pid}")
        return np.broadcast_to(pooled[None, :], (seq_len, dim)).copy()
    raise ValueError(f"Invalid protein embedding shape {vals.shape} for {pid} (expected ({dim},))")


def _encode_batch(
    rows: list[int],
    ids: list[str],
    sequences: list[str],
    h5_file,
    cfg: PFresGOConfig,
    device: str,
    max_len: int | None = None,
):
    import torch

    alphabet = cfg.features.alphabet
    char_to_idx = {c: idx for idx, c in enumerate(alphabet)}
    seqs = [sequences[r][:max_len] if max_len else sequences[r] for r in rows]
    max_l = max(len(s) for s in seqs)
    shape = (len(rows), max_l)
    aa = np.zeros((*shape, len(alphabet)), dtype=np.float32)
    mask = np.ones(shape, dtype=bool)
    if cfg.features.residue_source == "sequence_only":
        x = np.zeros((*shape, 1), dtype=np.float32)
    else:
        x = np.zeros((*shape, cfg.features.residue_dim), dtype=np.float32)

    for i, (row, seq) in enumerate(zip(rows, seqs, strict=True)):
        length = len(seq)
        aa[i, np.arange(length), [char_to_idx[c] for c in seq]] = 1.0
        mask[i, :length] = False
        if cfg.features.residue_source != "sequence_only":
            x[i, :length] = _read_protein_embedding(h5_file, ids[row], length, cfg)

    return (
        torch.as_tensor(aa, device=device),
        torch.as_tensor(x, device=device),
        torch.as_tensor(mask, device=device),
    )


def _binary_focal_with_logits(logits, targets, gamma: float):
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = logits.sigmoid()
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    weight = (1.0 - p_t).clamp_min(0.0).pow(gamma)
    return (weight * bce).mean()


def _quick_fmax(scores: np.ndarray, truth: np.ndarray) -> float:
    has_pos = truth.sum(axis=1) > 0
    if not has_pos.any():
        return 0.0
    y = truth[has_pos] > 0.5
    s = scores[has_pos]
    pos_counts = y.sum(axis=1)
    best = 0.0
    for cut in np.arange(1, 100, dtype=np.float32) / 100.0:
        calls = s > cut
        n_pred = calls.sum(axis=1)
        active = n_pred > 0
        if not active.any():
            continue
        tp = (calls & y).sum(axis=1)
        prec = float((tp[active] / n_pred[active]).mean())
        rec = float((tp / pos_counts).mean())
        if prec + rec > 0.0:
            best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def _recipe_signature(cfg: PFresGOConfig) -> dict:
    return cfg.model_dump(exclude={"inference", "evaluation", "batch_size"})


def train(root: Path, out: Path, aspect: str, cfg, *, check: bool = False, pilot: bool = False) -> dict:
    import h5py
    import torch
    import torch.nn.functional as F

    from .nn.pfresgo import ResidueAutoencoder

    cfg = _coerce_config(cfg)
    if not cfg.training.enabled:
        raise ValueError("PFresGO recipe has training.enabled: false")
    inputs_path = out / "inputs.npz"
    if not inputs_path.is_file():
        raise FileNotFoundError(f"Prepared inputs not found at {inputs_path}; run prepare first")

    data = dict(np.load(inputs_path))
    if "train_ids" not in data or "valid_ids" not in data:
        raise ValueError(
            "Prepared inputs lack train/valid splits; re-run prepare with training.enabled: true"
        )

    train_ids = data["train_ids"].tolist()
    train_seqs = data["train_sequences"].tolist()
    train_y = np.asarray(data["train_labels"], dtype=np.float32)
    valid_ids = data["valid_ids"].tolist()
    valid_seqs = data["valid_sequences"].tolist()
    valid_y = np.asarray(data["valid_labels"], dtype=np.float32)
    vectors = np.asarray(data["vectors"], dtype=np.float32)

    device = "cpu" if check else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.training.seed)
    rng = np.random.default_rng(cfg.training.seed)

    model = _build_decoder(vectors, aspect, cfg).to(device)
    opt_cls = torch.optim.AdamW if cfg.training.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=(cfg.training.betas[0], cfg.training.betas[1]),
        weight_decay=cfg.training.weight_decay,
    )

    h5_path = None if cfg.features.residue_source == "sequence_only" else _resolve_embedding_h5(root, cfg)
    max_len = cfg.training.max_len
    batch_size = cfg.training.batch_size

    def _compute_loss(logits, target_batch):
        if cfg.training.loss == "focal":
            return _binary_focal_with_logits(logits, target_batch, cfg.training.focal_gamma)
        return F.binary_cross_entropy_with_logits(logits, target_batch)

    h5_ctx = h5py.File(h5_path, "r") if h5_path is not None else None
    try:
        if h5_ctx is not None:
            suffix = cfg.features.embedding_key_suffix
            for split_name, split_ids in (("train", train_ids), ("valid", valid_ids)):
                missing = [p for p in split_ids if (p + suffix) not in h5_ctx and p not in h5_ctx]
                if missing:
                    raise KeyError(
                        f"Missing {len(missing)} {split_name} protein embeddings in {h5_path} "
                        f"(first missing: {missing[0]!r}). Upstream BioColLab/PFresGO omits per-residue "
                        "ProtT5 embeddings; extract them for train and valid IDs before training."
                    )

        if check:
            model.train()
            sample_rows = list(range(min(len(train_ids), batch_size)))
            optimizer.zero_grad(set_to_none=True)
            aa, x, mask = _encode_batch(sample_rows, train_ids, train_seqs, h5_ctx, cfg, device, max_len)
            yb = torch.as_tensor(train_y[sample_rows], device=device)
            loss = _compute_loss(model(aa, x, mask), yb)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite PFresGO training loss during check")
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
                    raise ValueError(f"Non-finite gradient for parameter {name}")
            return {"checked": True, "loss": float(loss.item()), "batch": len(sample_rows)}

        dest_ckpt = out / "model.pt"
        if not pilot and dest_ckpt.exists():
            raise FileExistsError(dest_ckpt)

        autoencoder_history: list[dict[str, float]] = []
        if cfg.training.pretrain_autoencoder_epochs > 0 and h5_ctx is not None:
            ae = ResidueAutoencoder(
                residue_dim=cfg.features.residue_dim,
                encoder_dims=tuple(cfg.model.encoder_dims),
                hidden_size=cfg.model.hidden_size,
                activation=cfg.model.activation,
            ).to(device)
            ae_opt = torch.optim.Adam(
                ae.parameters(),
                lr=cfg.training.autoencoder_lr,
                betas=(cfg.training.betas[0], cfg.training.betas[1]),
            )
            ae_bs = cfg.training.autoencoder_batch_size
            best_ae_loss = float("inf")
            best_ae_state = None
            for ae_epoch in range(cfg.training.pretrain_autoencoder_epochs):
                ae.train()
                order = rng.permutation(len(train_ids)).tolist()
                tr_mse_sum = 0.0
                n_batches = 0
                for start in range(0, len(order), ae_bs):
                    rows = order[start : start + ae_bs]
                    _, x, mask = _encode_batch(rows, train_ids, train_seqs, h5_ctx, cfg, device, max_len)
                    valid_res = x[~mask]
                    ae_opt.zero_grad(set_to_none=True)
                    recon = ae(valid_res)
                    mse = F.mse_loss(recon, valid_res)
                    mse.backward()
                    ae_opt.step()
                    tr_mse_sum += float(mse.item())
                    n_batches += 1
                ae.eval()
                val_mse_sum = 0.0
                val_batches = 0
                with torch.no_grad():
                    for start in range(0, len(valid_ids), ae_bs):
                        rows = list(range(start, min(start + ae_bs, len(valid_ids))))
                        _, x, mask = _encode_batch(rows, valid_ids, valid_seqs, h5_ctx, cfg, device, max_len)
                        valid_res = x[~mask]
                        val_mse_sum += float(F.mse_loss(ae(valid_res), valid_res).item())
                        val_batches += 1
                val_mse = val_mse_sum / max(1, val_batches)
                autoencoder_history.append(
                    {"epoch": ae_epoch + 1, "train_mse": tr_mse_sum / max(1, n_batches), "val_mse": val_mse}
                )
                if val_mse < best_ae_loss:
                    best_ae_loss = val_mse
                    best_ae_state = {k: v.detach().cpu().clone() for k, v in ae.encoder.state_dict().items()}
                if pilot and ae_epoch >= 1:
                    break
            if best_ae_state is not None:
                model.encode.load_state_dict(best_ae_state)

        maximize = cfg.training.selection_metric == "val_fmax"
        best_metric = -float("inf") if maximize else float("inf")
        best_epoch = 0
        best_state = None
        stale_epochs = 0
        history: list[dict[str, float]] = []

        valid_order = sorted(range(len(valid_ids)), key=lambda idx: len(valid_seqs[idx]))

        for epoch in range(1, cfg.training.epochs + 1):
            model.train()
            order = rng.permutation(len(train_ids)).tolist()
            train_loss_sum = 0.0
            train_batches = 0
            for start in range(0, len(order), batch_size):
                rows = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                aa, x, mask = _encode_batch(rows, train_ids, train_seqs, h5_ctx, cfg, device, max_len)
                yb = torch.as_tensor(train_y[rows], device=device)
                loss = _compute_loss(model(aa, x, mask), yb)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item())
                train_batches += 1
                if pilot and epoch >= 2 and train_batches >= 10:
                    return {"pilot": True, "epochs_run": epoch}

            if pilot and epoch >= 2:
                return {"pilot": True, "epochs_run": epoch}

            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            val_preds = np.empty_like(valid_y)
            with torch.no_grad():
                for start in range(0, len(valid_order), batch_size):
                    rows = valid_order[start : start + batch_size]
                    aa, x, mask = _encode_batch(rows, valid_ids, valid_seqs, h5_ctx, cfg, device, max_len)
                    logits = model(aa, x, mask)
                    yb = torch.as_tensor(valid_y[rows], device=device)
                    val_loss_sum += float(_compute_loss(logits, yb).item())
                    val_batches += 1
                    val_preds[rows] = logits.sigmoid().cpu().numpy()

            val_loss = val_loss_sum / max(1, val_batches)
            val_fmax = _quick_fmax(val_preds, valid_y) if maximize else 0.0
            current = val_fmax if maximize else val_loss
            improved = (current > best_metric) if maximize else (current < best_metric)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss_sum / max(1, train_batches),
                    "val_loss": val_loss,
                    **({"val_fmax": val_fmax} if maximize else {}),
                }
            )
            if improved or best_state is None:
                best_metric = current
                best_epoch = epoch
                stale_epochs = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_epochs += 1
                if stale_epochs >= cfg.training.patience:
                    break

        part = dest_ckpt.with_suffix(".partial")
        torch.save(best_state, part)
        os.replace(part, dest_ckpt)
        sha = _digest_file(dest_ckpt)
        meta = {
            "aspect": aspect,
            "sha256": sha,
            "best_epoch": best_epoch,
            "selection_metric": cfg.training.selection_metric,
            "best_metric": best_metric,
            "recipe": _recipe_signature(cfg),
            "autoencoder_history": autoencoder_history,
            "history": history,
        }
        (out / "model.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        return meta
    finally:
        if h5_ctx is not None:
            h5_ctx.close()


def _propagate_matrix(scores: np.ndarray, terms: list[str], ontology) -> np.ndarray:
    idx_map = {t: i for i, t in enumerate(terms)}
    out = scores.copy()
    for col, term in enumerate(terms):
        resolved = ontology.resolve(term)
        if resolved is None:
            continue
        anc_cols = [
            idx_map[a]
            for a in ontology.ancestors(resolved, reflexive=False)
            if a in idx_map and idx_map[a] != col
        ]
        for anc_col in anc_cols:
            np.maximum(out[:, anc_col], scores[:, col], out=out[:, anc_col])
    return out


def predict(root: Path, out: Path, aspect: str, batch_or_cfg=16, *, released: bool | None = None) -> None:
    import h5py
    import torch

    cfg = _coerce_config(batch_or_cfg)
    use_released = (cfg.inference.weights == "released") if released is None else released
    if use_released and cfg.training.enabled:
        raise ValueError("Cannot predict with released weights when training.enabled is true")
    if not use_released and not cfg.training.enabled:
        raise ValueError("Predicting without --released requires training.enabled: true")

    data = dict(np.load(out / "inputs.npz"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if use_released:
        ckpt_path = checked(
            root / (aspect.upper() + "_PFresGO_best_train_model.h5"),
            verify_checksums=cfg.features.verify_checksums,
        )
        weights_sha = _digest_file(ckpt_path)
        model = load_model(root, aspect, data["vectors"], cfg).to(device)
        training_source = "released"
    else:
        meta_path = out / "model.json"
        ckpt_path = out / "model.pt"
        if not meta_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing trained PFresGO checkpoint in {out}; run train first")
        meta = json.loads(meta_path.read_text())
        weights_sha = _digest_file(ckpt_path)
        if meta.get("sha256") != weights_sha:
            raise ValueError("Trained PFresGO weights changed since model.json was recorded")
        if meta.get("aspect") != aspect or meta.get("recipe") != _recipe_signature(cfg):
            raise ValueError("Trained PFresGO checkpoint does not match the current recipe or aspect")
        model = _build_decoder(data["vectors"], aspect, cfg)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model = model.to(device).eval()
        training_source = "retrained"

    ids = data["ids"].tolist()
    sequences = data["sequences"].tolist()
    terms = data["terms"].tolist()
    pred = np.empty((len(ids), len(terms)), dtype=np.float32)
    order = sorted(range(len(ids)), key=lambda i: len(sequences[i]))
    batch = cfg.inference.batch_size
    max_len = None if use_released else cfg.training.max_len

    h5_path = None if cfg.features.residue_source == "sequence_only" else _resolve_embedding_h5(root, cfg)
    h5_ctx = h5py.File(h5_path, "r") if h5_path is not None else None
    try:
        residue_source = "sequence_only" if h5_ctx is None else str(h5_ctx.attrs.get("revision", "provided"))
        with torch.inference_mode():
            for start in range(0, len(order), batch):
                rows = order[start : start + batch]
                aa, x, mask = _encode_batch(rows, ids, sequences, h5_ctx, cfg, device, max_len)
                pred[rows] = model(aa, x, mask).sigmoid().cpu().numpy()
                if start % (batch * 20) == 0:
                    print(aspect, start, len(ids), flush=True)
    finally:
        if h5_ctx is not None:
            h5_ctx.close()

    if not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")

    if cfg.inference.propagate:
        from .ontology import Ontology

        folder = _data_folder(root)
        obo_path = checked(
            folder / cfg.features.ontology_file, verify_checksums=cfg.features.verify_checksums
        )
        ont = Ontology.load(obo_path, relations=tuple(cfg.evaluation.ontology_relations))
        pred = _propagate_matrix(pred, terms, ont)

    np.savez(
        out / "predictions.npz",
        ids=ids,
        terms=data["terms"],
        scores=pred,
        source=residue_source,
        training_source=training_source,
        weights_sha256=weights_sha,
        recipe=json.dumps(cfg.model_dump(), sort_keys=True),
    )


def score(
    root: Path,
    out: Path,
    aspect: str,
    target: float | None = None,
    cfg=None,
    *,
    released: bool | None = None,
) -> dict:
    from .datasets._convert import sets_to_matrix
    from .metrics import cafa_fmax, pfresgo_fmax
    from .ontology import Ontology
    from .types import ProteinTermMatrix, TermSpace

    cfg = _coerce_config(cfg)
    use_released = (cfg.inference.weights == "released") if released is None else released
    folder = _data_folder(root)
    verify = cfg.features.verify_checksums

    ids = test_ids(
        folder,
        cutoff=cfg.split.test_cutoff,
        test_file=cfg.split.test_file,
        verify_checksums=verify,
    )
    terms, truth = annotations(
        folder,
        aspect,
        ids,
        annot_file=cfg.features.annotations_file,
        verify_checksums=verify,
    )
    data = dict(np.load(out / "predictions.npz"))
    if data["ids"].tolist() != ids or data["terms"].tolist() != terms:
        raise ValueError("PFresGO protein or term order mismatch")

    recorded_source = str(data["training_source"]) if "training_source" in data else "released"
    if use_released:
        if recorded_source != "released":
            raise ValueError(f"Expected released PFresGO predictions, found {recorded_source!r}")
    else:
        if recorded_source != "retrained":
            raise ValueError(f"Expected retrained PFresGO predictions, found {recorded_source!r}")
        meta_path = out / "model.json"
        ckpt_path = out / "model.pt"
        if not meta_path.is_file() or not ckpt_path.is_file():
            raise ValueError("Scoring retrained PFresGO predictions requires model.json and model.pt")
        meta = json.loads(meta_path.read_text())
        ckpt_sha = _digest_file(ckpt_path)
        if meta.get("sha256") != ckpt_sha or str(data.get("weights_sha256", "")) != ckpt_sha:
            raise ValueError("PFresGO predictions do not match the trained model checkpoint")
        if meta.get("recipe") != _recipe_signature(cfg):
            raise ValueError("Trained PFresGO model configuration differs from the scoring recipe")
        if "recipe" in data:
            saved_cfg = PFresGOConfig.model_validate(json.loads(str(data["recipe"])))
            if _recipe_signature(saved_cfg) != _recipe_signature(cfg) or (
                saved_cfg.inference.propagate != cfg.inference.propagate
            ):
                raise ValueError("PFresGO prediction settings differ from the scoring recipe")

    relations = tuple(cfg.evaluation.ontology_relations)
    ontology = Ontology.load(
        checked(folder / cfg.features.ontology_file, verify_checksums=verify), relations=relations
    )
    space = TermSpace(ontology.release_id, terms)
    pred = ProteinTermMatrix(ids, space, data["scores"])
    labels = ProteinTermMatrix(ids, space, sets_to_matrix(ids, truth, terms), kind="labels")

    if cfg.evaluation.metric == "pfresgo_fmax":
        value = pfresgo_fmax(pred, labels, ontology)["all"]
    elif cfg.evaluation.metric == "cafa_fmax":
        value = cafa_fmax(pred, labels, ontology, per_aspect=False)["all"]
    else:
        raise ValueError(f"Unsupported PFresGO metric: {cfg.evaluation.metric!r}")

    result = dict(
        source="released" if use_released else "retrained",
        residue_source=str(data["source"]),
        aspect=aspect,
        proteins=len(ids),
        terms=len(terms),
        metric=cfg.evaluation.metric,
        fmax=value,
    )
    if target is not None:
        result["published"] = target
        result["within_tolerance"] = abs(value - target) <= cfg.evaluation.tolerance
    return result
