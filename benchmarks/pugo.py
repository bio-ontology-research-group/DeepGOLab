"""Run the PU-GO release through deepgolab's neural recipe components."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import yaml
from deepgolab.datasets._convert import frame_columns, sets_to_matrix
from deepgolab.datasets._unpickle import Unpickler
from deepgolab.metrics import deepgo_eval
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.ontology import Ontology
from deepgolab.pugo_config import normalize_pugo_dict
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix, TermSpace

HERE = Path(__file__).resolve().parent


def read_storage(raw):
    # These legacy storages contain a pickle header followed by exactly one
    # little-endian ESM vector. Never interpret the nested pickle as code.
    header, values = raw[:-20480], raw[-20480:]
    if (
        len(values) != 20480
        or b"ctorch\nFloatStorage\n" not in header
        or header[-8:] != (5120).to_bytes(8, "little")
    ):
        raise ValueError("Expected one 5120-float CPU storage")
    return np.frombuffer(values, dtype="<f4")


def vector(values, offset, size, stride, requires_grad, hooks, *rest):
    if offset or size != (5120,) or stride != (1,) or requires_grad or hooks or rest:
        raise ValueError("Unexpected ESM tensor layout")
    return values


class Vectors(Unpickler):
    """Allow tensors without torch.storage._load_from_bytes' nested unrestricted unpickle."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return read_storage
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return vector
        return super().find_class(module, name)


def read_frame(path):
    with path.open("rb") as f:
        return Vectors(f).load()


def convert(state):
    renamed = {}
    for key, value in state.items():
        key = key.removeprefix("dgpro.")
        if key.startswith("net.2."):
            name = key.replace("net.2.", "scorer.linear.")
        else:
            name = "encoder." + key.replace(".layer_norm.", ".norm.")
        if name in renamed:
            raise ValueError("Duplicate parameter")
        renamed[name] = value
    return renamed


def propagation(go, space):
    columns = go._columns(space)
    up = go.closure()[columns][:, columns].tocsc()
    return [up.indices[i:j] for i, j in zip(up.indptr[:-1], up.indptr[1:], strict=True)]


def propagate(values, descendants):
    # Dense predictions, including contributions far below the first threshold.
    source = np.ascontiguousarray(values.T)
    result = source.copy()
    for i, idx in enumerate(descendants):
        if len(idx) > 1:
            result[i] = np.maximum.reduce(source[idx])
    return result.T


def score(values, space, truth, go, *, floor=0.01):
    scores = np.where(values >= floor, values, 0) if floor > 0 else values
    pred = ProteinTermMatrix(truth.proteins, space, scores)
    rows = deepgo_eval(pred, truth, go, propagate_pred=False, propagate_truth=False, dense_zero=True)
    row = rows.row(0, named=True)
    return {k: row[k] for k in ("fmax", "fmax_threshold", "aupr", "n_proteins")}


def load_pugo_cfg(recipe=None):
    raw = yaml.safe_load((recipe or HERE.parent / "recipes/pugo/similarity.yaml").read_text())
    if not isinstance(raw, dict):
        raise ValueError("Invalid PU-GO recipe YAML")
    clean = {k: v for k, v in raw.items() if k not in ("method", "protocol")}
    return normalize_pugo_dict(clean)


def test_inputs(root, aspect, recipe=None):
    cfg = load_pugo_cfg(recipe)
    go = Ontology.load(root / "go-basic.obo", relations=DEEPGO_RELATIONS)
    path = root / aspect
    names = frame_columns(path / "terms.pkl")["gos"]
    assert len(names) == cfg["aspects"][aspect]["terms"] == len(set(names))
    space = TermSpace(go.release_id, names)
    frame = read_frame(path / "test_data.pkl")
    expected_dim = cfg["network"]["featurizer"]["shape"][0]
    features = torch.from_numpy(np.stack(frame.esm2))
    if (
        features.shape != (len(frame), expected_dim)
        or not torch.isfinite(features).all()
        or not frame.proteins.is_unique
    ):
        raise ValueError("Invalid test rows")
    ids = frame.proteins.tolist()
    labels = dict(zip(ids, frame.prop_annotations, strict=True))
    namespace = go.namespace(names[0])
    actual = sorted(
        {t for row in labels.values() for t in row if go.resolve(t) == t and go.namespace(t) == namespace}
    )
    truth = ProteinTermMatrix(
        ids, TermSpace(go.release_id, actual), sets_to_matrix(ids, labels, actual), kind="labels"
    )
    return cfg, go, space, features, truth


@torch.no_grad()
def replay(root, aspect, out, *, recipe=None, report_mode=False):
    cfg, go, space, features, truth = test_inputs(root, aspect, recipe=recipe)
    released_ref = load_pugo_cfg(None)
    if (
        cfg["network"] != released_ref["network"]
        or cfg["aspects"][aspect] != released_ref["aspects"][aspect]
        or cfg.get("loss", "pu_ranking_multi") != "pu_ranking_multi"
        or cfg.get("baseline", "bce") != "bce"
    ):
        raise ValueError(
            "Released PU-GO checkpoints require the original architecture, aspect terms, and arms"
        )
    floor = float(cfg.get("score_floor", 0.01))
    prop_mode = cfg.get("propagation_mode", "raw_mean")
    path = root / aspect
    tree = propagation(go, space)
    net = NeuralPredictor(**cfg["network"])._build_net(space).eval()
    result = {"aspect": aspect, "test": len(truth.proteins), "terms": len(space), "width": features.shape[1]}
    targets = yaml.safe_load((HERE / "next.yaml").read_text())["pugo"]["targets"]
    archive_path = path / "models.tar.gz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Released PU-GO checkpoints require {archive_path} from Zenodo 11079885")
    wanted_members = set(cfg["members"])
    with tarfile.open(archive_path, "r|gz", bufsize=1024**2) as archive:
        sums = {}
        hashes = {}
        for member in archive:
            if not member.isfile() or not member.name.endswith(".th"):
                continue
            group, _, num = member.name[:-3].partition("_")
            if group not in ("pu", "mlp") or not num.isdigit():
                continue
            m_id = int(num)
            if m_id not in wanted_members:
                continue
            if member.name in hashes or member.size > 300_000_000:
                raise ValueError(member.name)
            raw = archive.extractfile(member).read()
            hashes[member.name] = hashlib.sha256(raw).hexdigest()
            weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            del raw
            net.load_state_dict(convert(weights), strict=True)
            del weights
            vals = torch.cat([net(x).sigmoid() for x in features.split(128)]).numpy()
            if not np.isfinite(vals).all():
                raise ValueError("Nonfinite scores")
            if group not in sums:
                sums[group] = [np.zeros_like(vals), np.zeros_like(vals)]
            total, expanded = sums[group]
            total += vals
            expanded += propagate(vals, tree)
            if not report_mode:
                print(aspect, member.name, flush=True)
            if all(f"{group}_{i}.th" in hashes for i in cfg["members"]):
                total /= len(cfg["members"])
                expanded /= len(cfg["members"])
                raw_s = score(total, space, truth, go, floor=floor)
                mtp_s = score(propagate(total, tree), space, truth, go, floor=floor)
                ptm_s = score(expanded, space, truth, go, floor=floor)
                target = targets["fmax" if group == "pu" else "mlp_fmax"][aspect]
                chosen = {"raw_mean": raw_s, "mean_then_propagate": mtp_s, "propagate_then_mean": ptm_s}[
                    prop_mode
                ]
                result[group] = {
                    "mean_then_propagate": mtp_s,
                    "propagate_then_mean": ptm_s,
                    "raw_mean": raw_s,
                    "selected_mode": prop_mode,
                    "selected_scores": chosen,
                    "target_fmax": target,
                    "within_tolerance": abs(chosen["fmax"] - target) <= 0.005,
                }
                if not report_mode:
                    print(result[group], flush=True)
                del sums[group], total, expanded
    if sums or not {"pu", "mlp"}.issubset(result):
        raise ValueError("Incomplete ensemble")
    result["checkpoints"] = hashes
    if report_mode:
        # Emit comparison-compatible structure (`pu_ranking_multi` & `bce` keys) for `deepgolab method score --released`
        return {
            "aspect": aspect,
            "source": "released",
            "members": cfg["members"],
            "propagation_mode": prop_mode,
            "score_floor": floor,
            "pu_ranking_multi": result["pu"],
            "bce": result["mlp"],
            "checkpoints": hashes,
        }
    (out / f"pugo-{aspect}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--aspects", nargs="+", default=["mf", "cc", "bp"])
    p.add_argument("--recipe", type=Path)
    args = p.parse_args()
    for aspect in args.aspects:
        replay(args.root, aspect, args.out, recipe=args.recipe)
