"""Compare the library's imported DeepGO-SE members to their published forward pass."""

import argparse
import ast
import json
import subprocess
from pathlib import Path

import torch
from deepgolab.datasets import Dataset
from deepgolab.datasets.deepgozero import ESM2_VIEW
from deepgolab.deepgose import MEMBERS, load_network

REVISION = "58bb521c4199119f5410c55e6bd643077b85cfad"


def reference(repo):
    def source(filename):
        return subprocess.check_output(["git", "-C", str(repo), "show", REVISION + ":deepgo/" + filename])

    # DeepGOModel doesn't use DGL. Load just that class without importing the GAT dependency.
    ns = {}
    exec(compile(source("base.py"), "base.py", "exec"), ns)
    (model,) = [
        node
        for node in ast.parse(source("models.py")).body
        if isinstance(node, ast.ClassDef) and node.name == "DeepGOModel"
    ]
    exec(compile(ast.Module([model], type_ignores=[]), "models.py", "exec"), ns)
    return ns["DeepGOModel"]


@torch.inference_mode()
def compare(repo, root, aspect):
    cls = reference(repo)
    ds = Dataset.load(root / "dataset")
    ids = ds.splits["nohit_" + aspect].ids("test")[:32]
    x = torch.from_numpy(ds.proteins.views[ESM2_VIEW].get(ids))
    terms = ds.term_space[aspect]
    out = {}
    for n in MEMBERS[aspect]:
        path = root / "data" / aspect / f"deepgozero_esm_plus_{n}.th"
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        net, head = load_network(state, terms)
        y = head(net(x)).sigmoid()
        # Skip random initialisation of unused ontology rows. All parameters are replaced.
        with torch.device("meta"):
            model = cls(
                2560,
                len(terms),
                len(state["go_embed.weight"]) - len(terms),
                len(state["rel_embed.weight"]) - 1,
                "meta",
            )
        model.load_state_dict(state, assign=True)
        model.all_gos = torch.arange(len(terms))
        model.hasFuncIndex = torch.tensor([len(state["rel_embed.weight"]) - 1])
        ref = model.eval()(x)
        torch.testing.assert_close(y, ref, rtol=0, atol=1e-6)
        out[n] = float((y - ref).abs().max())
    return dict(aspect=aspect, proteins=len(ids), terms=len(terms), maximum_errors=out, revision=REVISION)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("aspect", choices=MEMBERS)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
