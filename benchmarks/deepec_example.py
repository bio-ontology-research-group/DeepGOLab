"""Run the released DeepEC cascade and reference search on the authors' example."""

import argparse
import contextlib
import json
import pickletools
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from deepgolab.methods import execute
from deepgolab.pretrained import digest

SOURCE = "https://api.bitbucket.org/2.0/repositories/kaistsystemsbiology/deepec/src/adf79c9571d52218302c5323835f3508d88361aa/"
FILES = {
    "multilabelbinarizer_dl_4digit.pkl": "af9554a18589bb1710114859b8b1b3b7f3fac330ab31cbdb89a02682d9e83238",
    "multilabelbinarizer_dl_3digit.pkl": "039aff4e58e7c2d709d15de3c9d39bc6b46cc85e7d177f129b8ea6ec34d4ef7e",
    "Binary_class.h5": "1022513f271ace3b068924f4bcaf3bc70d07a5fd66785ebb147bb4c8f7e25ec2",
    "DeepEC_3d.h5": "be8224bc0d680d55942a1c1a0205ab6c56089a8aae88f1f38568a962f8f29708",
    "ref_low_seq_db.dmnd": "abfe50217d0747543345309efbac8df47695b508dc5efbb76c2e749a5128f193",
    "DeepEC_4d.h5": "5f9df4644888707a5bbcc7a0ef2cd073a36ce72b5cea3ad4f96ae610b30db6f4",
    "sequences.fasta": "f7c9b3555586d6fefe97309397eedea02b4e9614ecf596acd12cf3ea7449ddee",
}


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = root / name
        if not path.exists():
            url = SOURCE + ("example/test.fa" if name == "sequences.fasta" else "deepec/data/" + name)
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        if digest(path) != expected:
            raise ValueError(f"Unexpected input {name}")
    # Read only the vocabulary literals, never execute pickle instructions.
    for size, count in ((3, 216), (4, 2429)):
        data = (root / f"multilabelbinarizer_dl_{size}digit.pkl").read_bytes()
        terms = [v for op, v, _ in pickletools.genops(data) if op.name == "STRING" and v.startswith("EC:")]
        if len(terms) != count or len(set(terms)) != count:
            raise ValueError("Invalid vocabulary")
        (root / f"terms_{size}d.txt").write_text("\n".join(terms) + "\n")
    subprocess.run(
        [
            "diamond",
            "blastp",
            "-d",
            "ref_low_seq_db.dmnd",
            "-q",
            "sequences.fasta",
            "-o",
            "hits.tsv",
            "--id",
            "50",
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "evalue",
            "score",
            "qlen",
            "slen",
            "length",
            "pident",
            "-p",
            "4",
            "--quiet",
        ],
        check=True,
        cwd=root,
    )


def example(root, recipe=None):
    prepare(root)
    repo = Path(__file__).resolve().parents[1]
    with contextlib.redirect_stdout(sys.stderr):
        results = execute(
            recipe or repo / "recipes/methods/deepec.yaml", "run", root, root / "example", "ec", repo
        )["result"]
    return {
        "source": SOURCE,
        "diamond": subprocess.check_output(["diamond", "version"], text=True).strip(),
        **{k: v for k, v in results.items() if k not in {"elapsed_seconds", "hardware"}},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    print(json.dumps(example(args.root, args.recipe), indent=2))
