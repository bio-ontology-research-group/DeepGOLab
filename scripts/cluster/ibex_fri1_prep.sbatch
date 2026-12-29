#!/bin/bash
#SBATCH --account=pi-hohndor
#SBATCH --job-name=pf-fri-pack
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" UV_CACHE_DIR="$PWD/uvcache" OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
export PATH="$HOME/.local/bin:$PATH"
if [[ ${1:-} == setup ]]; then
    uv venv --python 3.12 tf-env
    uv pip install --python tf-env/bin/python tensorflow-cpu==2.18.1
    tf-env/bin/python -c "import tensorflow as tf; print(tf.__version__)"
    exit
fi
test -s SWISS-MODEL-GO.tar.gz.sha256
test "$(stat -c%s SWISS-MODEL-GO.tar.gz)" -eq 176965090216
tf-env/bin/python -u fri1_pack.py SWISS-MODEL-GO.tar.gz swiss-packed
