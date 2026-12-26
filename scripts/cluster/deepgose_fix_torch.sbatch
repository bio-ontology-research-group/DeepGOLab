#!/bin/bash
#SBATCH --job-name=pfg-torch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.log
# IBEX GPU drivers speak CUDA 12.8 at most, so the default torch wheel (CUDA 13) runs on the CPU ("driver too old").
# Replace it by the CUDA 12.6 build (also supports the Pascal/Volta nodes).  Optional 2nd argument: a uv cache that
# already holds these wheels (several GB; the download from the compute node takes about an hour).
# usage: sbatch deepgose_fix_torch.sbatch ROOT [UV_CACHE_DIR]
set -euo pipefail
ROOT=${1:?root}
export UV_CACHE_DIR=${2:-$ROOT/cache/uv} TMPDIR=$ROOT/tmp PATH=$HOME/.local/bin:$PATH
uv pip install --python "$ROOT/env/bin/python" --reinstall "torch==2.9.*" --index-url https://download.pytorch.org/whl/cu126
"$ROOT/env/bin/python" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
