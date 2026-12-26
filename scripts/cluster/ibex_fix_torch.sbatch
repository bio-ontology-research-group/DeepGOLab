#!/bin/bash
#SBATCH --job-name=pf-torch
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log
# IBEX GPU nodes have driver 570 (CUDA 12.8): the default torch wheel (CUDA 13) cannot use it. Install a CUDA 12.6 build.
# usage: sbatch ibex_fix_torch.sbatch ROOT
set -euo pipefail
ROOT=${1:?root}
export UV_CACHE_DIR=$ROOT/cache/uv TMPDIR=$ROOT/tmp PATH=$HOME/.local/bin:$PATH
# (an extra PyPI index would win with its CUDA 13 build, so torch comes from the cu126 index alone)
uv pip install --python "$ROOT/env/bin/python" --reinstall "torch==2.9.*" --index-url https://download.pytorch.org/whl/cu126
"$ROOT/env/bin/python" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
