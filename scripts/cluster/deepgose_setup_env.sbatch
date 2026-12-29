#!/bin/bash
#SBATCH --job-name=pfg-setup
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.log
# Python environment for deepgolab on IBEX (once).  deepgolab itself is not installed: the run script puts
# <root>/code/python on PYTHONPATH (rsync of python/ from the workstation, with the _core extension built there;
# it needs glibc <= 2.34, which IBEX's RHEL 9 has).
# usage: sbatch deepgose_setup_env.sbatch /ibex/scratch/projects/c2014/protfunc/deepgose
set -euo pipefail
ROOT=${1:?root directory}
export UV_CACHE_DIR=$ROOT/cache/uv UV_PYTHON_INSTALL_DIR=$ROOT/cache/uv-python TMPDIR=$ROOT/tmp
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"
export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 "$ROOT/env"
uv pip install --python "$ROOT/env/bin/python" numpy scipy pyarrow polars pydantic pyyaml click tqdm pandas \
    scikit-learn torch safetensors
"$ROOT/env/bin/python" -c "import torch, numpy, polars; print(torch.__version__, torch.version.cuda)"
