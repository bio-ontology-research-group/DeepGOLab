#!/bin/bash
#SBATCH --account=pi-hohndor
#SBATCH --job-name=pf-fri2
#SBATCH --cpus-per-task=12
#SBATCH --mem=88G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" UV_CACHE_DIR="$PWD/uvcache" HF_HOME="$PWD/hf" MPLCONFIGDIR="$PWD/tmp/mpl"
export PYTHONPATH="$PWD/python:$PWD/benchmarks" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false
py="$PWD/fri2-env/bin/python"
files=(needed/*_over_ca.fasta fasta/*_test_AF3_ca.fasta fasta/*_cazy_uniprot_ca.fasta)
case $1 in
  setup)
    uv venv --allow-existing --python 3.12 fri2-env
    uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
    uv pip install --python "$py" transformers==5.27.1 h5py tqdm scipy pandas wandb matplotlib networkx pyyaml pydantic
    "$py" -c 'from huggingface_hub import snapshot_download
snapshot_download("facebook/esm2_t33_650M_UR50D", revision="08e4846e537177426273712802403f7ba8261b6c", allow_patterns=["*.json","*.txt","model.safetensors"], local_dir="esm")'
    "$py" -c 'from pathlib import Path; from fri2_validate import unpack; unpack(Path("."))'
    ;;
  embed)
    export HF_HUB_OFFLINE=1
    nvidia-smi --query-gpu=name,memory.total --format=csv
    "$py" -u benchmarks/fri2_embed.py fridata "${files[@]}" --model "$PWD/esm"
    ;;
  index)
    "$py" -u benchmarks/fri2_embed.py fridata "${files[@]}" --index
    "$py" -u -m deepgolab.methods recipes/methods/deepfri2-sequence.yaml train --root . --out runs/fri2 --aspect mf --check
    ;;
  train)
    nvidia-smi --query-gpu=name,memory.total --format=csv
    "$py" -u -m deepgolab.methods recipes/methods/deepfri2-sequence.yaml train --root . --out runs/fri2 --aspect "$2"
    ;;
  *) exit 2 ;;
esac
