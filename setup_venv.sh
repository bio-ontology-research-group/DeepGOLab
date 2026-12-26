set -e
export TMPDIR=/mnt/data2/leechuck/tmp UV_CACHE_DIR=/mnt/data2/leechuck/cache/uv UV_LINK_MODE=hardlink CARGO_TARGET_DIR=$PWD/target
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python maturin numpy scipy pyarrow polars pydantic pyyaml click tqdm pytest ruff
uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q --python .venv/bin/python transformers safetensors scikit-learn pandas lightgbm cafaeval sentencepiece protobuf
.venv/bin/maturin develop --release
echo SETUP_OK
