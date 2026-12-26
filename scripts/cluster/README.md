# Running a recipe step on a Slurm cluster

Written for KAUST IBEX (`ssh ibex`, account `pi-hohndor`, partitions `gpu` and `batch`), but nothing
here is IBEX-specific except the paths and the account.  The idea is in `docs/recipes.md`, "Running
on a cluster": only the training step runs remotely, and the result travels back as a prediction
cache entry, not as a model.

## Once per cluster

```bash
B=/ibex/scratch/projects/c2014/protfunc/deepgoplus
mkdir -p $B/{repo,data,logs,bin,tmp}
export TMPDIR=$B/tmp UV_CACHE_DIR=$B/uvcache CARGO_TARGET_DIR=$B/target PATH=$B/bin:$HOME/.cargo/bin:$PATH
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$B/bin INSTALLER_NO_MODIFY_PATH=1 sh
cd $B/repo                                   # after the rsync of step 1 in docs/recipes.md
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python maturin numpy scipy pyarrow polars pydantic pyyaml \
    click tqdm pytest ruff pandas scikit-learn safetensors
uv pip install -q --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
.venv/bin/maturin develop --release          # needs Rust; IBEX has cargo in ~/.cargo/bin
```

`maturin` builds the Rust core on the cluster, which avoids every wheel-compatibility question.  If
the cluster has no Rust, build a wheel on the workstation instead
(`maturin build --release --compatibility manylinux_2_28`) and `uv pip install` that file.

## Per job

IBEX refuses `--partition=gpu`: ask for `--gres=gpu:1` and a `--time`, and the scheduler picks
`gpu4` / `gpu24` / `gpu72` for you.

```bash
cd $B/repo
sbatch --job-name=cafa3_cnn --time=12:00:00 \
       --export=ALL,RECIPE=recipes/deepgoplus_cafa3.yaml,ONLY=deepgocnn,OUT=runs/cafa3_cnn \
       scripts/cluster/protfunc_run.sbatch
sbatch --job-name=dgz_mlp --time=8:00:00 \
       --export=ALL,RECIPE=recipes/deepgozero_swissprot_baselines.yaml,ONLY=mlp,OUT=runs/dgz_mlp \
       scripts/cluster/protfunc_run.sbatch
```

The log is `logs/<job-name>-<jobid>.out`.  `protfunc run` exits 1 because the targets of the
predictors that `--only` skipped have no value; the predictions are written anyway.  Afterwards:

```bash
rsync -a ibex:$B/data/cache/prediction/ $PROTFUNC_DATA/cache/prediction/
protfunc run recipes/deepgoplus_cafa3.yaml --out runs/cafa3        # on the workstation
```
