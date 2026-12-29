# Running a recipe step on a Slurm cluster

Prefer ORIX for GPU training. Stage data in the user's ORIX data directory and run CPU preparation separately.
Start with a short trial of the actual training command. Monitor each GPU every 30 seconds with
`srun --jobid=<id> --overlap nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 30`.
Check sustained utilisation of at least 75% on each GPU before scheduling long jobs. Repeat the check
a few minutes after launch and on later visits. Preserve the published training settings when measuring throughput.

Use IBEX when the workload cannot use ORIX efficiently. The scripts and paths below are IBEX examples.
See [Running on a cluster](../../docs/recipes.md#running-on-a-cluster) for prediction caching.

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

The log is `logs/<job-name>-<jobid>.out`.  `deepgolab run` exits 1 because the targets of the
predictors that `--only` skipped have no value; the predictions are written anyway.  Afterwards:

```bash
rsync -a ibex:$B/data/cache/prediction/ $PROTFUNC_DATA/cache/prediction/
deepgolab run recipes/deepgoplus_cafa3.yaml --out runs/cafa3        # on the workstation
```
