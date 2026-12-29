# protfunc (working name)

Composable protein function prediction: rebuild published methods from parts (snapshot, ontology,
labels, inputs, split, features, encoder, label scorer, loss, transfer predictors, combiner, scoring)
and score any method under any split and metric. See `docs/LIBRARY_OUTLINE.md` and `docs/DESIGN.md`.

    export UV_CACHE_DIR=/mnt/data2/leechuck/cache/uv
    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"   # builds the Rust core
    .venv/bin/maturin develop --release && .venv/bin/python -m pytest -q

## Reproduce a method

Start with the [method guide](docs/methods.md) for input layouts, training stages, examples and score checks. The [library status](reports/library-status.md) distinguishes released predictions, fresh training and component tests. See the [discrepancy analysis](reports/score-discrepancies.md) before interpreting a missed target.
