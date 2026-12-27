# CPU runbook

Work in the SearchRank directory. Use Python 3.14 on Linux for the tested CPU lock. The commands work from fish without activation. Allow several GiB for wheels, source Parquet, temporary tables, models, postings and checkpoints. The local float32 matrix alone is 82.3 MiB plus a second copy in resumable shards. The full profile can need several GiB more. Check available resources before proceeding. No GPU is required.

| Goal | Make | Direct equivalent after setting `PYTHONPATH` |
| --- | --- | --- |
| Environment | `make setup` | `python3 -m venv .venv` then `.venv/bin/python -m pip install --only-binary=:all: -r requirements-cpu.lock` and `.venv/bin/python -m pip check` |
| Resources | `make doctor` | `.venv/bin/python -m searchrank doctor` |
| Offline fixture | `make smoke` | `.venv/bin/python -m searchrank smoke` |
| Official inputs | `make download` | `.venv/bin/python -m searchrank.download amazon` |
| Frozen models | `make models` | `.venv/bin/python -m searchrank.download dense cross` |
| Tables | `make data` | `.venv/bin/python -m searchrank data --input data/amazon` |
| Postings | `make index` | `.venv/bin/python -m searchrank index` |
| Postings and vectors | `make index FLAGS=--dense` | `.venv/bin/python -m searchrank index --dense` |
| Dev tuning | `make train FLAGS=--stem` | `.venv/bin/python -m searchrank train --stem` |
| Dev report | `make benchmark FLAGS="--part dev"` | `.venv/bin/python -m searchrank benchmark --part dev` |
| Test report | `make benchmark FLAGS="--cross 20"` | `.venv/bin/python -m searchrank benchmark --cross 20` |
| End-to-end local | `make reproduce` | `.venv/bin/python -m searchrank reproduce --dense --stem --cross 20` |
| Full, optional | `make full` | `.venv/bin/python -m searchrank reproduce --profile full --dense --stem --cross 20` |
| Dev ANN grid | `make sweep FLAGS="--samples 400"` | `.venv/bin/python -m searchrank sweep --samples 400` |
| Tests | `make test` | `.venv/bin/python -m pytest -q` |
| Lint | `make lint` | `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` |
| Demo | `make demo` | `.venv/bin/python -m streamlit run app/lab.py --server.address=127.0.0.1 --server.headless=true --browser.gatherUsageStats=false` |
| API | `make api PROFILE=fixture` | `.venv/bin/python -m searchrank serve --profile fixture` |
| Local load | `make load PROFILE=fixture` | `.venv/bin/python -m searchrank load --profile fixture` |
| Remove generated local profile and reports | `make clean-generated PROFILE=local` | `.venv/bin/python -m searchrank clean-generated --profile local` |

Make exports the import path. For direct commands in fish, first run `set -gx PYTHONPATH (pwd)/src`. In Bash use `export PYTHONPATH="$PWD/src"`. The CLI defaults to local. Use `--profile fixture` only for synthetic examples. Streamlit defaults to fixture. For the real app run `make demo PROFILE=local`. Set `SEARCHRANK_CROSS=1` for the Streamlit cascade or pass `FLAGS="--cross 1"` to make api. A single process loads one engine. For one shared model, set `SEARCHRANK_API=http://127.0.0.1:8000` for the Streamlit process. See the [experiments guide](EXPERIMENTS.md) for optional services. Stop a server with Ctrl+C.

### Inputs and recovery

- Place the files listed in [the data card](../DATA_CARD.md) in one directory and use `make reproduce INPUT=/path/to/files`. Network access is confined to setup and explicit download commands. Without the models run `make data`, `make index`, `make train`, `make benchmark` in that order. This builds a lexical-only experiment. A missing input produces an error.
- The alternative prejoin uses `make download SOURCE=tasksource` then `make reproduce SOURCE=tasksource`. Keep the generated shards.json and all 15 pinned files together. Its output directory is artifacts/tasksource-local. No automatic source switch occurs.
- The four tables in `artifacts/<profile>/` are products, queries, qrels and splits, each stored in Parquet. The manifest gates reuse by source checksums, profile, configuration, lock and code. Repeating data verifies all four checksums. Repeating index reuses intact postings and completed vector shards. If interrupted during encoding, repeat the same index or reproduce command. It rebuilds the final memory map from validated shards.
- Repeat train after any change to the index. It overwrites the active ranker and decision. Each benchmark writes a distinct run with a frozen copy of decisions, IDs and query mix before scoring, followed by metrics, per-query deltas, examples and a Pareto plot. The latest pointer changes only on success. A stale combination of catalog, tokenizer, model or ranking code is rejected. Reproduce retrains and remeasures on each invocation.
- Raw inputs and model files remain untouched by clean-generated. The target deletes the selected generated profile including run history. Reserve these folders for generated outputs only.
- CPU thread limits are two for numerical kernels and one for SQL ingestion. Run heavy stages sequentially. Warm profiling times the engine including query encoding, ranking and result construction. The load command separately includes localhost HTTP. No free-text logging is enabled.

### Deployment and portable jobs

Build with `docker build -t searchrank .`. Run the baked fixture with `docker run --rm -p 127.0.0.1:8000:8000 searchrank`. For an existing local run use

```sh
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/artifacts:/lab/artifacts:ro" -v "$PWD/models:/lab/models:ro" \
  searchrank python -m searchrank serve --profile local --container
```

[The optional notebook](../notebooks/kaggle.ipynb) imports project code. Use only inputs you are permitted to transfer. Provide preselected query/product rows for cross scoring, or the sorted product table for encoding. Output keys are product IDs or query/product pairs. On return call `searchrank.exchange.verified(job_path, output_path, kind)` and exhaust the iterator. It checks job digest, model revision, shard count and checksums, exact key order, finite values and shape before yielding each shard. Use the [import-results command](EXPERIMENTS.md#portable-inference) to validate all shards and activate them.
