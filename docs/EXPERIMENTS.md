# Repeat evaluation and local services

## What the evidence supports

[Run 20261227T192526447771Z](../reports/repeat/metrics.json) repeats the original 500 US test groups. We cannot prove a fresh holdout. Only fit and dev were used to choose models. The [manifest](../reports/repeat/manifest.json) freezes the judged-pool catalog of 56,155 items. Restrict conclusions to this sample. The earlier CPU pilot needed 662.7 s for product encoding alone. Even 350,000 items at that rate would exceed an hour. Full encoding and evaluation were deferred. Resume with `make full FLAGS=--research` after the downloads in the README. Validated vector shards are reused on restart.

The original [report](../reports/local-test.json) used code prefix `e816a884`. A later change to the plot's log scale changed the old revision to `b36fca39`. The two records remain historical. The current [verifier](../src/searchrank/verify.py) checks evaluation code, configuration, source, table hashes, decision, model fingerprint and [anonymous paired scores](../reports/repeat/paired.json). It recomputes the means, wins, losses and the 2,000-sample bootstrap. Missing local data or weights reduce the checks available.

```fish
make verify-report FLAGS="--report reports/repeat/metrics.json"
make verify-report FLAGS="--report reports/local-test.json"
make verify-report
```

The first command compares the published run with any active local artifacts. A new fit can change model bytes. Use the last command to check a different local run. Only use `make publish-report` to refresh the curated repeat snapshot intentionally. A changed decision, including just BM25 b, invalidates the displayed current metrics. The training key excludes trained parameters to avoid circular dependencies.

### Track A · judged items

All methods score the whole group. Only Exact counts for binary metrics. Hit@10 means at least one Exact in ten. AP@10 sums precision at each Exact rank through ten and divides by min(10, Exact count). MAP is the macro average. A group without Exact contributes zero to both metrics here. nDCG excludes zero IDCG. See [the definitions](../src/searchrank/metrics.py).

| Method | nDCG@10 | MAP@10 | Hit@10 |
| --- | ---: | ---: | ---: |
| Fixed fusion | 0.7120 | 0.5471 | 0.970 |
| Adaptive | 0.7151 | 0.5503 | 0.974 |
| XGBoost | 0.7235 | 0.5640 | 0.976 |
| CatBoost | 0.7266 | 0.5696 | 0.970 |
| LambdaMART | 0.7301 | 0.5729 | 0.976 |

The [router](../src/searchrank/routing.py) learns a BM25 weight from query length, digit-bearing tokens, mean token length and hyphen presence. Five folds group fit examples by normalized query. Ridge predictions on each held-out fold supply the training targets for the serving model. The observed dev advantage over fixed fusion was small, 0.70543 vs 0.70509. The preselected comparison remained LambdaMART vs fixed fusion. It won 239 queries and lost 204, leaving 57 ties. The mean paired difference was +0.01817 with 95% interval [0.00799, 0.02880].

[Training](../src/searchrank/train.py) uses the same feature matrix, groups and four dev trials per ranker with 100 rounds maximum and patience 10. LightGBM uses LambdaRank and scaled ESCI gains, XGBoost uses rank:ndcg, and CatBoost uses YetiRank with symmetric trees. Library losses, gain defaults and tree shapes differ. Final selection uses the same direct-gain evaluator. Dropping attributes reduced LightGBM dev nDCG from 0.72368 to 0.70811, dropping cosine to 0.70339. Inspect a product to see native additive contributions including bias, checked against raw predictions in [trees.py](../src/searchrank/trees.py).

On 20 hash-selected queries frozen before scoring, the cascade improved judged nDCG from 0.78868 to 0.80776. It reranks only the top 20 products. Its warm median reached 248.16 ms. All subset baselines are stored under `cascade_judged` and `cascade_retrieval`.

### Track B · catalog

Known Hit, MAP and recall omit groups with no known Exact. Unjudged results occupy ranks with unknown utility. CatBoost reached 0.45572 known recall@10, LambdaMART 0.45150 and fixed fusion 0.44266. See the [matched-subset plot](../reports/repeat/pareto.svg) and [original error analysis](../reports/RESULTS.md). Local examples under Benchmark include gains and losses with before and after rows.

## Development diagnostics

After `make setup`, `make setup-research`, model download and `make reproduce FLAGS=--research`, run the following separately from the project root.

```fish
make download-e5
make research FLAGS="--samples 100"
make sweep FLAGS="--samples 400"
make build-ann FLAGS="--backend hnsw --dim 384"
env PYTHONPATH=src .venv/bin/python -m searchrank search --query "wireless mouse" --method ranker --backend hnsw --dim 384 --options '{"suggestions":true}'
```

- [Lexical diagnostics](../reports/repeat/research.json) on the same 100 dev groups gave BM25 known recall@10 of 0.43393. Accent folding was neutral, stemming reached 0.45793 and noun lemmatization 0.45987. Requiring a contiguous title phrase reduced it to 0.05613. Repeated high-IDF terms from the top five titles raised the average to 0.44132 but displaced both known matches for craft wood stain (113568, 2/11 to 0/11) and lost the known hit for a university women's long-sleeve garment (78819, 1 to 0 recall). Turn on feedback only for a comparison.
- On the same dev groups, judged nDCG reached 0.74668 for [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2) and 0.71664 for MiniLM. E5 uses query and passage prefixes, masked mean pooling, 512-token truncation and unit length. This restricted comparison does not measure catalog recall. E5 shards are cached separately.
- [FAISS](../reports/repeat/ann-dev.json) measures vector lookup without encoding. For 384-D HNSW, M=32 and efSearch=128 gave 94.77% neighbor overlap@100 and 73.61% known recall@100 on 400 dev queries. Build time was 6.09 s, size 101,540,134 bytes, process RSS 804 MiB and per-query p50/p95 0.195/0.252 ms. The grid uses 100/128/256. Add `--legacy` to repeat 32/64/128 clamped at k. Build each required backend with `--backend flat|hnsw|exact` and `--dim 384|128|64`. PCA fits only fit-group items. An unfiltered search rescales candidate scores with original cosine. Filters use exact retrieval. Original exact 384 needs no extra build.
- For optional CUDA, run `make setup-gpu` then `make cuda-check`. Separate GPU wheels keep CPU inference as the default. [Parity checks](../reports/repeat/gpu.json) on an RTX 4060 Laptop GPU found maximum absolute errors of 7.08e-8 for embeddings and 1.82e-6 for cross scores with TF32 disabled. GPU memory readings are device-wide snapshots, reaching 290 MiB. No speedup is inferred. Without a usable CUDA provider the engine uses CPU.

## Portable inference

```fish
make export-job FLAGS="--kind dense"
make import-results INPUT=/path/to/returned/dense FLAGS="--kind dense"
make train FLAGS="--research --stem"
make export-job FLAGS="--kind cross --part test --samples 20"
make import-results INPUT=/path/to/returned/cross FLAGS="--kind cross"
make benchmark FLAGS="--cross 20"
```

Between each export and import, run [the notebook](../notebooks/kaggle.ipynb) on the permitted `artifacts/local/jobs/<kind>.parquet` with the matching kind. Retain the local job and sidecar. Return the entire output directory. Original keys, order, model revision, checksums, completeness, shapes and finite values are checked before switching the activation pointer. Rebuild any saved ANN indexes after changing the vectors. Local round trips were tested. Hosted Kaggle execution was not attempted.

## Local services

Use only on an isolated single-user machine. Published ports bind to loopback. The lab uses local trust for PostgreSQL and disabled Elasticsearch security. Keep raw jobs, service volumes and models private. Run `make smoke` first because Compose mounts the host artifacts over the image. Defaults are in [.env.example](../.env.example). Start one profile at a time on 16 GiB. Keep event capture off unless both databases are ready.

```fish
make up STACK=search
make elastic-index PROFILE=fixture
env SEARCHRANK_REDIS=redis://127.0.0.1:6379 make services-test INTEGRATIONS=elastic,redis
env SEARCHRANK_API=http://127.0.0.1:8000 make demo
make diagnose STACK=search
make stop STACK=search
make resume STACK=search
make stop STACK=search

make up STACK=analytics
make migrate
make track PROFILE=fixture
make services-test INTEGRATIONS=postgres,clickhouse,mlflow
make stop STACK=analytics

make up STACK=monitoring
make services-test INTEGRATIONS=grafana,prometheus
make stop STACK=monitoring
```

Stop the foreground demo with Ctrl+C. Stop and resume retain named volumes. For Amazon use `env SEARCHRANK_PROFILE=local SEARCHRANK_CROSS=1 make up STACK=search`, then `make elastic-index`, `make elastic-dev FLAGS="--samples 400"` and the API-backed demo from the README. Keep the profile aligned across all commands. `make track` sends parameters, software evidence, scores, model files and the selected report to local MLflow. The monitoring profile runs the API on its own. Grafana at port 3000 reads Prometheus on 9090. Requests, empty responses, errors, cache hits and latency have no identifier or query labels.

[Elasticsearch 8.17.3](https://www.elastic.co/pricing/faq/licensing) used the default ELv2 distribution with free Basic features. One shard, standard tokenization, lowercase, a single body and BM25 k1=1.2/b=0.75 gave [0.40561 known recall@10](../reports/repeat/elastic-dev.json) vs 0.39558 locally on 400 dev queries. Both break score ties by product ID. Local NFKC tokens retain internal hyphens and dots, and use exact document length. Lucene token boundaries, encoded length norms and field statistics can differ even with the same smoothed IDF formula. Index names depend on mapping and catalog. Batches upsert by ID. Alias switching requires the expected count and stale catalogs are rejected.

### Recording and simulation

With analytics running and migrated, start `env SEARCHRANK_EVENTS=1 SEARCHRANK_PG=postgresql://lab@127.0.0.1:5432/lab make api PROFILE=fixture` and the API-backed fixture demo. The session holds UUIDs. The search response carries the request context needed to POST actions to `/events`. Client retries should reuse event_id. Query hashes are pseudonymous and may be guessable. Raw queries are excluded. [PostgreSQL](../configs/postgres.sql) fixes one assignment per user and model. Live assignment alone does not impose a treatment. [ClickHouse](../configs/clickhouse.sql) reads deduplicated events with FINAL and separates simulated events by flag and version.

Zero results and changed queries within five minutes use all searches as denominator. Position CTR counts clicked impressions divided by impressions at that position. The ordered impression → click → cart → purchase funnel is scoped to one request, user, session, product and position over 30 minutes. Session click share counts sessions with an attributed click among sessions with a search.

`make simulate` writes [synthetic results](../reports/simulated.json) under artifacts/simulated. Seed 137, a 20% baseline, 2 percentage point MDE, 80% power and two-sided 5% alpha give a target of 6,510 per arm. The 13,520 simulated users received deterministic assignment. Clicked positions follow 60/30/10%. The primary outcome is any click per randomized user. Pearson SRM p=0.449. The pooled two-proportion test gave A/A p=0.221 and A/B p=0.00338. The simulated difference was +2.046 points with an unpooled 95% interval [+0.678, +3.414] points. This is a simulator check only.

### Local load

Start Redis and a local-profile API with `SEARCHRANK_REDIS=redis://127.0.0.1:6379`. Cache entries expire after 60 s and exclude event context. Repeat with LAB_CACHE 0/1 and 1/4 clients.

```fish
python3 -m venv .venv-load
.venv-load/bin/python -m pip install locust==2.48.0
env LAB_CACHE=1 .venv-load/bin/locust -f configs/locustfile.py --headless --host http://127.0.0.1:8000 -u 4 -r 4 -t 6s --only-summary
```

[Four short runs](../reports/repeat/locust.json) on a Core i7-12650H with 16 GiB RAM sent 1,092 BM25 requests without errors. Four repeated queries and 50 ms pacing produced four-client p95 of 6 ms with cache off and 5 ms with cache on. This workload cannot establish production throughput. A separate cold miss, warm hit and Redis outage check passed. Native loopback checks used PostgreSQL 16.8, Redis 7.2.7, ClickHouse 24.8.14.39, MLflow 3.19.0, Elasticsearch 8.17.3, Prometheus 3.5.0 and Grafana 12.1.1. Compose configuration validated. Docker Engine was unavailable for image builds and container lifecycle tests.
