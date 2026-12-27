# SearchRank

When does a more expensive search method improve the first ten products? SearchRank runs CPU experiments on English Amazon ESCI Task 1. It separates sorting a fixed list of judged products from finding candidates in a catalog of 56,155 items.

**Repeat evaluation.** On the same 500 official test queries used in the original experiment, LambdaMART improved judged nDCG@10 by **0.0182** over dev-selected score fusion. Warm catalog search took **7.30 ms** at the median versus **5.07 ms** for fusion. Numeric queries benefited most. For short queries, the observed average fell and the interval includes zero.

[Russian defense guide](DEFENSE.md) · [Data card](DATA_CARD.md) · [Runbook](docs/RUNBOOK.md) · [Repeat evaluation and service guide](docs/EXPERIMENTS.md) · [Historical results and failure analysis](reports/RESULTS.md)

## Try it in three commands

Run from the project directory with Python 3.14 and Make. Setup needs access to wheels. Smoke and demo then work offline.

```sh
make setup
make smoke
make demo
```

Open [localhost:8501](http://127.0.0.1:8501). The default demo uses 80 invented products. The fixture has no transformer weights. Use `make test` and `make lint` to check the code.

![Streamlit showing the synthetic Nova X100 search and term scores](docs/fixture-demo.png)

## Reproduce the Amazon experiment

```sh
make doctor
make setup-research
make download
make models
make reproduce FLAGS=--research
make verify-report
env SEARCHRANK_CROSS=1 make demo-local
```

For a shared engine, start `make api FLAGS="--cross 1"` and run `env SEARCHRANK_API=http://127.0.0.1:8000 make demo PROFILE=local` in a second terminal. The historical viewer works without local models. Match the cascade setting to the run to see its metrics in Benchmark. The optional full profile uses `make full FLAGS=--research` and `env SEARCHRANK_CROSS=1 make demo PROFILE=full`. It covers all eligible US groups and costs considerably more than the sampled local profile.

The two download commands fetch pinned inputs and frozen models. Skip the first download and pass `INPUT=/path/to/files` to reproduce for local Parquet. The [runbook](docs/RUNBOOK.md) covers fish commands, resuming, lexical-only runs, an optional [Kaggle notebook](notebooks/kaggle.ipynb), Docker volumes and the full profile. The [data card](DATA_CARD.md) explains distribution conditions and the opt-in tasksource fallback.

```mermaid
flowchart LR
    A[ESCI US Task 1] --> B[Audit and group split]
    B --> C[Fixed catalog]
    C --> D[BM25 and TF-IDF]
    C --> E[MiniLM dot products]
    D --> F[Shared features]
    E --> F
    B --> G[Fit and dev groups]
    G --> H[Select and freeze]
    F --> H
    H --> I[Judged reranking]
    H --> J[Catalog retrieval]
    J --> K[CLI / FastAPI / Streamlit]
    B --> L[Test judgments]
    L --> M[Offline metrics]
    I --> M
    J --> M
```

### Track A · all judged candidates

| Method | nDCG@10 | MRR@10 | Precision@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0.6941 | 0.7585 | 0.4792 |
| MiniLM | 0.7041 | 0.7603 | 0.4822 |
| Score fusion | 0.7120 | 0.7720 | 0.4870 |
| Adaptive fusion | 0.7151 | 0.7840 | 0.4888 |
| XGBoost | 0.7235 | 0.7804 | 0.4932 |
| CatBoost | 0.7266 | 0.7814 | 0.4940 |
| LambdaMART | **0.7301** | **0.7890** | **0.4958** |

### Track B · search the entire sampled catalog

| Method | Known Exact recall@10 | Recall@100 | Unjudged share@10 | Warm p50, ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.4107 | 0.7216 | 0.4383 | 0.73 |
| MiniLM | 0.3888 | 0.7408 | 0.4900 | 4.20 |
| Score fusion | 0.4427 | 0.7967 | 0.4258 | 5.07 |
| LambdaMART | 0.4515 | 0.7878 | 0.4568 | 7.30 |

Quality uses all 500 test queries. Latencies come from 40 warm searches on 20 fixed queries. The catalog is drawn from judged pools. Unjudged products have unknown relevance. Ranker gains on the judged list can shrink or reverse when the candidate distribution changes. No conversion effect can be inferred.

[Run metrics](reports/repeat/metrics.json) · [Split audit](reports/repeat/manifest.json) · [ANN sweep](reports/repeat/ann-dev.json) · [Matched-subset Pareto chart](reports/repeat/pareto.svg)

## Three-minute walkthrough

1. **0–60 seconds.** In the offline demo, select **Nova X100**. Compare BM25 and ranker. Open Inspect and explain the camera and its case. They tie under the fixture's tuned BM25 despite different purposes.
2. **60–120 seconds.** Select **sneakers** with BM25. The judged Exact item F180 says “running shoes” and receives no lexical match. Open Benchmark to see the judgments. The fixture ranker cannot recover this missing product. Try **qzxunknown** for an empty result.
3. **120–180 seconds.** Open the real [test report](reports/RESULTS.md). Compare numeric and short queries, inspect the loss on query 51840, then compare the cascade and its baselines on the same 20 queries.

For the API run `make api PROFILE=fixture` in another terminal. Use `make load PROFILE=fixture FLAGS="--samples 30 --method ranker"` for a sequential localhost check.

```sh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"query":"Nova X100","k":3,"method":"ranker"}'
curl -s http://127.0.0.1:8000/products/F000
curl -s http://127.0.0.1:8000/explain -H 'Content-Type: application/json' -d '{"query":"Nova X100","product_id":"F000"}'
```

## Decision log

- **Exact vectors for serving.** A contiguous 384-D matrix fits this local profile. FAISS Flat and HNSW are optional candidate selectors. The engine rescores the union with the original vectors.
- **Two estimands.** Reranking every judged product exposes ranking changes. Whole-catalog retrieval exposes omissions and incomplete judgments.
- **Fixed weights before test.** The dev winner was 25% query-normalized BM25 and 75% normalized MiniLM. Compare learned features to that strong baseline.
- **Optional cascade.** The cross-encoder raised subset quality but added roughly 240 ms of median cross scoring. It stays opt-in.

## Evidence for a CV

- Built and validated a reproducible CPU product-search benchmark with [601,354 audited English judgments](reports/local-manifest.json), grouped splits and two evaluation tracks.
- Trained a LambdaMART reranker that raised [repeat-test nDCG@10 from 0.7120 to 0.7301](reports/repeat/metrics.json) on 500 sampled queries, with a paired bootstrap interval of +0.0080 to +0.0288 for the difference.
