# SearchRank data card

## Provenance and distribution

Chandan K. Reddy, Lluís Màrquez, Fran Valero, Nikhil Rao, Hugo Zaragoza, Sambaran Bandyopadhyay, Arnab Biswas, Anlu Xing and Karthik Subbian. [Shopping Queries Dataset](https://arxiv.org/abs/2206.06588), 2022. See [Amazon Science](https://www.amazon.science/code-and-datasets/shopping-queries-dataset-a-large-scale-esci-benchmark-for-improving-product-search), the [Task 1 definitions](https://github.com/amazon-science/esci-data) and the [pinned distribution](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5/shopping_queries_dataset).

The repository [LICENSE](https://github.com/amazon-science/esci-data/blob/main/LICENSE) identifies Apache 2.0. Its [NOTICE](https://github.com/amazon-science/esci-data/blob/main/NOTICE) reserves Amazon and affiliate rights. The linked distribution directory contained two LFS Parquet objects and a CSV. I found no separate data terms file there or grant on the Amazon Science landing page that settled redistribution of product content. This lab keeps inputs, text, per-query examples, embeddings, learned models and local databases out of source control. Review applicable permissions before transferring any dataset or output. The demo screenshot uses invented fixture records.

The official inputs below were retrieved on 2026-12-27 UTC. Filenames begin with `shopping_queries_dataset_`. The first two hashes were checked against Git LFS pointers.

| Suffix | Rows | SHA-256 |
| --- | ---: | --- |
| examples.parquet | 2,621,288 | `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
| products.parquet | 1,814,924 | `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |
| sources.csv | 130,652 | `a5fed8ecc016443de40bf3c63098f0e3f23bbe4daa4236f1c38b8c3184778c50` |

The repository overview reports 2,621,738 examples for the larger release. The pinned examples file has 450 fewer rows. The discrepancy is outside the verified US Task 1 counts. Its cause is unknown. The [machine-readable audit](reports/local-manifest.json) records schemas, observed strata, checksums and transformations. The optional source CSV is counted and hashed only.

## Sampling and labels

DuckDB projects the relevant columns and selects `product_locale='us'` and `small_version=1`. Every selected product must match exactly one metadata record by locale and product ID. Invalid labels, duplicate pairs, duplicate official product keys, inconsistent query records, conflicting metadata and unmatched IDs fail closed. Missing titles become empty strings with missingness features. HTML tags, scripts and style bodies are removed and bullet text is capped at 256 characters. IDs are reversible through the product table, in ascending product-key order.

| Before sampling | Queries | Pairs | Difference from English Task 1 reference |
| --- | ---: | ---: | --- |
| Official train | 20,888 | 419,653 | 0 |
| Official test | 8,956 | 181,701 | 0 |

All 601,354 labels are accounted for. The audit found 261,527 E, 211,191 S, 27,189 C and 101,447 I. No duplicate product keys, missing products, duplicate pairs or null US titles were found. Five normalized texts crossed the official split. Their train-side groups are quarantined before dev selection. Test stays official.

A SHA-256 bucket of seed 137 and normalized text assigns buckets 0–14 of 100 to development. Equivalent spellings under this tokenizer share a bucket. An independent deterministic ordering of query IDs selects whole groups within each partition. No individual product is sampled from a retained group. The resulting 56,155-product catalog is conditioned on judged pools, including test products. Only public product attributes are visible to indexing. The full profile includes quarantined products in the catalog and records quarantine separately from fit, dev and test.

| Local | Queries | E | S | C | I | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 2,000 | 17,218 | 14,310 | 1,896 | 6,828 | 40,252 |
| Dev | 400 | 3,597 | 2,615 | 405 | 1,347 | 7,964 |
| Test | 500 | 4,206 | 3,533 | 496 | 1,702 | 9,937 |

ESCI supplies graded relevance. The lab has no prices, inventory, clicks, sales, ratings, user histories or conversion outcomes.

## Alternative sources

[tasksource/esci](https://huggingface.co/datasets/tasksource/esci/tree/8113b17a5d4099e20243282c926f1bc1a08a4d13) is an opt-in third-party prejoin at revision `8113b17a5d4099e20243282c926f1bc1a08a4d13`. Its card lists Apache 2.0. Original attribution still applies. The reader gets train/test from the 11 train and 4 test shard names, maps spelled-out labels, checks repeated metadata and ignores the additional product_text field. A generated manifest records the input columns, row counts and differences from the official reference. No equivalence is assumed. The real run used Amazon exclusively. Synthetic data is generated separately by [fixture.py](src/searchrank/fixture.py).
