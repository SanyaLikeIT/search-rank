# Historical local ESCI experiment

This report predates serving fingerprints. See the [repeat evaluation](../docs/EXPERIMENTS.md) for the current model comparison.

Run `20261227T131439529541Z` used seed 137 and the [pinned Amazon release](../DATA_CARD.md). [Metrics](local-test.json) contain the frozen decision, software, hardware, hashes, sample counts, timings and denominators. [The manifest](local-manifest.json) contains data audits. The local folder `artifacts/local/runs/<run>/` holds frozen.json, per_query.json and examples.json. These contain dataset-derived material and stay local.

## Design

[Tokenization](../src/searchrank/text.py) uses NFKC, case folding and internal dots and hyphens. The index stores sorted postings, raw frequencies and lengths. TF-IDF cosine uses raw TF with smoothed IDF `1 + ln((N+1)/(df+1))`. BM25 counts each query token once. Candidate scores use global catalog statistics. The phrase ablation adds 0.5 for a contiguous normalized title match.

[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) runs as a frozen CPU ONNX graph with attention-mask mean pooling, 256 WordPieces, float32 unit vectors, batch 16 and 512-row resumable shards. The [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) scores query/document pairs truncated at 512 tokens. Both use right-side truncation with the tokenizer's longest-first policy. Revisions and SHA-256 digests are in [the config](../configs/lab.json).

The two lexical channels each return up to 100 positive matches. Exact dense search returns up to 100 neighbors. The union is deduplicated. RRF adds `1/(60+rank)` for each one-based rank present. Missing lists contribute zero. Convex fusion rescored every product in the union, even if a channel missed it. Each channel uses min-max normalization within the current pool, mapping a constant channel to zero. All ties use ascending stable product key. Track A uses all judged candidates including zeros and no retrieval cutoff.

The ranker sees BM25, TF-IDF, cosine, model tokens, brand, color, numeric agreement and conflict, coverage, phrase, title length and missingness. No ranks or identifiers enter the model. The same feature function runs over complete judged groups and the catalog union. The latter can contain many unseen distractors.

## Development only

| Choice | Dev nDCG@10 |
| --- | ---: |
| BM25 k1=1.2, b=0.75 | 0.68433 |
| Stemming diagnostic, same parameters | 0.68607 |
| Phrase bonus | 0.68396 |
| Dense | 0.70324 |
| Fusion with BM25 weights 0.25 / 0.50 / 0.75 | 0.70509 / 0.70371 / 0.69596 |
| LambdaMART without attributes | 0.70811 |
| LambdaMART without cosine | 0.70339 |
| LambdaMART with all features | 0.72368 |

The default BM25 parameters won the four-point unstemmed grid. Stemming was a separate diagnostic. The phrase hypothesis failed on dev. LambdaMART chose 7 leaves, learning rate 0.1 and 34 trees after dev early stopping. The strongest simple method was fusion. That comparison was frozen before test. The attribute and cosine ablations reused the selected grid point. See [training](../src/searchrank/train.py).

## A · all judged test candidates

Direct gains I=0, C=0.01, S=0.1, E=1 use a log2(rank+1) discount. Ten is a project cutoff. Every query has equal weight. Zero-IDCG groups are counted and excluded only from mean nDCG. MRR uses Exact and gives zero on a miss. Precision always divides by ten, counting unfilled slots as misses. The 500 test queries all had Exact judgments.

| Method | nDCG@10 | MRR@10 | P@10 |
| --- | ---: | ---: | ---: |
| TF-IDF | .67646 | .71856 | .47640 |
| BM25 | .69413 | .75845 | .47920 |
| Phrase | .69448 | .75950 | .47920 |
| RRF | .70167 | .75976 | .48540 |
| Dense | .70409 | .76025 | .48220 |
| Fusion | .71197 | .77198 | .48700 |
| Ranker | .73015 | .78903 | .49580 |

**Primary difference** was +0.01817. Resampling paired per-query differences 2,000 times gave a percentile 95% interval of [+0.00799, +0.02880]. There were 239 wins, 204 losses and 57 ties. Slice intervals are exploratory and overlap. They have no multiple-comparison adjustment.

| Slice | n | Difference | 95% interval |
| --- | ---: | ---: | --- |
| At most 2 tokens | 99 | −.01007 | [−.03002, .00926] |
| Contains a digit | 106 | +.08915 | [.05703, .12321] |
| Contains a judged product brand | 85 | −.00161 | [−.02822, .03130] |
| At least 5 tokens | 136 | +.01908 | [−.00032, .03783] |

### Review of the largest changes

Use the query IDs to inspect the first ten before and after in the local per_query.json. Each row describes an observed shift in judged order. The interpretations are hypotheses about errors.

| Query ID | Δ | Observation |
| --- | ---: | --- |
| 40834 | +.9660 | Fitness tracker accessories filled the original top ten. The reranker put seven Exact trackers first. |
| 4163 | +.6280 | A pan shaped like the requested number moved from ninth to first ahead of a pack with the same count. |
| 3162 | +.4836 | A stool with the requested height replaced one an inch taller. |
| 49015 | +.4645 | A 300-unit pack replaced a 200-unit substitute. |
| 26916 | +.4545 | Exact clipboard results appeared at ranks two, three and six. The top item remained a substitute. |
| 71995 | −.3572 | A one-letter brand mismatch left the first four positions to substitute cutting mats. |
| 80693 | −.3333 | The only Exact among the first ten dropped from seventh to outside ten. Tokenization preserves the accent in piñata. |
| 51840 | −.3273 | A cable displaced an Exact charger. The Exact title uses “Quick” where the query asks for “fast”. |
| 67437 | −.2863 | A top ten of Exact shoes gave way to two Irrelevant results, including the new first item. |
| 75268 | −.2675 | A meter labeled Substitute rose to first. Strong lexical agreement did not settle instrument suitability. |

A truncation check on query 36327 found the requested size word “large” in the discarded bullet suffix for Exact product B082NT5R6M. It was absent from retained text. The item moved from fifth to eighth. A causal attribution would require another ablation.

## B · retrieval from all 56,155 products

| Method | Known Exact R@10 | R@50 | R@100 | Judged@10 | Unknown@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | .31917 | .59367 | .67437 | .43398 | .56602 |
| BM25 | .41068 | .66068 | .72163 | .56166 | .43834 |
| Phrase | .41075 | .66076 | .72163 | .56207 | .43793 |
| RRF | .41564 | .68188 | .77964 | .54720 | .45280 |
| Dense | .38875 | .66629 | .74082 | .51000 | .49000 |
| Fusion | .44266 | .73433 | .79668 | .57420 | .42580 |
| Ranker | .45150 | .71037 | .78780 | .54320 | .45680 |

Recall averages over queries with at least one known Exact. Judged share divides by the number returned up to ten, excluding empty returns. Lexical methods returned 9.782 products on average at this cutoff. The union covers .83226 of known Exact items. An oracle sorting the union by known gains could reach .88337 nDCG@10 relative to the complete judged ideal **if unjudged gains were zero**. This assumption can favor retrievers resembling the original pools. Unknown relevance remains unknown.

Ranker improved recall@10 by .00884 over fusion while recall@50 and @100 fell. This is consistent with differences in candidate distribution between training and serving. Fusion remains a reasonable choice for a broader downstream shortlist.

## Cost and cascade

Core i7-12650H, Linux, Python 3.14.10, CPU ONNX, two numerical threads. The engine loaded in 516 ms in the experiment process, first ranker response 8.04 ms. OS page cache was uncontrolled. The process peak was 895 MiB across the reproduction stages in that process. The profile occupied 235,340,498 bytes at measurement, excluding raw inputs and model files. Encoding was a preceding process taking 662.7 s, including shard writes. The benchmark phase took 25.46 s.

Each method received two warmups and 40 sequential engine calls over the same 20 hash-selected queries without query caching. Times include encoding where applicable. Percentiles from this small sample are descriptive. A separate 30-request loopback API test over dev queries recorded ranker p50/p95/p99 of 9.11/11.22/13.51 ms and 107.5 requests/s. The equivalent synthetic fixture test measured 2.13/2.75/3.72 ms.

| Method | p50 ms | p95 ms | p99 ms | Queries/s |
| --- | ---: | ---: | ---: | ---: |
| BM25 | .51 | 1.26 | 1.76 | 1557.5 |
| TF-IDF | .51 | 1.14 | 1.56 | 1642.4 |
| Phrase | 2.18 | 2.95 | 3.37 | 529.4 |
| RRF | 4.95 | 6.00 | 7.46 | 199.2 |
| Dense | 4.11 | 4.91 | 5.23 | 241.9 |
| Fusion | 4.90 | 5.83 | 6.99 | 201.1 |
| Ranker | 7.26 | 9.72 | 10.14 | 139.5 |
| Cascade | 247.63 | 309.41 | 314.99 | 4.2 |

The cross-encoder reorders up to 20 ranker results and preserves the tail. Compare only on the **same 20 queries**. Judged nDCG@10 was .79563 for fusion, .78868 for ranker and .80776 for cascade. Known Exact recall@10 was .50197, .47661 and .57187 respectively. This small subset does not establish a general advantage. The chart uses the matched subset, with a logarithmic time axis. Sub-microsecond differences between lexical medians should be treated as noise.

![Known Exact recall at ten versus median search latency](pareto.svg)

## ANN and PCA on 400 dev queries

[All 21 configurations](ann-dev.json) used inner product, ascending dense IDs, one insertion thread, two search threads, construction ef=80 for HNSW and k=100. Requested search ef values 32 and 64 both became 100. Only 128 is distinct. The batch timings exclude encoding. Up to 10,000 fit products supplied each PCA fit. Products and queries are projected identically and renormalized.

| Index | Bytes | ms/query | Overlap with same-dimension NumPy top 100 | Known Exact R@100 |
| --- | ---: | ---: | ---: | ---: |
| Flat 384 | 86,254,125 | .530 | .99990 | .73646 |
| HNSW 384, M=32, ef=128 | 101,540,134 | .115 | .94773 | .73609 |
| Flat 128 | 28,751,405 | .208 | .99988 | .69071 |
| Flat 64 | 14,375,725 | .127 | .99978 | .60021 |

The 128-D and 64-D exact neighbor sets overlapped the original by .72097 and .56380. Loss from projection is separate from loss due to approximate search. Even flat search differed slightly at the cutoff from NumPy. Tied scores and numerical order are possible explanations. HNSW increased memory at 384 dimensions. Its search-only gain should be weighed against query encoding and candidate scoring costs.
