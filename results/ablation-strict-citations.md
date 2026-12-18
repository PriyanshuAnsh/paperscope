### test set (195 queries)

| variant | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|
| BM25 | 0.933 | 0.840 | 0.862 |
| dense: base | 0.954 | 0.868 | 0.889 |
| dense: ft-questions | 0.969 | 0.893 | 0.913 |
| dense: ft-citations | 0.974 | 0.898 | 0.917 |
| dense: ft-both | 0.974 | 0.916 | 0.931 |
| hybrid (BM25 + best dense, RRF) | 0.980 | 0.903 | 0.921 |

### held-out citations (1740 queries)

| variant | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|
| BM25 | 0.107 | 0.037 | 0.053 |
| dense: base | 0.127 | 0.041 | 0.060 |
| dense: ft-questions | 0.133 | 0.043 | 0.064 |
| dense: ft-citations | 0.144 | 0.047 | 0.069 |
| dense: ft-both | 0.164 | 0.053 | 0.078 |
| hybrid (BM25 + best dense, RRF) | 0.147 | 0.048 | 0.070 |

### held-out citations, unseen citing papers (500 queries)

| variant | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|
| BM25 | 0.147 | 0.049 | 0.072 |
| dense: base | 0.182 | 0.056 | 0.086 |
| dense: ft-questions | 0.178 | 0.059 | 0.087 |
| dense: ft-citations | 0.199 | 0.064 | 0.096 |
| dense: ft-both | 0.205 | 0.067 | 0.099 |
| hybrid (BM25 + best dense, RRF) | 0.187 | 0.064 | 0.093 |
