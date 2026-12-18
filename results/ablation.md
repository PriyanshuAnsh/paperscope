### test set (195 queries)

| variant | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|
| BM25 | 0.933 | 0.840 | 0.862 |
| dense: base | 0.954 | 0.868 | 0.889 |
| dense: ft-questions | 0.969 | 0.893 | 0.913 |
| dense: ft-citations | 0.974 | 0.898 | 0.917 |
| dense: ft-both | 0.974 | 0.916 | 0.931 |
| hybrid (BM25 + best dense, RRF) | 0.980 | 0.903 | 0.921 |
| hybrid + reranker | 0.985 | 0.926 | 0.940 |

### held-out citations (1740 queries)

| variant | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|
| BM25 | 0.107 | 0.037 | 0.053 |
| dense: base | 0.127 | 0.041 | 0.060 |
| dense: ft-questions | 0.133 | 0.043 | 0.064 |
| dense: ft-citations | 0.144 | 0.047 | 0.069 |
| dense: ft-both | 0.164 | 0.053 | 0.078 |
| hybrid (BM25 + best dense, RRF) | 0.147 | 0.048 | 0.070 |
| hybrid + reranker | 0.139 | 0.044 | 0.065 |
