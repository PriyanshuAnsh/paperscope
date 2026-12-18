# paperscope

Semantic search over 50,000 recent arXiv machine-learning papers. Describe the paper you are
looking for in plain language ("why CLIP mixes up which color belongs to which object") and get
the papers that match the idea, even when they share few of your words.

The project covers the whole path from raw data to a running service:

- a **Python pipeline** that collects papers and citations, generates training questions with an
  LLM, fine-tunes an embedding model, measures every search method against held-out tests and
  exports the models to ONNX;
- a **Java service** (Spring Boot, Lucene, ONNX Runtime) that serves hybrid keyword + vector search;
- a **React page** that shows the base and fine-tuned models side by side.

## Results

Fine-tuning `BAAI/bge-small-en-v1.5` (33M parameters) on LLM-written questions and citation
pairs improves every metric on all three tests. Adding keyword search and a reranker on top helps
on the question test set but not on the citation tests.

![Recall@10 and nDCG@10 for each search method](results/ablation.png)

**Test set:** 195 search queries, each with the one paper that answers it.

| method | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 (keywords only) | 0.933 | 0.840 | 0.862 |
| embeddings, base model | 0.954 | 0.868 | 0.889 |
| fine-tuned on questions | 0.969 | 0.893 | 0.913 |
| fine-tuned on citations | 0.974 | 0.898 | 0.917 |
| **fine-tuned on both** | 0.974 | 0.916 | 0.931 |
| hybrid: BM25 + fine-tuned (RRF) | 0.980 | 0.903 | 0.921 |
| hybrid + cross-encoder reranker | **0.985** | **0.926** | **0.940** |

**Held-out citations:** 1,740 queries. The query is a paper's title, and the answers are the
papers it cites, using citation links that were kept out of training.

| method | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 0.107 | 0.037 | 0.053 |
| embeddings, base model | 0.127 | 0.041 | 0.060 |
| fine-tuned on questions | 0.133 | 0.043 | 0.064 |
| fine-tuned on citations | 0.144 | 0.047 | 0.069 |
| **fine-tuned on both** | **0.164** | **0.053** | **0.078** |
| hybrid: BM25 + fine-tuned (RRF) | 0.147 | 0.048 | 0.070 |
| hybrid + cross-encoder reranker | 0.139 | 0.044 | 0.065 |

**Strict citations:** held-out links are sampled per link, so for most of the 1,740 queries above
the citing paper's title was also a training query (for its other references). The 500 queries
whose citing paper never appears in training are the clean test:

| method | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 0.147 | 0.049 | 0.072 |
| embeddings, base model | 0.182 | 0.056 | 0.086 |
| fine-tuned on questions | 0.178 | 0.059 | 0.087 |
| fine-tuned on citations | 0.199 | 0.064 | 0.096 |
| **fine-tuned on both** | **0.205** | **0.067** | **0.099** |
| hybrid: BM25 + fine-tuned (RRF) | 0.187 | 0.064 | 0.093 |

(The reranker was not run on this subset: it takes about 3 s per query on a laptop CPU. Full
tables: [results/](results/).)

What the numbers say:

- **Fine-tuning works on both tasks.** MRR goes from 0.868 to 0.916 on the test set (the right
  paper moves up the list). On citations nDCG rises 30% (0.060 to 0.078), but part of that comes
  from titles seen in training; on the strict subset the gain is 15% (0.086 to 0.099).
- **The two kinds of training data add up.** Questions alone and citations alone each help; the
  model trained on both is best on every dense metric.
- **Hybrid search and reranking are not free wins.** Plain hybrid (BM25 + fine-tuned) scores
  below the fine-tuned model alone on every test; only hybrid plus the reranker beats it, and only
  on the question test set. On citations both pull the fine-tuned model down: BM25 and an
  off-the-shelf MS MARCO reranker know nothing about "which papers does this paper build on".
  The demo still serves hybrid search, because keyword matching rescues queries that are exact
  names, acronyms or rare terms, which these tests barely contain. The reranker is opt-in.

Serving on an 8 GB M1 Mac (CPU only): 25–60 ms per query without the reranker, about 3 s with
it (25 abstracts of ~420 tokens through a cross-encoder). Startup takes 9 s; the first start
builds and saves the Lucene index in about 80 s.

## How it works

```
PYTHON PIPELINE (pipeline/)                      JAVA SERVICE (server/)          REACT (web/)
arXiv API ─► 50k papers (24 months, 5 cats)      Spring Boot                     search page
OpenAlex ──► citation links in the collection    Lucene: BM25 + HNSW vectors     base / fine-tuned /
split by paper: 200 test papers held out         ONNX Runtime: query encoder,      compare
Qwen2.5-7B (vLLM) ─► 59.5k questions for 20k     cross-encoder reranker          rank-shift markers
fine-tune bge-small (MNRL, in-batch negatives)   RRF fusion                      score breakdown
ablation on test set + held-out citations
export: ONNX models, vectors, parity files ───► loaded at startup
```

- **Data.** 50,000 papers from cs.LG, cs.CL, cs.AI, cs.CV and stat.ML, January 2025 to December
  2026, capped at 2,100 per month so that older papers are present for papers to cite. References
  come from OpenAlex; 19,561 citation links stay inside the collection.
- **No leakage.** The split is by paper. The 200 test papers, their questions and every citation
  link that touches them are excluded from training. 10% of the remaining citation links are held
  out as the second test.
- **Training data.** Qwen2.5-7B-Instruct (AWQ), served with vLLM on a rented RTX 4080 SUPER, wrote
  three search questions for each of 20,000 papers (59,533 after filtering out near-copies of the
  title). Citation pairs are (citing paper's title, cited paper). Each is trained with
  MultipleNegativesRankingLoss: every other paper in the batch of 64 is a negative.
- **Query prefix.** bge models expect queries to start with an instruction. The prefix is defined
  once in Python, written into the exported model's `config.json`, and applied by Java from there.
- **Python/Java parity.** The exported ONNX graphs include pooling and normalization, so Java only
  tokenizes and runs one graph. Tests in both languages check fixed sentences against the
  sentence-transformers output: embeddings must agree to cosine ≥ 0.9999 and reranker scores to
  within 0.001.
- **Hybrid search.** BM25 and vector search each return 50 candidates, which are merged with
  Reciprocal Rank Fusion (k = 60), so no score calibration is needed. The optional reranker
  re-orders the top 25.

## The test set

Queries were drafted by the same LLM from each test paper's title and abstract, then reviewed by
Claude (Opus 5.5) against a written rubric ([eval/README.md](eval/README.md)). The review rewrote
the queries in plain language and kept 195 of 200 papers. **The test set was not checked by a
person.** Read the absolute scores with that in mind; the comparison between methods is the
result.

## Limitations

- The test set is easy for every method (BM25 already finds 93% of answers in its top 10): each
  query describes one specific paper. Differences on 195 queries are a handful of queries, and no
  confidence intervals are reported.
- Citation prediction from a title alone is a hard, noisy task; low absolute numbers are expected.
  The held-out links were sampled per link rather than per citing paper, which leaks query titles
  into training; the strict 500-query subset above corrects for that. A v2 should hold out whole
  citing papers.
- The reranker default (off) was chosen by looking at these same test sets.
- The reranker is used off the shelf (MS MARCO) and was not fine-tuned.
- The ablation uses exact vector search and `bm25s`; the Java service uses approximate HNSW and
  Lucene's English analyzer (with stemming), so its rankings can differ slightly from the tables.

## Running it

Requirements: Python 3.12+ with [uv](https://docs.astral.sh/uv/), Java 25 with Maven, Node 24.
Pipeline output goes to `~/paperscope-data` (override with `PAPERSCOPE_DATA`).

```bash
cd pipeline
uv sync
uv run python -m paperscope fetch          # arXiv metadata -> papers.jsonl
uv run python -m paperscope citations      # OpenAlex references -> openalex.jsonl
uv run python -m paperscope split          # test / training split -> splits.json

# Question generation needs an OpenAI-compatible server, e.g. on a GPU:
#   vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --served-model-name Qwen/Qwen2.5-7B-Instruct
uv run python -m paperscope qgen           # -> queries.jsonl
uv run python -m paperscope draft          # test-question drafts -> testset_draft.jsonl
uv run python -m paperscope review         # interactive review -> testset.jsonl

uv run python -m paperscope train --name ft-questions --no-citations
uv run python -m paperscope train --name ft-citations --no-questions
uv run python -m paperscope train --name ft-both
uv run python -m paperscope embed          # corpus vectors for every model
uv run python -m paperscope ablation       # -> ~/paperscope-data/results/ablation.{md,json,png}
uv run python -m paperscope export         # ONNX models for the server
```

The committed test set is in `eval/testset.jsonl`; copy it to `~/paperscope-data/testset.jsonl`
to skip the drafting and review steps.

Then build the page into the server and start it:

```bash
cd web && npm ci && npm run build && cd ..
cd server && mvn -B package -DskipTests && java -Xmx2g -jar target/paperscope-server-0.1.0.jar
```

Open http://localhost:8080. The API is
`GET /api/search?q=...&k=10&model=base|finetuned&rerank=false` and `GET /api/models`.

Tests: `uv run pytest -q` (add `-m "not slow"` to skip model downloads), `mvn -B test`,
`npm test`.

## Credits

Paper metadata from the [arXiv API](https://info.arxiv.org/help/api/) (thank you to arXiv for use
of its open access interoperability); citations from [OpenAlex](https://openalex.org) (CC0).
Models: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
[cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2),
[Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ).

## License

MIT
