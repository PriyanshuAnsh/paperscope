# Test set

`testset.jsonl` holds 195 search queries, each with the one arXiv paper that should be found.

How it was made:

1. 200 papers were held out of all training data (`splits.json`, seed 0). Their citation pairs were dropped too.
2. Qwen2.5-7B-Instruct (AWQ) wrote three candidate questions for each paper from its title and abstract.
3. Claude (Opus 5.5) reviewed every paper against the rubric below. It rewrote the queries in its own words, so most queries share few exact words with the paper. 5 papers were rejected.

The test set is **LLM-reviewed, not human-checked**. Treat the absolute scores with that in mind; the comparison between search methods is the main result.

## Rubric

- **Specific**: among 50,000 ML papers, this paper should be one of the best answers. Reject topics so broad that hundreds of papers fit equally ("benchmark functions for optimization").
- **Natural**: phrased as a researcher would type it into a search box: a topic or a question, not the paper's title.
- **Paraphrased**: avoid the paper's coined method names and distinctive phrases (e.g. "DOSE3", "SFNet"), so the query tests meaning, not keyword overlap. Plain domain terms (LiDAR, Kyrgyz, KV cache) stay.
- **Answerable from the abstract**: no details only the full text would show.
