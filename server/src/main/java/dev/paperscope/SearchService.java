package dev.paperscope;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/** Hybrid search: BM25 and dense candidates fused by RRF, optionally reranked by a cross-encoder. */
public final class SearchService {
    public static final int MAX_QUERY_CHARS = 10_000;
    public static final int MAX_K = 100;
    static final int CANDIDATES = 50;
    static final int RERANK_POOL = 25;
    static final int RRF_K = 60;

    private final SearchIndex index;
    private final Map<String, QueryEncoder> encoders;
    private final Scorer reranker;

    public SearchService(SearchIndex index, Map<String, QueryEncoder> encoders, Scorer reranker) {
        this.index = index;
        this.encoders = Map.copyOf(encoders);
        this.reranker = reranker;
    }

    public List<String> models() {
        return index.models().stream().filter(encoders::containsKey).sorted().toList();
    }

    public String defaultModel() {
        var models = models();
        return models.contains("finetuned") ? "finetuned" : models.getFirst();
    }

    public SearchResponse search(String query, int k, String model, boolean rerank) {
        long start = System.nanoTime();
        if (query == null || query.isBlank()) throw new BadRequest("query is empty");
        if (query.length() > MAX_QUERY_CHARS) {
            throw new BadRequest("query is longer than " + MAX_QUERY_CHARS + " characters");
        }
        if (k < 1 || k > MAX_K) throw new BadRequest("k must be between 1 and " + MAX_K);
        if (!models().contains(model)) {
            throw new BadRequest("unknown model '" + model + "'; available: " + String.join(", ", models()));
        }
        try {
            List<String> bm25 = index.bm25(query, CANDIDATES);
            List<String> dense = index.dense(model, encoders.get(model).embed(query), CANDIDATES);
            var fused = Rrf.fuse(List.of(bm25, dense), RRF_K);
            List<String> ids = new ArrayList<>(fused.keySet());
            float[] rerankScores = null;
            if (rerank && !ids.isEmpty()) {
                ids = ids.subList(0, Math.min(Math.max(k, RERANK_POOL), ids.size()));
                var passages = ids.stream().map(id -> index.paper(id).text()).toList();
                float[] s = reranker.score(query, passages);
                var order = IntStream.range(0, ids.size()).boxed()
                        .sorted(Comparator.comparingDouble(i -> -s[i])).toList();
                final List<String> pool = ids;
                ids = order.stream().map(pool::get).toList();
                rerankScores = new float[s.length];
                for (int i = 0; i < order.size(); i++) rerankScores[i] = s[order.get(i)];
            }
            var results = new ArrayList<SearchResponse.Result>();
            for (int i = 0; i < Math.min(k, ids.size()); i++) {
                String id = ids.get(i);
                Paper p = index.paper(id);
                var scores = new SearchResponse.Scores(
                        rank(bm25, id), rank(dense, id), fused.get(id),
                        rerankScores == null ? null : rerankScores[i]);
                results.add(new SearchResponse.Result(p.id(), p.title(), p.authors(), p.abstractText(), p.url(), scores));
            }
            return new SearchResponse(query, model, (System.nanoTime() - start) / 1_000_000, results);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Integer rank(List<String> list, String id) {
        int i = list.indexOf(id);
        return i < 0 ? null : i + 1;
    }
}
