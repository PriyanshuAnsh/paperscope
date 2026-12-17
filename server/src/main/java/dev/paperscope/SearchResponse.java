package dev.paperscope;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record SearchResponse(
        String query, String model, @JsonProperty("took_ms") long tookMs, List<Result> results) {

    public record Result(
            String id,
            String title,
            List<String> authors,
            @JsonProperty("abstract") String abstractText,
            String url,
            Scores scores) {}

    /** Ranks are 1-based; null when the paper was not in that list's top candidates. */
    public record Scores(
            @JsonProperty("bm25_rank") Integer bm25Rank,
            @JsonProperty("dense_rank") Integer denseRank,
            double rrf,
            Float rerank) {}
}
