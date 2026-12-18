package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SearchServiceTest {
    static SearchService service() throws Exception {
        Scorer longestFirst = (q, passages) -> {
            var s = new float[passages.size()];
            for (int i = 0; i < s.length; i++) s[i] = passages.get(i).length();
            return s;
        };
        return new SearchService(
                TestData.index(),
                Map.of("base", TestData.fixed(0, 0, 1), "finetuned", TestData.fixed(1, 0, 0)),
                longestFirst);
    }

    @Test
    void hybridCombinesKeywordAndVectorHits() throws Exception {
        var r = service().search("soil moisture", 3, "base", false);
        assertEquals("p3", r.results().getFirst().id()); // BM25 #1 and dense #2
        var top = r.results().getFirst().scores();
        assertEquals(1, top.bm25Rank());
        assertEquals(2, top.denseRank());
        assertNull(top.rerank());
    }

    @Test
    void modelSelectsTheVectors() throws Exception {
        var r = service().search("zzz", 1, "finetuned", false);
        assertEquals("p0", r.results().getFirst().id());
        assertEquals("finetuned", r.model());
    }

    @Test
    void rerankReordersAndReportsScores() throws Exception {
        var r = service().search("attention", 5, "base", true);
        assertNotNull(r.results().getFirst().scores().rerank());
        var scores = r.results().stream().map(x -> x.scores().rerank()).toList();
        for (int i = 1; i < scores.size(); i++) assert scores.get(i - 1) >= scores.get(i);
    }

    @Test
    void returnsAtMostK() throws Exception {
        assertEquals(2, service().search("attention", 2, "base", true).results().size());
    }

    @Test
    void rejectsBadInput() throws Exception {
        var s = service();
        assertThrows(BadRequest.class, () -> s.search("  ", 10, "base", false));
        assertThrows(BadRequest.class, () -> s.search("x".repeat(10_001), 10, "base", false));
        assertThrows(BadRequest.class, () -> s.search("ok", 10, "gpt-9", false));
        assertThrows(BadRequest.class, () -> s.search("ok", 0, "base", false));
        assertThrows(BadRequest.class, () -> s.search("ok", 101, "base", false));
    }

    @Test
    void listsModels() throws Exception {
        assertEquals(List.of("base", "finetuned"), service().models());
    }
}
