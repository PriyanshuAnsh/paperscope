package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

class SearchIndexTest {
    @Test
    void bm25FindsKeywordMatches() throws Exception {
        var index = TestData.index();
        assertEquals("p3", index.bm25("soil moisture", 5).getFirst());
        assertEquals(Set.of("p0", "p4"), Set.copyOf(index.bm25("attention", 2)));
    }

    @Test
    void bm25ToleratesLuceneSyntaxInQueries() throws Exception {
        var index = TestData.index();
        assertEquals("p1", index.bm25("graph AND \"neural (networks", 5).getFirst());
        assertEquals(List.of(), index.bm25("*** ??? :::", 5));
    }

    @Test
    void denseReturnsNearestVectorsFirst() throws Exception {
        var index = TestData.index();
        assertEquals(List.of("p2", "p3"), index.dense("base", new float[] {0, 0, 1}, 2));
    }

    @Test
    void knowsItsModelsAndPapers() throws Exception {
        var index = TestData.index();
        assertEquals(Set.of("base", "finetuned"), index.models());
        assertEquals("Diffusion models beat GANs", index.paper("p2").title());
    }
}
