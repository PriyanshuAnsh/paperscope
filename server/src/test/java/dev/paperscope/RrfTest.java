package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import org.junit.jupiter.api.Test;

class RrfTest {
    @Test
    void itemsHighInBothListsWinAndScoresMatchTheFormula() {
        var fused = Rrf.fuse(List.of(List.of("a", "b", "c"), List.of("b", "a", "d")), 60);
        assertEquals(List.of("a", "b", "c", "d"), List.copyOf(fused.keySet()));
        assertEquals(1.0 / 61 + 1.0 / 62, fused.get("a"), 1e-12);
        assertEquals(1.0 / 63, fused.get("c"), 1e-12);
    }

    @Test
    void emptyListsGiveEmptyResult() {
        assertEquals(0, Rrf.fuse(List.of(List.of(), List.of()), 60).size());
    }
}
