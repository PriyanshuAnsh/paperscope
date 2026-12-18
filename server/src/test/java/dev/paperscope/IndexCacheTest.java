package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class IndexCacheTest {
    @TempDir Path dir;

    @Test
    void reopensASavedIndexWithoutRebuilding() throws Exception {
        var built = SearchIndex.openOrBuild(dir, "v1", TestData.PAPERS, () -> Map.of("base", TestData.VECTORS));
        assertEquals(TestData.index().dense("base", new float[] {0, 0, 1}, 2), built.dense("base", new float[] {0, 0, 1}, 2));
        var reopened = SearchIndex.openOrBuild(dir, "v1", TestData.PAPERS, () -> {
            throw new AssertionError("vectors should not be loaded again");
        });
        assertEquals(java.util.List.of("p2", "p3"), reopened.dense("base", new float[] {0, 0, 1}, 2));
        assertEquals("p3", reopened.bm25("soil moisture", 1).getFirst());
        assertEquals(java.util.Set.of("base"), reopened.models());
    }

    @Test
    void rebuildsWhenTheInputsChange() throws Exception {
        SearchIndex.openOrBuild(dir, "v1", TestData.PAPERS, () -> Map.of("base", TestData.VECTORS));
        var rebuilt = SearchIndex.openOrBuild(dir, "v2", TestData.PAPERS,
                () -> Map.of("base", TestData.VECTORS, "finetuned", TestData.VECTORS));
        assertEquals(java.util.Set.of("base", "finetuned"), rebuilt.models());
        assertTrue(Files.exists(dir.resolve("fingerprint")));
    }
}
