package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class CorpusLoaderTest {
    @TempDir Path dir;

    void writeVectors(Path path, float... values) throws Exception {
        var buf = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) buf.putFloat(v);
        Files.write(path, buf.array());
    }

    @Test
    void readsCorpusWrittenByThePipeline() throws Exception {
        Files.writeString(dir.resolve("corpus.jsonl"), """
                {"id": "2501.00001", "title": "T", "abstract": "A.", "authors": ["X", "Y"], "categories": ["cs.LG"], "published": "2025-01-01", "url": "https://arxiv.org/abs/2501.00001"}
                {"id": "2501.00002", "title": "U", "abstract": "B.", "authors": [], "categories": ["cs.CL"], "published": "2025-01-02", "url": "https://arxiv.org/abs/2501.00002"}
                """);
        var papers = CorpusLoader.papers(dir.resolve("corpus.jsonl"));
        assertEquals(2, papers.size());
        assertEquals(new Paper("2501.00001", "T", "A.", java.util.List.of("X", "Y"), "https://arxiv.org/abs/2501.00001"),
                papers.getFirst());
    }

    @Test
    void readsLittleEndianFloat32Rows() throws Exception {
        writeVectors(dir.resolve("v.f32"), 1, 2, 3, 4, 5, 6);
        float[][] v = CorpusLoader.vectors(dir.resolve("v.f32"), 2);
        assertEquals(2, v.length);
        assertArrayEquals(new float[] {4, 5, 6}, v[1]);
    }

    @Test
    void rejectsVectorFileThatDoesNotMatchCorpus() throws Exception {
        writeVectors(dir.resolve("v.f32"), 1, 2, 3, 4, 5);
        assertThrows(IllegalArgumentException.class, () -> CorpusLoader.vectors(dir.resolve("v.f32"), 2));
    }
}
