package dev.paperscope;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

/** Reads the files written by `python -m paperscope embed` (see pipeline/src/paperscope/export.py). */
public final class CorpusLoader {
    public static List<Paper> papers(Path corpusJsonl) throws IOException {
        var mapper = JsonMapper.shared();
        var out = new ArrayList<Paper>();
        try (var lines = Files.lines(corpusJsonl)) {
            for (var line : (Iterable<String>) lines::iterator) {
                if (line.isBlank()) continue;
                JsonNode n = mapper.readTree(line);
                var authors = new ArrayList<String>();
                n.get("authors").forEach(a -> authors.add(a.asString()));
                out.add(new Paper(n.get("id").asString(), n.get("title").asString(),
                        n.get("abstract").asString(), List.copyOf(authors), n.get("url").asString()));
            }
        }
        return out;
    }

    /** Raw row-major little-endian float32, one row per paper. */
    public static float[][] vectors(Path file, int rows) throws IOException {
        long bytes = Files.size(file);
        if (rows == 0 || bytes % (4L * rows) != 0) {
            throw new IllegalArgumentException(file + ": " + bytes + " bytes do not split into " + rows + " rows");
        }
        int dim = (int) (bytes / 4 / rows);
        var buf = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[][] v = new float[rows][dim];
        for (float[] row : v) buf.get(row);
        return v;
    }

    private CorpusLoader() {}
}
