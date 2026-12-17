package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

/** Java must reproduce the Python embeddings and reranker scores. Skipped without exported models. */
class OnnxParityTest {
    static final Path MODELS = DataDir.resolve().resolve("serve/models");

    @ParameterizedTest
    @ValueSource(strings = {"base", "ft-both"})
    void embedderMatchesPython(String name) throws Exception {
        Path dir = MODELS.resolve(name);
        assumeTrue(Files.exists(dir.resolve("parity.json")), "no exported model " + name);
        JsonNode parity = JsonMapper.shared().readTree(dir.resolve("parity.json").toFile());
        try (var embedder = new Embedder(dir)) {
            for (int i = 0; i < parity.get("texts").size(); i++) {
                float[] got = embedder.embedRaw(parity.get("texts").get(i).asString());
                JsonNode want = parity.get("embeddings").get(i);
                double cos = 0;
                for (int j = 0; j < got.length; j++) cos += got[j] * want.get(j).asDouble();
                assertTrue(cos >= 0.9999, name + " text " + i + " cos=" + cos);
            }
        }
    }

    @Test
    void embedderAddsTheQueryPrefix() throws Exception {
        Path dir = MODELS.resolve("base");
        assumeTrue(Files.exists(dir.resolve("parity.json")), "no exported base model");
        JsonNode parity = JsonMapper.shared().readTree(dir.resolve("parity.json").toFile());
        String prefixed = parity.get("texts").get(0).asString();
        String bare = prefixed.substring(prefixed.indexOf(": ") + 2);
        try (var embedder = new Embedder(dir)) {
            float[] a = embedder.embed(bare);
            float[] b = embedder.embedRaw(prefixed);
            for (int j = 0; j < a.length; j++) assertEquals(b[j], a[j], 1e-6);
        }
    }

    @Test
    void rerankerMatchesPython() throws Exception {
        Path dir = MODELS.resolve("reranker");
        assumeTrue(Files.exists(dir.resolve("parity.json")), "no exported reranker");
        JsonNode parity = JsonMapper.shared().readTree(dir.resolve("parity.json").toFile());
        try (var reranker = new Reranker(dir)) {
            for (int i = 0; i < parity.get("pairs").size(); i++) {
                JsonNode pair = parity.get("pairs").get(i);
                float got = reranker.score(pair.get(0).asString(), java.util.List.of(pair.get(1).asString()))[0];
                assertEquals(parity.get("scores").get(i).asDouble(), got, 1e-3, "pair " + i);
            }
        }
    }
}
