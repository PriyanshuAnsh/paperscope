package dev.paperscope;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class App {
    private static final Logger log = LoggerFactory.getLogger(App.class);

    /** API model name -> name of the pipeline's model and vector files. */
    static final Map<String, String> MODELS = Map.of("base", "base", "finetuned", "ft-both");

    public static void main(String[] args) {
        SpringApplication.run(App.class, args);
    }

    @Bean
    SearchService searchService() throws IOException {
        Path serve = DataDir.resolve().resolve("serve");
        Path corpus = serve.resolve("corpus.jsonl");
        if (!Files.exists(corpus)) {
            throw new IllegalStateException(corpus + " not found: run `python -m paperscope embed` and `export` first");
        }
        long t0 = System.currentTimeMillis();
        var papers = CorpusLoader.papers(corpus);
        var vectors = new LinkedHashMap<String, float[][]>();
        var encoders = new LinkedHashMap<String, QueryEncoder>();
        for (var e : MODELS.entrySet()) {
            Path vec = serve.resolve("vectors-" + e.getValue() + ".f32");
            Path model = serve.resolve("models").resolve(e.getValue());
            if (Files.exists(vec) && Files.exists(model.resolve("model.onnx"))) {
                vectors.put(e.getKey(), CorpusLoader.vectors(vec, papers.size()));
                encoders.put(e.getKey(), new Embedder(model));
            } else {
                log.warn("model '{}' unavailable: need {} and {}", e.getKey(), vec, model);
            }
        }
        if (vectors.isEmpty()) throw new IllegalStateException("no models available under " + serve);
        var index = SearchIndex.inMemory(papers, vectors);
        var reranker = new Reranker(serve.resolve("models/reranker"));
        log.info("indexed {} papers for models {} in {} ms", index.size(), vectors.keySet(),
                System.currentTimeMillis() - t0);
        return new SearchService(index, encoders, reranker);
    }
}
