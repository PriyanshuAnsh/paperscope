package dev.paperscope;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;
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
        var vectorFiles = new LinkedHashMap<String, Path>();
        var encoders = new LinkedHashMap<String, QueryEncoder>();
        for (var e : MODELS.entrySet()) {
            Path vec = serve.resolve("vectors-" + e.getValue() + ".f32");
            Path model = serve.resolve("models").resolve(e.getValue());
            if (Files.exists(vec) && Files.exists(model.resolve("model.onnx"))) {
                vectorFiles.put(e.getKey(), vec);
                encoders.put(e.getKey(), new Embedder(model));
            } else {
                log.warn("model '{}' unavailable: need {} and {}", e.getKey(), vec, model);
            }
        }
        if (vectorFiles.isEmpty()) throw new IllegalStateException("no models available under " + serve);
        var index = SearchIndex.openOrBuild(serve.resolve("index"), fingerprint(corpus, vectorFiles), papers, () -> {
            log.info("building the search index (first start only, about a minute)");
            var vectors = new LinkedHashMap<String, float[][]>();
            for (var e : vectorFiles.entrySet()) vectors.put(e.getKey(), CorpusLoader.vectors(e.getValue(), papers.size()));
            return vectors;
        });
        var reranker = new Reranker(serve.resolve("models/reranker"));
        log.info("serving {} papers with models {} after {} ms", index.size(), index.models(),
                System.currentTimeMillis() - t0);
        return new SearchService(index, encoders, reranker);
    }

    /** Identifies the index inputs; models are sorted because map iteration order varies by run. */
    static String fingerprint(Path corpus, Map<String, Path> vectorFiles) throws IOException {
        var sb = new StringBuilder(stamp(corpus));
        for (var e : new TreeMap<>(vectorFiles).entrySet()) {
            sb.append('\n').append(e.getKey()).append(' ').append(stamp(e.getValue()));
        }
        return sb.toString();
    }

    private static String stamp(Path file) throws IOException {
        return file.getFileName() + " " + Files.size(file) + " " + Files.getLastModifiedTime(file).toMillis();
    }
}
