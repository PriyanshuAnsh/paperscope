package dev.paperscope;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/** Cross-encoder reranker: one relevance logit per (query, passage) pair. */
public final class Reranker extends Onnx implements Scorer {
    public Reranker(Path dir) throws IOException {
        super(dir);
    }

    @Override
    public float[] score(String query, List<String> passages) {
        if (passages.isEmpty()) return new float[0];
        return (float[]) run(passages.stream().map(p -> tokenizer.encode(query, p)).toList());
    }
}
