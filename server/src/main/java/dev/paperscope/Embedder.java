package dev.paperscope;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/** Query embedding with an exported bi-encoder. Output is pooled and L2-normalized inside the graph. */
public final class Embedder extends Onnx implements QueryEncoder {
    private final String queryPrefix;

    public Embedder(Path dir) throws IOException {
        super(dir);
        queryPrefix = config.path("query_prefix").asString("");
    }

    /** Embeds a search query, adding the model's query instruction first. */
    @Override
    public float[] embed(String query) {
        return embedRaw(queryPrefix + query);
    }

    /** Embeds text exactly as given. */
    public float[] embedRaw(String text) {
        return ((float[][]) run(List.of(tokenizer.encode(text))))[0];
    }
}
