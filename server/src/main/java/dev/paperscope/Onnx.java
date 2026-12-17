package dev.paperscope;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

/** An exported model directory: model.onnx, tokenizer.json, config.json (see export.py). */
abstract class Onnx implements AutoCloseable {
    protected final OrtSession session;
    protected final HuggingFaceTokenizer tokenizer;
    protected final JsonNode config;

    Onnx(Path dir) throws IOException {
        config = JsonMapper.shared().readTree(dir.resolve("config.json").toFile());
        tokenizer = HuggingFaceTokenizer.builder()
                .optTokenizerPath(dir.resolve("tokenizer.json"))
                .optMaxLength(config.get("max_length").asInt())
                .optTruncation(true)
                .optPadding(false)
                .build();
        try {
            var opts = new OrtSession.SessionOptions();
            opts.setIntraOpNumThreads(Math.max(1, Runtime.getRuntime().availableProcessors() / 2));
            session = OrtEnvironment.getEnvironment().createSession(dir.resolve("model.onnx").toString(), opts);
        } catch (OrtException e) {
            throw new IOException("cannot load " + dir, e);
        }
    }

    /** Runs the graph on a right-padded batch and returns its single output. */
    protected Object run(List<Encoding> batch) {
        int n = batch.size();
        int len = batch.stream().mapToInt(e -> e.getIds().length).max().orElse(0);
        long[][] ids = new long[n][len], mask = new long[n][len], types = new long[n][len];
        for (int i = 0; i < n; i++) {
            Encoding e = batch.get(i);
            System.arraycopy(e.getIds(), 0, ids[i], 0, e.getIds().length);
            System.arraycopy(e.getAttentionMask(), 0, mask[i], 0, e.getAttentionMask().length);
            System.arraycopy(e.getTypeIds(), 0, types[i], 0, e.getTypeIds().length);
        }
        var env = OrtEnvironment.getEnvironment();
        try (var tIds = OnnxTensor.createTensor(env, ids);
                var tMask = OnnxTensor.createTensor(env, mask);
                var tTypes = OnnxTensor.createTensor(env, types);
                var out = session.run(Map.of("input_ids", tIds, "attention_mask", tMask, "token_type_ids", tTypes))) {
            return out.get(0).getValue();
        } catch (OrtException e) {
            throw new IllegalStateException("ONNX inference failed", e);
        }
    }

    @Override
    public void close() throws Exception {
        session.close();
        tokenizer.close();
    }
}
