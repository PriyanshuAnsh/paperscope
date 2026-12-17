package dev.paperscope;

import java.util.List;
import java.util.Map;

/** A five-paper corpus with 3-d vectors, small enough to reason about by hand. */
final class TestData {
    static final List<Paper> PAPERS = List.of(
            new Paper("p0", "Attention is all you need", "Transformers replace recurrence with attention.",
                    List.of("A. Vaswani"), "https://arxiv.org/abs/p0"),
            new Paper("p1", "Graph neural networks for molecules", "Message passing predicts molecular properties.",
                    List.of("B. Author"), "https://arxiv.org/abs/p1"),
            new Paper("p2", "Diffusion models beat GANs", "Denoising diffusion generates images.",
                    List.of("C. Author"), "https://arxiv.org/abs/p2"),
            new Paper("p3", "Soil moisture from satellites", "Remote sensing estimates soil moisture.",
                    List.of("D. Author"), "https://arxiv.org/abs/p3"),
            new Paper("p4", "Long context attention", "Efficient attention for long sequences.",
                    List.of("E. Author"), "https://arxiv.org/abs/p4"));

    /** Unit vectors: paper i points mostly along axis i % 3. */
    static final float[][] VECTORS = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.8f, 0, 0.6f}, {0.6f, 0.8f, 0},
    };

    static SearchIndex index() throws Exception {
        return SearchIndex.inMemory(PAPERS, Map.of("base", VECTORS, "finetuned", VECTORS));
    }

    /** Encoder that maps any query to a fixed vector, so dense ranks are known. */
    static QueryEncoder fixed(float... v) {
        return q -> v.clone();
    }

    private TestData() {}
}
