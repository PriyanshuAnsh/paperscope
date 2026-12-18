package dev.paperscope;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.en.EnglishAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.document.StoredField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

/**
 * Lucene index over the corpus: BM25 on title + abstract, and one HNSW vector field per model.
 * Vectors are unit length, so dot product is cosine similarity.
 */
public final class SearchIndex {
    private static final String TEXT = "text";
    private static final String ID = "id";
    private static final String VEC = "vec_";
    private static final int MAX_TERMS = 1000;

    private final Analyzer analyzer = new EnglishAnalyzer();
    private final IndexSearcher searcher;
    private final Map<String, Paper> papers = new HashMap<>();
    private final Set<String> models;

    private SearchIndex(IndexSearcher searcher, List<Paper> corpus, Set<String> models) {
        this.searcher = searcher;
        for (var p : corpus) papers.put(p.id(), p);
        this.models = Set.copyOf(models);
    }

    /** Loads the per-model vectors; only called when the index must be built. */
    @FunctionalInterface
    public interface VectorSource {
        Map<String, float[][]> load() throws IOException;
    }

    /** Builds the index in memory. vectors maps model name to one row per paper, in corpus order. */
    public static SearchIndex inMemory(List<Paper> corpus, Map<String, float[][]> vectors) throws IOException {
        var dir = new ByteBuffersDirectory();
        build(dir, corpus, vectors);
        return open(dir, corpus);
    }

    /**
     * Opens the index saved in dir if it was built from inputs with the same fingerprint; otherwise
     * builds it there (HNSW construction is the slow part of startup) and saves the fingerprint.
     */
    public static SearchIndex openOrBuild(Path dir, String fingerprint, List<Paper> corpus, VectorSource vectors)
            throws IOException {
        Path marker = dir.resolve("fingerprint");
        if (Files.exists(marker) && Files.readString(marker).equals(fingerprint)) {
            return open(FSDirectory.open(dir), corpus);
        }
        Files.createDirectories(dir);
        Files.deleteIfExists(marker);
        var fs = FSDirectory.open(dir);
        build(fs, corpus, vectors.load());
        Files.writeString(marker, fingerprint);
        return open(fs, corpus);
    }

    private static void build(Directory dir, List<Paper> corpus, Map<String, float[][]> vectors) throws IOException {
        for (var e : vectors.entrySet()) {
            if (e.getValue().length != corpus.size()) {
                throw new IllegalArgumentException(
                        e.getKey() + ": " + e.getValue().length + " vectors for " + corpus.size() + " papers");
            }
        }
        var config = new IndexWriterConfig(new EnglishAnalyzer()).setOpenMode(IndexWriterConfig.OpenMode.CREATE);
        try (var writer = new IndexWriter(dir, config)) {
            for (int i = 0; i < corpus.size(); i++) {
                var p = corpus.get(i);
                var doc = new Document();
                doc.add(new StoredField(ID, p.id()));
                doc.add(new TextField(TEXT, p.text(), Field.Store.NO));
                for (var e : vectors.entrySet()) {
                    doc.add(new KnnFloatVectorField(
                            field(e.getKey()), e.getValue()[i], VectorSimilarityFunction.DOT_PRODUCT));
                }
                writer.addDocument(doc);
            }
            writer.forceMerge(1);
        }
    }

    private static SearchIndex open(Directory dir, List<Paper> corpus) throws IOException {
        var reader = DirectoryReader.open(dir);
        var models = new java.util.HashSet<String>();
        for (var fi : FieldInfos.getMergedFieldInfos(reader)) {
            if (fi.name.startsWith(VEC)) models.add(fi.name.substring(VEC.length()));
        }
        return new SearchIndex(new IndexSearcher(reader), corpus, models);
    }

    private static String field(String model) {
        return VEC + model;
    }

    /** Ids of the top n papers by BM25. Query text is analyzed, never parsed, so any input is safe. */
    public List<String> bm25(String query, int n) throws IOException {
        var terms = new LinkedHashSet<String>();
        try (var ts = analyzer.tokenStream(TEXT, query)) {
            var term = ts.addAttribute(CharTermAttribute.class);
            ts.reset();
            while (ts.incrementToken() && terms.size() < MAX_TERMS) terms.add(term.toString());
            ts.end();
        }
        if (terms.isEmpty()) return List.of();
        var q = new BooleanQuery.Builder();
        for (var t : terms) q.add(new TermQuery(new Term(TEXT, t)), BooleanClause.Occur.SHOULD);
        return ids(q.build(), n);
    }

    /** Ids of the n papers nearest to the vector under the given model (approximate, HNSW). */
    public List<String> dense(String model, float[] vector, int n) throws IOException {
        return ids(new KnnFloatVectorQuery(field(model), vector, n), n);
    }

    private List<String> ids(Query q, int n) throws IOException {
        TopDocs top = searcher.search(q, n);
        StoredFields stored = searcher.storedFields();
        var out = new ArrayList<String>(top.scoreDocs.length);
        for (var sd : top.scoreDocs) out.add(stored.document(sd.doc).get(ID));
        return out;
    }

    public Paper paper(String id) {
        return papers.get(id);
    }

    public Set<String> models() {
        return new TreeSet<>(models);
    }

    public int size() {
        return papers.size();
    }
}
