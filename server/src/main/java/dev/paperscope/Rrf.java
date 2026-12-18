package dev.paperscope;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1. */
public final class Rrf {
    public static LinkedHashMap<String, Double> fuse(List<List<String>> lists, int k) {
        var scores = new LinkedHashMap<String, Double>();
        for (var list : lists) {
            for (int i = 0; i < list.size(); i++) {
                scores.merge(list.get(i), 1.0 / (k + i + 1), Double::sum);
            }
        }
        var entries = new ArrayList<>(scores.entrySet());
        entries.sort(Map.Entry.<String, Double>comparingByValue().reversed()); // stable: ties keep first-seen order
        var out = new LinkedHashMap<String, Double>();
        for (var e : entries) out.put(e.getKey(), e.getValue());
        return out;
    }

    private Rrf() {}
}
