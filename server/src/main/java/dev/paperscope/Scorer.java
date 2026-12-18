package dev.paperscope;

import java.util.List;

/** Scores how well each passage answers the query; higher is better. */
@FunctionalInterface
public interface Scorer {
    float[] score(String query, List<String> passages);
}
