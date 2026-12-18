package dev.paperscope;

/** Turns a search query into a unit-length vector. */
@FunctionalInterface
public interface QueryEncoder {
    float[] embed(String query);
}
