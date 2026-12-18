package dev.paperscope;

import java.nio.file.Path;

/** Where the pipeline's output lives: -Dpaperscope.data, else $PAPERSCOPE_DATA, else ~/paperscope-data. */
public final class DataDir {
    public static Path resolve() {
        String p = System.getProperty("paperscope.data");
        if (p == null) p = System.getenv("PAPERSCOPE_DATA");
        if (p == null) p = Path.of(System.getProperty("user.home"), "paperscope-data").toString();
        return Path.of(p);
    }

    private DataDir() {}
}
