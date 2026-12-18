package dev.paperscope;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class AppFingerprintTest {
    @TempDir Path dir;

    @Test
    void fingerprintDoesNotDependOnModelOrder() throws Exception {
        Path corpus = Files.writeString(dir.resolve("corpus.jsonl"), "{}");
        Path a = Files.writeString(dir.resolve("a.f32"), "aaaa");
        Path b = Files.writeString(dir.resolve("b.f32"), "bbbbbbbb");
        var ab = new LinkedHashMap<String, Path>();
        ab.put("base", a);
        ab.put("finetuned", b);
        var ba = new LinkedHashMap<String, Path>();
        ba.put("finetuned", b);
        ba.put("base", a);
        assertEquals(App.fingerprint(corpus, ab), App.fingerprint(corpus, ba));
        String before = App.fingerprint(corpus, ab);
        Files.writeString(b, "changed!!");
        assertNotEquals(before, App.fingerprint(corpus, ab));
    }
}
