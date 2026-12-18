package dev.paperscope;

import java.util.List;

public record Paper(String id, String title, String abstractText, List<String> authors, String url) {
    /** The text the models saw for this paper: same as Python's paper_text(). */
    String text() {
        return title + ". " + abstractText;
    }
}
