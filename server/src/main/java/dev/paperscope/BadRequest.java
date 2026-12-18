package dev.paperscope;

/** A request the client must fix; becomes HTTP 400 with the message. */
public class BadRequest extends RuntimeException {
    public BadRequest(String message) {
        super(message);
    }
}
