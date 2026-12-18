package dev.paperscope;

import java.util.Map;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.MissingServletRequestParameterException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.method.annotation.MethodArgumentTypeMismatchException;

@RestController
@RequestMapping("/api")
public class SearchController {
    private final SearchService service;

    public SearchController(SearchService service) {
        this.service = service;
    }

    @GetMapping("/search")
    public SearchResponse search(
            @RequestParam(name = "q", required = false) String q,
            @RequestParam(name = "k", defaultValue = "10") int k,
            @RequestParam(name = "model", required = false) String model,
            @RequestParam(name = "rerank", defaultValue = "false") boolean rerank) {
        return service.search(q, k, model == null ? service.defaultModel() : model, rerank);
    }

    @GetMapping("/models")
    public Map<String, Object> models() {
        return Map.of("models", service.models(), "default", service.defaultModel());
    }

    @ExceptionHandler({BadRequest.class, MethodArgumentTypeMismatchException.class,
            MissingServletRequestParameterException.class})
    @ResponseStatus(HttpStatus.BAD_REQUEST)
    public Map<String, String> badRequest(Exception e) {
        String msg = e instanceof MethodArgumentTypeMismatchException m
                ? "invalid value for '" + m.getName() + "'"
                : e.getMessage();
        return Map.of("error", msg);
    }
}
