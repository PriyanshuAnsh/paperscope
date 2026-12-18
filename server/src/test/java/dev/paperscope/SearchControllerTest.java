package dev.paperscope;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

class SearchControllerTest {
    MockMvc mvc;

    @BeforeEach
    void setUp() throws Exception {
        mvc = MockMvcBuilders.standaloneSetup(new SearchController(SearchServiceTest.service())).build();
    }

    @Test
    void searchReturnsResultsWithScoreBreakdown() throws Exception {
        mvc.perform(get("/api/search").param("q", "soil moisture").param("k", "3").param("rerank", "false"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.query").value("soil moisture"))
                .andExpect(jsonPath("$.model").value("finetuned"))
                .andExpect(jsonPath("$.took_ms").isNumber())
                .andExpect(jsonPath("$.results[0].id").value("p3"))
                .andExpect(jsonPath("$.results[0].abstract").isString())
                .andExpect(jsonPath("$.results[0].url").value("https://arxiv.org/abs/p3"))
                .andExpect(jsonPath("$.results[0].scores.bm25_rank").value(1))
                .andExpect(jsonPath("$.results[0].scores.rrf").isNumber());
    }

    @Test
    void rerankIsOffUnlessAskedFor() throws Exception {
        mvc.perform(get("/api/search").param("q", "attention"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.results[0].scores.rerank").doesNotExist());
        mvc.perform(get("/api/search").param("q", "attention").param("rerank", "true"))
                .andExpect(jsonPath("$.results[0].scores.rerank").isNumber());
    }

    @Test
    void emptyQueryIs400() throws Exception {
        mvc.perform(get("/api/search").param("q", "   "))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").isString());
        mvc.perform(get("/api/search")).andExpect(status().isBadRequest());
    }

    @Test
    void hugeQueryIs400() throws Exception {
        mvc.perform(get("/api/search").param("q", "x".repeat(10_001))).andExpect(status().isBadRequest());
    }

    @Test
    void unknownModelIs400AndServerKeepsWorking() throws Exception {
        mvc.perform(get("/api/search").param("q", "attention").param("model", "nope"))
                .andExpect(status().isBadRequest());
        mvc.perform(get("/api/search").param("q", "attention")).andExpect(status().isOk());
    }

    @Test
    void nonNumericKIs400() throws Exception {
        mvc.perform(get("/api/search").param("q", "attention").param("k", "ten"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void modelsEndpointListsModels() throws Exception {
        mvc.perform(get("/api/models"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.models[0]").value("base"))
                .andExpect(jsonPath("$.default").value("finetuned"));
    }
}
