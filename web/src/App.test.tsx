import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import App from "./App";

function result(id: string, title: string, rerank: number | null = 2.5) {
  return {
    id,
    title,
    authors: ["Ada Lovelace", "Alan Turing"],
    abstract: "We study things.",
    url: `https://arxiv.org/abs/${id}`,
    scores: { bm25_rank: 1, dense_rank: 3, rrf: 0.032, rerank },
  };
}

function mockFetch() {
  const fn = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://x");
    if (url.pathname === "/api/models") {
      return Response.json({ models: ["base", "finetuned"], default: "finetuned" });
    }
    const model = url.searchParams.get("model");
    const results =
      model === "base"
        ? [result("2501.00002", "Base first"), result("2501.00001", "Shared paper")]
        : [result("2501.00001", "Shared paper"), result("2501.00003", "Only fine-tuned")];
    return Response.json({ query: url.searchParams.get("q"), model, took_ms: 42, results });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

function search(text: string) {
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
}

function searchCalls(fn: ReturnType<typeof mockFetch>) {
  return fn.mock.calls.map((c) => new URL(String(c[0]), "http://x")).filter((u) => u.pathname === "/api/search");
}

test("shows results with authors, arXiv link and latency", async () => {
  const fn = mockFetch();
  render(<App />);
  search("long context attention");
  expect(await screen.findByText("Shared paper")).toBeTruthy();
  expect(screen.getAllByText("Ada Lovelace, Alan Turing").length).toBeGreaterThan(0);
  const link = screen.getByRole("link", { name: /2501\.00001/ });
  expect(link.getAttribute("href")).toBe("https://arxiv.org/abs/2501.00001");
  expect(screen.getByText(/42 ms/)).toBeTruthy();
  const calls = searchCalls(fn);
  expect(calls).toHaveLength(1);
  expect(calls[0].searchParams.get("q")).toBe("long context attention");
  expect(calls[0].searchParams.get("model")).toBe("finetuned");
});

test("compare mode queries both models and marks rank changes", async () => {
  const fn = mockFetch();
  render(<App />);
  fireEvent.click(await screen.findByRole("radio", { name: /Compare/ }));
  search("long context attention");
  expect(await screen.findByText("Base first")).toBeTruthy();
  const models = searchCalls(fn).map((u) => u.searchParams.get("model")).sort();
  expect(models).toEqual(["base", "finetuned"]);
  expect(screen.getByText("up from #2")).toBeTruthy();
  expect(screen.getByText("not in base top 10")).toBeTruthy();
});

test("explains server errors instead of showing nothing", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) =>
      String(input).includes("/api/models")
        ? Response.json({ models: ["base"], default: "base" })
        : Response.json({ error: "query is empty" }, { status: 400 }),
    ),
  );
  render(<App />);
  search("x");
  expect(await screen.findByRole("alert")).toBeTruthy();
  await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("query is empty"));
});

test("a slow earlier search never overwrites a newer one", async () => {
  const pending: Record<string, (r: Response) => void> = {};
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://x");
      if (url.pathname === "/api/models") {
        return Promise.resolve(Response.json({ models: ["base", "finetuned"], default: "finetuned" }));
      }
      return new Promise<Response>((resolve) => (pending[url.searchParams.get("q")!] = resolve));
    }),
  );
  render(<App />);
  search("first");
  search("second");
  await waitFor(() => expect(Object.keys(pending)).toContain("second"));
  pending.second(Response.json({ query: "second", model: "finetuned", took_ms: 1, results: [result("2", "Second result")] }));
  expect(await screen.findByText("Second result")).toBeTruthy();
  pending.first(Response.json({ query: "first", model: "finetuned", took_ms: 1, results: [result("1", "First result")] }));
  await new Promise((r) => setTimeout(r, 20));
  expect(screen.queryByText("First result")).toBeNull();
  expect(screen.getByText("Second result")).toBeTruthy();
});
