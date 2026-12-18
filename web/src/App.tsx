import { type FormEvent, useEffect, useRef, useState } from "react";
import { K, type Result, type SearchResponse, fetchModels, search } from "./api";

type Mode = "finetuned" | "base" | "compare";

const LABEL: Record<string, string> = { base: "Base model", finetuned: "Fine-tuned" };

const EXAMPLES = [
  "cheap attention for very long documents",
  "robots that tie rebar on construction sites",
  "why CLIP mixes up which color belongs to which object",
  "speech recognition for people with speech disorders",
];

export default function App() {
  const [models, setModels] = useState<string[]>(["base", "finetuned"]);
  const [mode, setMode] = useState<Mode>("finetuned");
  const [rerank, setRerank] = useState(false);
  const [query, setQuery] = useState("");
  const [runs, setRuns] = useState<SearchResponse[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef(0);

  useEffect(() => {
    fetchModels()
      .then((m) => {
        setModels(m.models);
        setMode(m.default as Mode);
      })
      .catch(() => {});
  }, []);

  async function run(q: string) {
    const id = ++latest.current; // only the newest search may update the page
    setQuery(q);
    setBusy(true);
    setError(null);
    const wanted = mode === "compare" ? ["base", "finetuned"] : [mode];
    try {
      const results = await Promise.all(wanted.map((m) => search(q, m, rerank)));
      if (id === latest.current) setRuns(results);
    } catch (e) {
      if (id !== latest.current) return;
      setRuns([]);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (id === latest.current) setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void run(query);
  }

  const base = runs.find((r) => r.model === "base");
  const comparing = runs.length === 2;

  return (
    <main className={comparing ? "page wide" : "page"}>
      <header className="masthead">
        <h1>paperscope</h1>
        <p>Search 50,000 recent machine learning papers by what they mean, not just the words they use.</p>
      </header>

      <form className="searchbar" onSubmit={onSubmit} role="search">
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Describe the paper you are looking for"
          aria-label="Search query"
          maxLength={10000}
        />
        <button type="submit" aria-busy={busy}>
          Search
        </button>
      </form>

      <div className="controls">
        {models.length > 1 && (
          <fieldset className="modes">
            <legend>Model</legend>
            {(["finetuned", "base", "compare"] as Mode[]).map((m) => (
              <label key={m} className={mode === m ? "on" : ""}>
                <input type="radio" name="mode" checked={mode === m} onChange={() => setMode(m)} />
                {m === "compare" ? "Compare both" : LABEL[m]}
              </label>
            ))}
          </fieldset>
        )}
        <label className="rerank">
          <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
          Rerank the top 25 with a cross-encoder (slower: about 3 s on a laptop CPU)
        </label>
      </div>

      {error && (
        <p className="error" role="alert">
          The search failed: {error}
        </p>
      )}

      {runs.length === 0 && !error && (
        <section className="empty">
          <p>Try one of these:</p>
          <ul>
            {EXAMPLES.map((ex) => (
              <li key={ex}>
                <button type="button" className="example" onClick={() => void run(ex)}>
                  {ex}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className={comparing ? "columns" : ""}>
        {runs.map((r) => (
          <section key={r.model} className={`column ${r.model}`} aria-label={LABEL[r.model]}>
            <h2>
              {LABEL[r.model]} <span className="took">answered in {r.took_ms} ms</span>
            </h2>
            {r.results.length === 0 && <p className="none">No papers matched. Try describing the idea in other words.</p>}
            <ol className="results">
              {r.results.map((res, i) => (
                <ResultItem
                  key={res.id}
                  res={res}
                  rank={i + 1}
                  shift={comparing && r.model === "finetuned" && base ? shiftFrom(base.results, res.id, i) : null}
                />
              ))}
            </ol>
          </section>
        ))}
      </div>
    </main>
  );
}

function shiftFrom(baseResults: Result[], id: string, i: number): { text: string; kind: string } {
  const j = baseResults.findIndex((b) => b.id === id);
  if (j < 0) return { text: `not in base top ${K}`, kind: "new" };
  if (j > i) return { text: `up from #${j + 1}`, kind: "up" };
  if (j < i) return { text: `down from #${j + 1}`, kind: "down" };
  return { text: "same as base", kind: "same" };
}

function authorLine(authors: string[]): string {
  if (authors.length <= 4) return authors.join(", ");
  return `${authors.slice(0, 3).join(", ")} and ${authors.length - 3} more`;
}

function ResultItem({ res, rank, shift }: { res: Result; rank: number; shift: { text: string; kind: string } | null }) {
  const s = res.scores;
  return (
    <li className="result">
      <span className="rank">{rank}</span>
      <div>
        <h3>
          <a href={res.url} target="_blank" rel="noreferrer">
            {res.title}
          </a>
        </h3>
        {shift && <span className={`shift ${shift.kind}`}>{shift.text}</span>}
        <p className="authors">{authorLine(res.authors)}</p>
        <p className="abstract">{res.abstract}</p>
        <div className="meta">
          <a href={res.url} target="_blank" rel="noreferrer">
            arXiv {res.id}
          </a>
          <details>
            <summary>Why this rank</summary>
            <dl>
              <dt>Keyword match (BM25)</dt>
              <dd>{s.bm25_rank ? `#${s.bm25_rank}` : "not in top 50"}</dd>
              <dt>Meaning match (embedding)</dt>
              <dd>{s.dense_rank ? `#${s.dense_rank}` : "not in top 50"}</dd>
              <dt>Fused score (RRF)</dt>
              <dd>{s.rrf.toFixed(4)}</dd>
              {s.rerank !== null && (
                <>
                  <dt>Cross-encoder score</dt>
                  <dd>{s.rerank.toFixed(2)}</dd>
                </>
              )}
            </dl>
          </details>
        </div>
      </div>
    </li>
  );
}
