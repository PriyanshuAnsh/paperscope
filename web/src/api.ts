export type Scores = {
  bm25_rank: number | null;
  dense_rank: number | null;
  rrf: number;
  rerank: number | null;
};

export type Result = {
  id: string;
  title: string;
  authors: string[];
  abstract: string;
  url: string;
  scores: Scores;
};

export type SearchResponse = { query: string; model: string; took_ms: number; results: Result[] };
export type Models = { models: string[]; default: string };

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `The server answered ${res.status}.`);
  return body as T;
}

export const K = 10;

export function fetchModels(): Promise<Models> {
  return getJson<Models>("/api/models");
}

export function search(q: string, model: string, rerank: boolean): Promise<SearchResponse> {
  const params = new URLSearchParams({ q, model, k: String(K), rerank: String(rerank) });
  return getJson<SearchResponse>(`/api/search?${params}`);
}
