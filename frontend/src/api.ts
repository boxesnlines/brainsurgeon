import { API_BASE_URL } from "./config";

export type Candidate = {
  token_id: number;
  token: string;
  prob: number;
  logprob: number;
};

export async function expand(
  prefixTokenIds: number[],
  topK: number,
): Promise<Candidate[]> {
  const res = await fetch(`${API_BASE_URL}/expand`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prefix_token_ids: prefixTokenIds, top_k: topK }),
  });
  if (!res.ok) {
    throw new Error(`/expand failed: ${res.status} ${res.statusText}`);
  }
  const data = await res.json();
  return data.candidates;
}

export type Tokenization = {
  token_ids: number[];
  tokens: string[];
};

export async function tokenize(prompt: string): Promise<Tokenization> {
  const res = await fetch(`${API_BASE_URL}/tokenize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) {
    throw new Error(`/tokenize failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

export type LogitLensLayer = {
  layer: number;
  candidates: Candidate[];
};

export async function logitLens(
  prefixTokenIds: number[],
  topK: number,
): Promise<LogitLensLayer[]> {
  const res = await fetch(`${API_BASE_URL}/logit_lens`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prefix_token_ids: prefixTokenIds, top_k: topK }),
  });
  if (!res.ok) {
    throw new Error(`/logit_lens failed: ${res.status} ${res.statusText}`);
  }
  const data = await res.json();
  return data.layers;
}

export type BoostResult = {
  // Probability of the boosted token at exactly this branch point, before
  // and after the edit.
  prob_before: number;
  prob_after: number;
};

export async function boostToken(
  prefixTokenIds: number[],
  targetTokenId: number,
): Promise<BoostResult> {
  const res = await fetch(`${API_BASE_URL}/surgery/boost`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prefix_token_ids: prefixTokenIds,
      target_token_id: targetTokenId,
    }),
  });
  if (!res.ok) {
    throw new Error(`/surgery/boost failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

export async function resetSurgery(): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/surgery/reset`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`/surgery/reset failed: ${res.status} ${res.statusText}`);
  }
}

export type VocabEntry = {
  token_id: number;
  token: string;
};

let vocabCache: Promise<VocabEntry[]> | null = null;

export function getVocab(): Promise<VocabEntry[]> {
  if (!vocabCache) {
    vocabCache = fetch(`${API_BASE_URL}/vocab`)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`/vocab failed: ${res.status} ${res.statusText}`);
        }
        return res.json();
      })
      .then((data) => data.tokens);
  }
  return vocabCache;
}
