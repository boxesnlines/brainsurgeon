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

export async function tokenize(prompt: string): Promise<number[]> {
  const res = await fetch(`${API_BASE_URL}/tokenize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) {
    throw new Error(`/tokenize failed: ${res.status} ${res.statusText}`);
  }
  const data = await res.json();
  return data.token_ids;
}
