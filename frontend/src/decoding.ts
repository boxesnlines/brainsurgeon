import type { Candidate } from "./api";
import type { DecodingStrategy } from "./types";

// Picks which of the (already top-k) candidates becomes the next node on
// the main path. Greedy always takes the top candidate; sampling draws
// from the same candidate pool re-weighted by temperature — this is
// standard top-k sampling, using exactly the alternates already visible
// in the tree rather than the full vocabulary.
export function chooseCandidateIndex(
  candidates: Candidate[],
  strategy: DecodingStrategy,
  temperature: number,
): number {
  if (strategy === "greedy" || candidates.length === 0) return 0;

  const weights = candidates.map((c) => Math.pow(c.prob, 1 / temperature));
  const total = weights.reduce((sum, w) => sum + w, 0);

  let threshold = Math.random() * total;
  for (let i = 0; i < weights.length; i++) {
    threshold -= weights[i];
    if (threshold <= 0) return i;
  }
  return weights.length - 1; // floating-point rounding fallback
}
