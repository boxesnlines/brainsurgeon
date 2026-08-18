export type Status = "idle" | "generating" | "expanding" | "error";

export type Mode = "xray" | "surgery";

// "sampling" reuses the same top_k candidate pool already shown as
// alternates — it's genuine top-k sampling, not full-vocabulary sampling.
export type DecodingStrategy = "greedy" | "sampling";

export type TokenNode = {
  id: string;
  token: string;
  token_id: number;
  prob: number;
  logprob: number;
  parent_id: string | null;
  on_path: boolean;
  depth: number;
  kind: "prompt" | "generated";
};
