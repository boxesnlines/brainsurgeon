export type Status = "idle" | "generating" | "expanding" | "error";

export type Mode = "xray" | "surgery";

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
