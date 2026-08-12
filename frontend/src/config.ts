export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

// gpt2's eos_token_id (v1 targets gpt2 only — revisit if the model becomes configurable).
export const EOS_TOKEN_ID = 50256;
