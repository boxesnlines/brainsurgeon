import { useState, type FormEvent } from "react";
import { ReactFlowProvider } from "@xyflow/react";

import "./App.css";
import { expand, tokenize } from "./api";
import { EOS_TOKEN_ID } from "./config";
import { FlowCanvas } from "./components/FlowCanvas";
import { childId, getPrefixTokenIds, hasChildren } from "./tree";
import type { TokenNode } from "./types";

type Status = "idle" | "generating" | "expanding" | "error";

const DEFAULT_TOP_K = 5;
const DEFAULT_MAX_NEW_TOKENS = 40;

function App() {
  const [prompt, setPrompt] = useState("The cat sat");
  const [topK, setTopK] = useState(DEFAULT_TOP_K);
  const [maxNewTokens, setMaxNewTokens] = useState(DEFAULT_MAX_NEW_TOKENS);

  const [promptTokenIds, setPromptTokenIds] = useState<number[] | null>(null);
  const [nodes, setNodes] = useState<Record<string, TokenNode>>({});
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);

  const busy = status === "generating" || status === "expanding";

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || busy) return;

    setStatus("generating");
    setError(null);
    setNodes({});
    setPromptTokenIds(null);

    try {
      const promptIds = await tokenize(prompt);
      setPromptTokenIds(promptIds);

      let parentId: string | null = null;
      let prefix = [...promptIds];

      for (let i = 0; i < maxNewTokens; i++) {
        const candidates = await expand(prefix, topK);
        if (candidates.length === 0) break;

        const levelNodes: TokenNode[] = candidates.map((c, idx) => ({
          id: childId(parentId, c.token_id),
          token: c.token,
          token_id: c.token_id,
          prob: c.prob,
          logprob: c.logprob,
          parent_id: parentId,
          on_path: idx === 0,
          depth: i,
        }));

        setNodes((prev) => {
          const next = { ...prev };
          for (const n of levelNodes) next[n.id] = n;
          return next;
        });

        const chosen = levelNodes[0];
        parentId = chosen.id;
        prefix = [...prefix, chosen.token_id];

        if (chosen.token_id === EOS_TOKEN_ID) break;
      }

      setStatus("idle");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  async function handleNodeClick(nodeId: string) {
    if (busy || promptTokenIds === null) return;
    if (hasChildren(nodeId, nodes)) return; // already revealed

    setStatus("expanding");
    setError(null);

    try {
      const parentNode = nodes[nodeId];
      const prefix = getPrefixTokenIds(nodeId, nodes, promptTokenIds);
      const candidates = await expand(prefix, topK);

      setNodes((prev) => {
        const next = { ...prev };
        for (const c of candidates) {
          const id = childId(nodeId, c.token_id);
          next[id] = {
            id,
            token: c.token,
            token_id: c.token_id,
            prob: c.prob,
            logprob: c.logprob,
            parent_id: nodeId,
            on_path: false,
            depth: parentNode.depth + 1,
          };
        }
        return next;
      });

      setStatus("idle");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  return (
    <div className="app">
      <header className="app__header">
        <h1>BrainSurgeon</h1>
        <form className="prompt-form" onSubmit={handleSubmit}>
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter a prompt…"
            disabled={busy}
          />
          <label>
            top_k
            <input
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={busy}
            />
          </label>
          <label>
            max tokens
            <input
              type="number"
              min={1}
              max={200}
              value={maxNewTokens}
              onChange={(e) => setMaxNewTokens(Number(e.target.value))}
              disabled={busy}
            />
          </label>
          <button type="submit" disabled={busy || !prompt.trim()}>
            {status === "generating" ? "Generating…" : "Generate"}
          </button>
        </form>
        {error && <p className="app__error">{error}</p>}
      </header>

      <main className="app__canvas">
        <ReactFlowProvider>
          <FlowCanvas nodes={nodes} onNodeClick={handleNodeClick} />
        </ReactFlowProvider>
      </main>
    </div>
  );
}

export default App;
