import { useEffect, useRef, useState, type FormEvent } from "react";
import { ReactFlowProvider } from "@xyflow/react";

import "./App.css";
import {
  boostToken,
  expand,
  logitLens,
  resetSurgery,
  tokenize,
  type BoostResult,
  type LogitLensLayer,
} from "./api";
import { EOS_TOKEN_ID } from "./config";
import { chooseCandidateIndex } from "./decoding";
import { FlowCanvas } from "./components/FlowCanvas";
import { LogitLensPanel } from "./components/LogitLensPanel";
import { ModeToggle } from "./components/ModeToggle";
import { SurgeryPanel } from "./components/SurgeryPanel";
import { childId, getPrefixTokenIds, hasChildren, replaceChildren } from "./tree";
import type { DecodingStrategy, Mode, Status, TokenNode } from "./types";

const DEFAULT_TOP_K = 5;
const DEFAULT_MAX_NEW_TOKENS = 40;
const DEFAULT_TEMPERATURE = 1.0;
// Smaller than the main top_k — the panel already shows all 12 layers at
// once, so a wide candidate pool per layer would be too much to scan.
const LOGIT_LENS_TOP_K = 3;
// Keep in sync with the `mode-flash` animation duration in App.css.
const MODE_TRANSITION_MS = 600;
// Matches mode-flash's 20% keyframe — the moment the overlay reaches full
// opacity, so the mode (and its colors) swap while the screen is hidden.
const MODE_SWAP_DELAY_MS = 120;

function App() {
  const [prompt, setPrompt] = useState("The cat sat");
  const [topK, setTopK] = useState(DEFAULT_TOP_K);
  const [maxNewTokens, setMaxNewTokens] = useState(DEFAULT_MAX_NEW_TOKENS);
  const [strategy, setStrategy] = useState<DecodingStrategy>("greedy");
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE);

  const [nodes, setNodes] = useState<Record<string, TokenNode>>({});
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);

  // Tip of the currently selected/"chosen" path — defaults to the
  // generation loop's own walk, but a user can reroute it by clicking any
  // node. This is the seam Surgery mode will read from: the full path is
  // just getPrefixTokenIds(selectedTipId, nodes).
  const [selectedTipId, setSelectedTipId] = useState<string | null>(null);

  // Logit-lens inspector: which node's per-layer breakdown is showing.
  // Separate from selectedTipId — inspecting a node doesn't change the
  // chosen path, and (unlike path selection) prompt tokens can be
  // inspected too.
  const [inspectedNodeId, setInspectedNodeId] = useState<string | null>(null);
  const [logitLensLayers, setLogitLensLayers] = useState<LogitLensLayer[] | null>(null);
  const [logitLensLoading, setLogitLensLoading] = useState(false);
  const [logitLensError, setLogitLensError] = useState<string | null>(null);
  // Guards against a slow, now-stale inspect request overwriting a newer
  // one if the user clicks through several nodes quickly.
  const inspectRequestRef = useRef<string | null>(null);

  const [mode, setMode] = useState<Mode>("xray");
  const [transitioning, setTransitioning] = useState(false);
  const swapTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const endTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (swapTimerRef.current) clearTimeout(swapTimerRef.current);
      if (endTimerRef.current) clearTimeout(endTimerRef.current);
    };
  }, []);

  // Seam for future paid-tier gating (SPEC.md Phase 3): a real toggle now,
  // not a hardcoded bypass — still defaults to true so Surgery mode stays
  // reachable without real billing/licensing infrastructure, which is
  // separate, larger, later work (see SPEC.md's "Product architecture for
  // a paid Surgery mode tier"). Every mode switch already funnels through
  // handleModeChange, so a real entitlement check only needs to replace
  // this state's source, not its usage.
  const [canAccessSurgeryMode, setCanAccessSurgeryMode] = useState(true);
  const [surgeryStatus, setSurgeryStatus] = useState<string | null>(null);

  function handleModeChange(next: Mode) {
    if (next === mode) return;
    if (next === "surgery" && !canAccessSurgeryMode) return;

    if (swapTimerRef.current) clearTimeout(swapTimerRef.current);
    if (endTimerRef.current) clearTimeout(endTimerRef.current);

    setTransitioning(true);
    // Swap the actual mode once the overlay is fully opaque, so the color
    // change happens while the screen is black rather than visible under it.
    swapTimerRef.current = setTimeout(() => setMode(next), MODE_SWAP_DELAY_MS);
    endTimerRef.current = setTimeout(() => setTransitioning(false), MODE_TRANSITION_MS);
  }

  // If access is revoked while already in Surgery mode, fall back to
  // X-Ray immediately rather than leaving a now-disallowed mode active.
  useEffect(() => {
    if (!canAccessSurgeryMode && mode === "surgery") {
      setMode("xray");
    }
  }, [canAccessSurgeryMode, mode]);

  async function handleBoost(targetTokenId: number): Promise<BoostResult> {
    if (!inspectedNodeId) throw new Error("No node selected to boost");
    const prefix = getPrefixTokenIds(inspectedNodeId, nodes);
    const result = await boostToken(prefix, targetTokenId);
    const candidates = await expand(prefix, topK);
    setNodes((prev) => replaceChildren(prev, inspectedNodeId, candidates));
    return result;
  }

  async function handleReset() {
    try {
      setSurgeryStatus(null);
      await resetSurgery();
      setSurgeryStatus("Model reset to pristine weights — Generate again to see it.");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  const busy = status === "generating" || status === "expanding";

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || busy) return;

    setStatus("generating");
    setError(null);
    setNodes({});
    setSelectedTipId(null);

    try {
      const { token_ids, tokens } = await tokenize(prompt);

      const promptNodes: TokenNode[] = token_ids.map((tokenId, i) => ({
        id: `prompt_${i}`,
        token: tokens[i],
        token_id: tokenId,
        prob: 1,
        logprob: 0,
        parent_id: i === 0 ? null : `prompt_${i - 1}`,
        on_path: true,
        depth: i,
        kind: "prompt",
      }));

      // Accumulate locally and commit to state once the full response is
      // in, rather than one setNodes per token — avoids feeding React Flow
      // dozens of rapid-fire prop updates while generation is in flight.
      const allNodes: Record<string, TokenNode> = {};
      for (const n of promptNodes) allNodes[n.id] = n;

      let parentId: string | null =
        promptNodes.length > 0 ? promptNodes[promptNodes.length - 1].id : null;
      let prefix = [...token_ids];
      const baseDepth = promptNodes.length;

      for (let i = 0; i < maxNewTokens; i++) {
        const candidates = await expand(prefix, topK);
        if (candidates.length === 0) break;

        const chosenIdx = chooseCandidateIndex(candidates, strategy, temperature);

        const levelNodes: TokenNode[] = candidates.map((c, idx) => ({
          id: childId(parentId, c.token_id),
          token: c.token,
          token_id: c.token_id,
          prob: c.prob,
          logprob: c.logprob,
          parent_id: parentId,
          on_path: idx === chosenIdx,
          depth: baseDepth + i,
          kind: "generated",
        }));

        for (const n of levelNodes) allNodes[n.id] = n;

        const chosen = levelNodes[chosenIdx];
        parentId = chosen.id;
        prefix = [...prefix, chosen.token_id];

        if (chosen.token_id === EOS_TOKEN_ID) break;
      }

      setNodes(allNodes);
      setSelectedTipId(parentId);
      setStatus("idle");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  async function handleInspect(nodeId: string) {
    inspectRequestRef.current = nodeId;
    setInspectedNodeId(nodeId);
    setLogitLensLayers(null);
    setLogitLensError(null);
    setLogitLensLoading(true);

    try {
      const prefix = getPrefixTokenIds(nodeId, nodes);
      const layers = await logitLens(prefix, LOGIT_LENS_TOP_K);
      if (inspectRequestRef.current !== nodeId) return; // superseded by a later click
      setLogitLensLayers(layers);
    } catch (err) {
      if (inspectRequestRef.current !== nodeId) return;
      setLogitLensError(err instanceof Error ? err.message : String(err));
    } finally {
      if (inspectRequestRef.current === nodeId) setLogitLensLoading(false);
    }
  }

  async function handleNodeClick(nodeId: string) {
    if (busy) return;
    const node = nodes[nodeId];
    if (!node) return;

    handleInspect(nodeId);

    if (node.kind !== "generated") return; // prompt tokens: inspectable, but no path/expand concept

    // Clicking a node always makes it the new chosen path's tip, whether
    // or not it's been expanded yet — this is what lets a user reselect
    // an already-explored branch (including the original generated path)
    // without refetching anything.
    setSelectedTipId(nodeId);

    if (hasChildren(nodeId, nodes)) return; // already revealed, nothing to fetch

    setStatus("expanding");
    setError(null);

    try {
      const prefix = getPrefixTokenIds(nodeId, nodes);
      const candidates = await expand(prefix, topK);
      setNodes((prev) => replaceChildren(prev, nodeId, candidates));
      setStatus("idle");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  return (
    <div className="app" data-mode={mode}>
      <header className="app__header">
        <div className="app__brand">
          <img src="/logo.svg" alt="Boxes'n'Lines" className="app__logo" />
          <h1>BrainSurgeon</h1>
        </div>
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
            decoding
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as DecodingStrategy)}
              disabled={busy}
            >
              <option value="greedy">Greedy</option>
              <option value="sampling">Top-k sampling</option>
            </select>
          </label>
          {strategy === "sampling" && (
            <label>
              temperature
              <input
                type="number"
                min={0.1}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                disabled={busy}
              />
            </label>
          )}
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
        <ModeToggle
          mode={mode}
          onChange={handleModeChange}
          disabled={busy || transitioning}
        />
        <label className="surgery-gate-toggle" title="Placeholder for future paid-tier licensing">
          <input
            type="checkbox"
            checked={canAccessSurgeryMode}
            onChange={(e) => setCanAccessSurgeryMode(e.target.checked)}
          />
          Surgery access
        </label>
        {mode === "surgery" && (
          <button type="button" className="surgery-reset" onClick={handleReset}>
            Reset model
          </button>
        )}
        {error && <p className="app__error">{error}</p>}
        {surgeryStatus && <p className="app__status">{surgeryStatus}</p>}
      </header>

      <main className="app__canvas">
        {status === "generating" && (
          <div className="loading-overlay">
            <div className="spinner" />
            <p>Generating response…</p>
          </div>
        )}
        <ReactFlowProvider>
          <FlowCanvas
            nodes={nodes}
            selectedTipId={selectedTipId}
            onNodeClick={handleNodeClick}
          />
        </ReactFlowProvider>
        {inspectedNodeId && nodes[inspectedNodeId] && (
          <aside className="inspector-panel">
            <LogitLensPanel
              token={nodes[inspectedNodeId].token}
              layers={logitLensLayers}
              loading={logitLensLoading}
              error={logitLensError}
              onClose={() => setInspectedNodeId(null)}
            />
            {mode === "surgery" && (
              <SurgeryPanel token={nodes[inspectedNodeId].token} onBoost={handleBoost} />
            )}
          </aside>
        )}
      </main>
      {transitioning && <div className="mode-transition-overlay" />}
    </div>
  );
}

export default App;
