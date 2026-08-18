import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import type { CSSProperties } from "react";

export type TokenNodeData = {
  token: string;
  token_id: number;
  prob: number;
  logprob: number;
  on_path: boolean;
  superseded: boolean;
  hasChildren: boolean;
  kind: "prompt" | "generated";
};

export type TokenFlowNode = Node<TokenNodeData, "token">;

// Display tokens as their literal text (no quoting/escaping) so whitespace
// reads naturally; newlines are the one thing swapped out, since a raw
// linebreak would break the single-line node layout.
function formatToken(token: string): string {
  return token.replace(/\r\n|\r|\n/g, "↵");
}

export function TokenNodeComponent({ data }: NodeProps<TokenFlowNode>) {
  const { token, token_id, prob, logprob, on_path, superseded, hasChildren, kind } = data;
  const isPrompt = kind === "prompt";
  const intensity = Math.round(prob * 100);

  const title = isPrompt
    ? `prompt token\ntoken_id: ${token_id}`
    : `token_id: ${token_id}\nprob: ${prob.toFixed(4)}\nlogprob: ${logprob.toFixed(4)}`;

  return (
    <div
      className={`token-node${isPrompt ? " token-node--prompt" : ""}${on_path ? " token-node--on-path" : ""}${superseded ? " token-node--superseded" : ""}${hasChildren ? " token-node--expanded" : ""}`}
      style={{ "--prob-pct": `${intensity}%` } as CSSProperties}
      title={title}
    >
      <Handle type="target" position={Position.Left} />
      <span className="token-node__text">{formatToken(token)}</span>
      {!isPrompt && (
        <span className="token-node__prob">{(prob * 100).toFixed(1)}%</span>
      )}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
