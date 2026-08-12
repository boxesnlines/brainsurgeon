import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import type { CSSProperties } from "react";

export type TokenNodeData = {
  token: string;
  token_id: number;
  prob: number;
  logprob: number;
  on_path: boolean;
  hasChildren: boolean;
};

export type TokenFlowNode = Node<TokenNodeData, "token">;

export function TokenNodeComponent({ data }: NodeProps<TokenFlowNode>) {
  const { token, token_id, prob, logprob, on_path, hasChildren } = data;
  const intensity = Math.round(prob * 100);

  return (
    <div
      className={`token-node${on_path ? " token-node--on-path" : ""}${hasChildren ? " token-node--expanded" : ""}`}
      style={{ "--prob-pct": `${intensity}%` } as CSSProperties}
      title={`token_id: ${token_id}\nprob: ${prob.toFixed(4)}\nlogprob: ${logprob.toFixed(4)}`}
    >
      <Handle type="target" position={Position.Left} />
      <span className="token-node__text">{JSON.stringify(token)}</span>
      <span className="token-node__prob">{(prob * 100).toFixed(1)}%</span>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
