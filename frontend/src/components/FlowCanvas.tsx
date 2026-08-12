import { useEffect, useMemo, useRef } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  useReactFlow,
  type Edge,
  type NodeTypes,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import type { Status, TokenNode } from "../types";
import { hasChildren } from "../tree";
import { layoutTree } from "../layout";
import { TokenNodeComponent, type TokenFlowNode } from "./TokenNodeComponent";

const nodeTypes: NodeTypes = { token: TokenNodeComponent };

type FlowCanvasProps = {
  nodes: Record<string, TokenNode>;
  status: Status;
  onNodeClick: (nodeId: string) => void;
};

export function FlowCanvas({ nodes, status, onNodeClick }: FlowCanvasProps) {
  const { fitView } = useReactFlow();
  const prevStatusRef = useRef(status);

  const { flowNodes, flowEdges } = useMemo(() => {
    const nodeList = Object.values(nodes);
    const positions = layoutTree(nodes);

    const flowNodes: TokenFlowNode[] = nodeList.map((n) => ({
      id: n.id,
      type: "token",
      position: positions[n.id] ?? { x: 0, y: 0 },
      data: {
        token: n.token,
        token_id: n.token_id,
        prob: n.prob,
        logprob: n.logprob,
        kind: n.kind,
        on_path: n.kind === "generated" && n.on_path,
        hasChildren: n.kind === "generated" && hasChildren(n.id, nodes),
      },
    }));

    const flowEdges: Edge[] = nodeList
      .filter((n) => n.parent_id !== null)
      .map((n) => ({
        id: `${n.parent_id}->${n.id}`,
        source: n.parent_id as string,
        target: n.id,
        animated: false,
        style: n.on_path
          ? { stroke: "var(--edge-on-path)", strokeWidth: 2 }
          : { stroke: "var(--edge-alt)", strokeWidth: 1, strokeDasharray: "4 3" },
      }));

    return { flowNodes, flowEdges };
  }, [nodes]);

  // Recenter once the initial prompt-driven generation finishes, so the
  // diagram doesn't end up scrolled off-screen after growing while hidden.
  useEffect(() => {
    if (prevStatusRef.current === "generating" && status === "idle") {
      fitView({ duration: 400, padding: 0.2 });
    }
    prevStatusRef.current = status;
  }, [status, fitView]);

  return (
    <div className="flow-canvas">
      <ReactFlow
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, node) => onNodeClick(node.id)}
        proOptions={{ hideAttribution: true }}
        minZoom={0.02}
      >
        <Background />
        <Controls />
      </ReactFlow>
    </div>
  );
}
