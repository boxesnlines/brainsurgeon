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
import { layoutTree, type Position } from "../layout";
import { TokenNodeComponent, type TokenFlowNode } from "./TokenNodeComponent";

const nodeTypes: NodeTypes = { token: TokenNodeComponent };

// Rough half-width/height of a rendered .token-node, so centering targets
// its middle rather than its top-left corner.
const NODE_CENTER_X = 80;
const NODE_CENTER_Y = 28;

type FlowCanvasProps = {
  nodes: Record<string, TokenNode>;
  status: Status;
  onNodeClick: (nodeId: string) => void;
};

export function FlowCanvas({ nodes, status, onNodeClick }: FlowCanvasProps) {
  const { setCenter } = useReactFlow();
  const prevStatusRef = useRef(status);

  const { flowNodes, flowEdges, rootPosition } = useMemo(() => {
    const nodeList = Object.values(nodes);
    const positions = layoutTree(nodes);
    const root = nodeList.find((n) => n.parent_id === null);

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

    const rootPosition: Position | null = root ? (positions[root.id] ?? null) : null;

    return { flowNodes, flowEdges, rootPosition };
  }, [nodes]);

  // Recenter on the first node once the initial prompt-driven generation
  // finishes, so the (potentially very wide) diagram doesn't end up
  // scrolled off-screen. Pans to a coordinate we computed ourselves rather
  // than using fitView() (which fits bounds from React Flow's internal
  // per-node measurements) — fitView proved unreliable on graphs this
  // wide/short, landing on an arbitrary subset of nodes instead of
  // fitting everything.
  useEffect(() => {
    if (prevStatusRef.current === "generating" && status === "idle" && rootPosition) {
      setCenter(rootPosition.x + NODE_CENTER_X, rootPosition.y + NODE_CENTER_Y, {
        zoom: 1,
        duration: 400,
      });
    }
    prevStatusRef.current = status;
  }, [status, rootPosition, setCenter]);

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
