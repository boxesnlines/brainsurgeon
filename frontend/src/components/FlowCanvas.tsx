import { useMemo } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  type Edge,
  type NodeTypes,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import type { TokenNode } from "../types";
import { hasChildren } from "../tree";
import { layoutNodes } from "../layout";
import { TokenNodeComponent, type TokenFlowNode } from "./TokenNodeComponent";

const nodeTypes: NodeTypes = { token: TokenNodeComponent };

type FlowCanvasProps = {
  nodes: Record<string, TokenNode>;
  onNodeClick: (nodeId: string) => void;
};

export function FlowCanvas({ nodes, onNodeClick }: FlowCanvasProps) {
  const { flowNodes, flowEdges } = useMemo(() => {
    const nodeList = Object.values(nodes);

    const flowNodes: TokenFlowNode[] = nodeList.map((n) => ({
      id: n.id,
      type: "token",
      position: { x: 0, y: 0 },
      data: {
        token: n.token,
        token_id: n.token_id,
        prob: n.prob,
        logprob: n.logprob,
        on_path: n.on_path,
        hasChildren: hasChildren(n.id, nodes),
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

    return {
      flowNodes: layoutNodes(flowNodes, flowEdges),
      flowEdges,
    };
  }, [nodes]);

  return (
    <div className="flow-canvas">
      <ReactFlow
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, node) => onNodeClick(node.id)}
        fitView
        proOptions={{ hideAttribution: true }}
      >
        <Background />
        <Controls />
      </ReactFlow>
    </div>
  );
}
