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
import { getPathNodeIds, hasChildren, isVisibleNode } from "../tree";
import { layoutTree } from "../layout";
import { TokenNodeComponent, type TokenFlowNode } from "./TokenNodeComponent";

const nodeTypes: NodeTypes = { token: TokenNodeComponent };

type FlowCanvasProps = {
  nodes: Record<string, TokenNode>;
  selectedTipId: string | null;
  onNodeClick: (nodeId: string) => void;
};

export function FlowCanvas({ nodes, selectedTipId, onNodeClick }: FlowCanvasProps) {
  const { flowNodes, flowEdges } = useMemo(() => {
    const selectedPathIds = getPathNodeIds(selectedTipId, nodes);
    const nodeList = Object.values(nodes).filter((n) =>
      isVisibleNode(n, selectedPathIds),
    );

    // Positions are driven by each node's baked `on_path` (the original
    // generation's spine) regardless of what's currently selected, so
    // clicking a node recolors it in place rather than reshuffling the
    // whole diagram around it.
    const layoutInput: Record<string, TokenNode> = {};
    for (const n of nodeList) {
      layoutInput[n.id] = n;
    }
    const positions = layoutTree(layoutInput);

    const flowNodes: TokenFlowNode[] = nodeList.map((n) => {
      const isSelected = selectedPathIds.has(n.id);
      const isSuperseded = !isSelected && n.on_path;
      return {
        id: n.id,
        type: "token",
        position: positions[n.id] ?? { x: 0, y: 0 },
        data: {
          token: n.token,
          token_id: n.token_id,
          prob: n.prob,
          logprob: n.logprob,
          kind: n.kind,
          on_path: n.kind === "generated" && isSelected,
          superseded: n.kind === "generated" && isSuperseded,
          hasChildren: n.kind === "generated" && hasChildren(n.id, nodes),
        },
      };
    });

    const flowEdges: Edge[] = nodeList
      .filter((n) => n.parent_id !== null)
      .map((n) => {
        const isSelected = selectedPathIds.has(n.id);
        const isSuperseded = !isSelected && n.on_path;
        return {
          id: `${n.parent_id}->${n.id}`,
          source: n.parent_id as string,
          target: n.id,
          animated: false,
          style:
            n.kind === "prompt"
              ? { stroke: "var(--edge-prompt)", strokeWidth: 2 }
              : isSelected
                ? { stroke: "var(--edge-on-path)", strokeWidth: 2 }
                : isSuperseded
                  ? { stroke: "var(--edge-superseded)", strokeWidth: 2 }
                  : { stroke: "var(--edge-alt)", strokeWidth: 1, strokeDasharray: "4 3" },
        };
      });

    return { flowNodes, flowEdges };
  }, [nodes, selectedTipId]);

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
