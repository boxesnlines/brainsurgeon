import type { TokenNode } from "./types";

export function childId(parentId: string | null, tokenId: number): string {
  return `${parentId ?? "root"}_${tokenId}`;
}

// Prefix (token ids from the tree root down through this node) needed to
// run /expand from here, i.e. to reveal this node's children. The prompt
// itself is represented as the first nodes in the chain (kind: "prompt"),
// so walking parent_id all the way to the root naturally reconstructs it.
export function getPrefixTokenIds(
  nodeId: string | null,
  nodes: Record<string, TokenNode>,
): number[] {
  const chain: number[] = [];
  let current = nodeId;
  while (current !== null) {
    const node = nodes[current];
    chain.unshift(node.token_id);
    current = node.parent_id;
  }
  return chain;
}

export function hasChildren(
  nodeId: string,
  nodes: Record<string, TokenNode>,
): boolean {
  return Object.values(nodes).some((n) => n.parent_id === nodeId);
}
