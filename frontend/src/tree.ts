import type { TokenNode } from "./types";

export function childId(parentId: string | null, tokenId: number): string {
  return `${parentId ?? "root"}_${tokenId}`;
}

// Prefix (prompt tokens + ancestor chain) needed to run /expand from this
// node, i.e. to reveal its children. Pass null to get the prefix for the
// tree root (the raw prompt).
export function getPrefixTokenIds(
  nodeId: string | null,
  nodes: Record<string, TokenNode>,
  promptTokenIds: number[],
): number[] {
  const chain: number[] = [];
  let current = nodeId;
  while (current !== null) {
    const node = nodes[current];
    chain.unshift(node.token_id);
    current = node.parent_id;
  }
  return [...promptTokenIds, ...chain];
}

export function hasChildren(
  nodeId: string,
  nodes: Record<string, TokenNode>,
): boolean {
  return Object.values(nodes).some((n) => n.parent_id === nodeId);
}
