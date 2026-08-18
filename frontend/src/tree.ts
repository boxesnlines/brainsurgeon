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

// Node ids from the tree root down through `tipId` (inclusive) — the path
// a user has selected by clicking through the tree, which may diverge
// from the greedily/sampled-chosen path baked into each node's own
// `on_path` at creation time.
export function getPathNodeIds(
  tipId: string | null,
  nodes: Record<string, TokenNode>,
): Set<string> {
  const ids = new Set<string>();
  let current = tipId;
  while (current !== null && nodes[current]) {
    ids.add(current);
    current = nodes[current].parent_id;
  }
  return ids;
}

// A node stays visible if it's a prompt token, on the currently selected
// path, part of the original generated spine (kept as a grayed-out trace
// even once superseded — never hidden, however deep), or a live
// alternative branching directly off the currently selected path.
// Alternatives hanging off an abandoned branch are hidden, since they're
// no longer reachable without first reselecting that branch.
export function isVisibleNode(
  node: TokenNode,
  selectedPathIds: Set<string>,
): boolean {
  if (node.kind === "prompt") return true;
  if (selectedPathIds.has(node.id)) return true;
  if (node.on_path) return true;
  return node.parent_id !== null && selectedPathIds.has(node.parent_id);
}
