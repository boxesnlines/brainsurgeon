import type { TokenNode } from "./types";

const COLUMN_WIDTH = 190;
const ROW_HEIGHT = 68;

export type Position = { x: number; y: number };

// Lays out the tree so the prompt and the greedily-chosen generation path
// form one straight horizontal row (the "spine"), with alternates stacked
// below the node they branch from. depth is used directly as the column
// index, so prompt nodes and generated nodes share one contiguous x-axis.
export function layoutTree(
  nodes: Record<string, TokenNode>,
): Record<string, Position> {
  const byColumn = new Map<number, TokenNode[]>();
  for (const n of Object.values(nodes)) {
    const col = byColumn.get(n.depth) ?? [];
    col.push(n);
    byColumn.set(n.depth, col);
  }

  const rowOf: Record<string, number> = {};
  const positions: Record<string, Position> = {};

  const columns = Array.from(byColumn.keys()).sort((a, b) => a - b);
  for (const col of columns) {
    const colNodes = byColumn.get(col)!;
    const occupied = new Set<number>();

    // Spine nodes (prompt tokens, or the greedily-chosen token) claim their
    // parent's row first so the main path stays a straight line; alternates
    // fill outward from there afterward.
    const spineFirst = [...colNodes].sort((a, b) => {
      const aSpine = a.kind === "prompt" || a.on_path;
      const bSpine = b.kind === "prompt" || b.on_path;
      return aSpine === bSpine ? 0 : aSpine ? -1 : 1;
    });

    for (const n of spineFirst) {
      const parentRow = n.parent_id !== null ? (rowOf[n.parent_id] ?? 0) : 0;
      let row = parentRow;
      let offset = 1;
      while (occupied.has(row)) {
        row = parentRow + offset;
        offset++;
      }
      occupied.add(row);
      rowOf[n.id] = row;
      positions[n.id] = { x: col * COLUMN_WIDTH, y: row * ROW_HEIGHT };
    }
  }

  return positions;
}
