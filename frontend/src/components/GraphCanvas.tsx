/**
 * Force-directed graph drawn on a <canvas> — no external library.
 * Runs a simple spring/repulsion simulation to place nodes.
 */
import { useEffect, useRef } from "react";

type Node = { id: string; type: string; description?: string };
type Edge = { source: string; target: string; relation: string };

interface Props {
  nodes: Node[];
  edges: Edge[];
  highlight?: string[];   // node ids to highlight (seeds)
  width?: number;
  height?: number;
}

const COLOR: Record<string, string> = {
  PERSON: "#818cf8", CONCEPT: "#fb923c", AWARD: "#34d399",
  INSTITUTION: "#38bdf8", PLACE: "#f472b6", UNKNOWN: "#64748b",
};

export default function GraphCanvas({ nodes, edges, highlight = [], width = 820, height = 460 }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!ref.current || nodes.length === 0) return;
    const canvas = ref.current;
    const ctx = canvas.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.scale(dpr, dpr);

    // initial positions on a circle
    const pos: Record<string, { x: number; y: number; vx: number; vy: number }> = {};
    nodes.forEach((n, i) => {
      const a = (i / nodes.length) * Math.PI * 2;
      pos[n.id] = { x: width / 2 + Math.cos(a) * 160, y: height / 2 + Math.sin(a) * 140, vx: 0, vy: 0 };
    });

    // force simulation
    const ids = nodes.map(n => n.id);
    for (let iter = 0; iter < 150; iter++) {
      // repulsion
      for (let a = 0; a < ids.length; a++) {
        for (let b = a + 1; b < ids.length; b++) {
          const pa = pos[ids[a]], pb = pos[ids[b]];
          const dx = pa.x - pb.x, dy = pa.y - pb.y;
          const d = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
          const f = 3500 / (d * d);
          pa.vx += (dx / d) * f; pa.vy += (dy / d) * f;
          pb.vx -= (dx / d) * f; pb.vy -= (dy / d) * f;
        }
      }
      // spring along edges
      for (const e of edges) {
        const pa = pos[e.source], pb = pos[e.target];
        if (!pa || !pb) continue;
        const dx = pb.x - pa.x, dy = pb.y - pa.y;
        const d = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
        const f = (d - 90) * 0.04;
        pa.vx += (dx / d) * f; pa.vy += (dy / d) * f;
        pb.vx -= (dx / d) * f; pb.vy -= (dy / d) * f;
      }
      // gravity + damping
      for (const id of ids) {
        const p = pos[id];
        p.vx = (p.vx + (width / 2 - p.x) * 0.002) * 0.82;
        p.vy = (p.vy + (height / 2 - p.y) * 0.002) * 0.82;
        p.x = Math.max(45, Math.min(width - 45, p.x + p.vx));
        p.y = Math.max(28, Math.min(height - 28, p.y + p.vy));
      }
    }

    ctx.clearRect(0, 0, width, height);

    // draw edges
    const hl = new Set(highlight);
    for (const e of edges) {
      const pa = pos[e.source], pb = pos[e.target];
      if (!pa || !pb) continue;
      const isActive = hl.has(e.source) || hl.has(e.target);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle = isActive ? "#818cf8" : "#334155";
      ctx.lineWidth = isActive ? 1.5 : 1;
      ctx.stroke();
      // arrowhead
      const ang = Math.atan2(pb.y - pa.y, pb.x - pa.x);
      const r = 15;
      const ax = pb.x - r * Math.cos(ang), ay = pb.y - r * Math.sin(ang);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 7 * Math.cos(ang - 0.4), ay - 7 * Math.sin(ang - 0.4));
      ctx.lineTo(ax - 7 * Math.cos(ang + 0.4), ay - 7 * Math.sin(ang + 0.4));
      ctx.closePath();
      ctx.fillStyle = isActive ? "#818cf8" : "#334155";
      ctx.fill();
      // edge label
      ctx.fillStyle = "#475569";
      ctx.font = "8px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(e.relation.replace(/_/g, " "), (pa.x + pb.x) / 2, (pa.y + pb.y) / 2 - 4);
    }

    // draw nodes
    for (const n of nodes) {
      const p = pos[n.id];
      if (!p) continue;
      const isHl = hl.has(n.id);
      const color = COLOR[n.type] || COLOR.UNKNOWN;
      const r = isHl ? 20 : 13;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = color + (isHl ? "" : "99");
      ctx.fill();
      if (isHl) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.fillStyle = "#fff";
      ctx.font = `${isHl ? "bold " : ""}${isHl ? 10 : 9}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(n.id.length > 11 ? n.id.slice(0, 10) + "…" : n.id, p.x, p.y);
    }
  }, [nodes, edges, highlight, width, height]);

  if (nodes.length === 0)
    return <div className="canvas-empty">No graph yet — build it first.</div>;

  return <canvas ref={ref} style={{ display: "block", borderRadius: 8 }} />;
}
