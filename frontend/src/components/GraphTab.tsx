import { useEffect, useRef } from "react";
import type { GraphData } from "../api";

const COLOR: Record<string, string> = {
  PERSON: "#818cf8", CONCEPT: "#fb923c", AWARD: "#34d399",
  INSTITUTION: "#38bdf8", PLACE: "#f472b6", UNKNOWN: "#64748b",
};

function GraphCanvas({ nodes, edges, highlight = [] }: { nodes: GraphData["nodes"]; edges: GraphData["edges"]; highlight?: string[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const W = 860, H = 500;

  useEffect(() => {
    if (!ref.current || nodes.length === 0) return;
    const canvas = ref.current;
    const ctx = canvas.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    ctx.scale(dpr, dpr);

    const pos: Record<string, { x: number; y: number; vx: number; vy: number }> = {};
    nodes.forEach((n, i) => {
      const a = (i / nodes.length) * Math.PI * 2;
      pos[n.id] = { x: W / 2 + Math.cos(a) * 170, y: H / 2 + Math.sin(a) * 150, vx: 0, vy: 0 };
    });

    const ids = nodes.map(n => n.id);
    for (let iter = 0; iter < 160; iter++) {
      for (let a = 0; a < ids.length; a++) for (let b = a + 1; b < ids.length; b++) {
        const pa = pos[ids[a]], pb = pos[ids[b]];
        const dx = pa.x - pb.x, dy = pa.y - pb.y;
        const d = Math.max(Math.sqrt(dx*dx + dy*dy), 1), f = 4000 / (d*d);
        pa.vx += dx/d*f; pa.vy += dy/d*f; pb.vx -= dx/d*f; pb.vy -= dy/d*f;
      }
      for (const e of edges) {
        const pa = pos[e.source], pb = pos[e.target];
        if (!pa || !pb) continue;
        const dx = pb.x-pa.x, dy = pb.y-pa.y, d = Math.max(Math.sqrt(dx*dx+dy*dy), 1), f = (d-100)*0.04;
        pa.vx += dx/d*f; pa.vy += dy/d*f; pb.vx -= dx/d*f; pb.vy -= dy/d*f;
      }
      for (const id of ids) {
        const p = pos[id];
        p.vx = (p.vx + (W/2-p.x)*0.002)*0.82; p.vy = (p.vy + (H/2-p.y)*0.002)*0.82;
        p.x = Math.max(50, Math.min(W-50, p.x+p.vx)); p.y = Math.max(30, Math.min(H-30, p.y+p.vy));
      }
    }

    ctx.clearRect(0, 0, W, H);
    const hl = new Set(highlight);

    for (const e of edges) {
      const pa = pos[e.source], pb = pos[e.target];
      if (!pa || !pb) continue;
      const active = hl.has(e.source) || hl.has(e.target);
      ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle = active ? "#818cf8" : "#334155"; ctx.lineWidth = active ? 1.5 : 1; ctx.stroke();
      const ang = Math.atan2(pb.y-pa.y, pb.x-pa.x), r = 15;
      const ax = pb.x-r*Math.cos(ang), ay = pb.y-r*Math.sin(ang);
      ctx.beginPath(); ctx.moveTo(ax, ay);
      ctx.lineTo(ax-7*Math.cos(ang-0.4), ay-7*Math.sin(ang-0.4));
      ctx.lineTo(ax-7*Math.cos(ang+0.4), ay-7*Math.sin(ang+0.4));
      ctx.closePath(); ctx.fillStyle = active ? "#818cf8" : "#334155"; ctx.fill();
      ctx.fillStyle = "#475569"; ctx.font = "8px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(e.relation.replace(/_/g," "), (pa.x+pb.x)/2, (pa.y+pb.y)/2-4);
    }

    for (const n of nodes) {
      const p = pos[n.id]; if (!p) continue;
      const isHl = hl.has(n.id), color = COLOR[n.type] || COLOR.UNKNOWN, r = isHl ? 20 : 13;
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI*2);
      ctx.fillStyle = color + (isHl ? "" : "99"); ctx.fill();
      if (isHl) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.fillStyle = "#fff"; ctx.font = `${isHl?"bold ":""}${isHl?10:9}px sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(n.id.length > 12 ? n.id.slice(0,11)+"…" : n.id, p.x, p.y);
    }
  }, [nodes, edges, highlight]);

  return <canvas ref={ref} style={{ display: "block", borderRadius: 8, background: "#0f172a" }} />;
}

interface Props { graph: GraphData | null }

export default function GraphTab({ graph }: Props) {
  if (!graph) return (
    <div className="panel">
      <div className="empty-state">Go to <strong>Documents</strong> tab and click <strong>Build Knowledge Graph</strong> first.</div>
    </div>
  );
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h2>Knowledge Graph</h2>
          <p className="panel-sub">{graph.nodes.length} entities · {graph.edges.length} relationships extracted from 5 documents</p>
        </div>
      </div>
      <GraphCanvas nodes={graph.nodes} edges={graph.edges} />
      <div className="legend">
        {Object.entries(COLOR).filter(([k]) => k !== "UNKNOWN").map(([type, color]) => (
          <span key={type} className="legend-item">
            <span className="legend-dot" style={{ background: color }} />{type}
          </span>
        ))}
      </div>
    </div>
  );
}
