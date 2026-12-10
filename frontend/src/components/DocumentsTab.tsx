import type { Doc, GraphStatus } from "../api";

interface Props {
  docs: Doc[];
  status: GraphStatus;
  building: boolean;
  buildPct: number;
  buildCurrent: string;
  onBuild: () => void;
  recommendedQueries: string[];
  onSelectQuery: (query: string) => void;
}

export default function DocumentsTab({
  docs,
  status,
  building,
  buildPct,
  buildCurrent,
  onBuild,
  recommendedQueries,
  onSelectQuery,
}: Props) {
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h2>Source Documents</h2>
          <p className="panel-sub">These {docs.length} documents are the knowledge base for all 3 RAG methods.</p>
        </div>
        <div className="build-controls">
          {status.state === "ready" ? (
            <span className="badge-green">✓ Graph ready — {status.nodes} nodes, {status.edges} edges</span>
          ) : (
            <span className="badge-blue">Graph not built yet</span>
          )}
          <button className="btn-primary" onClick={onBuild} disabled={building}>
            {building ? `Building… ${buildPct}%` : status.state === "ready" ? "Rebuild Graph" : "Build Knowledge Graph"}
          </button>
        </div>
      </div>

      {building && (
        <div className="progress-wrap">
          <div className="progress-bar" style={{ width: `${buildPct}%` }} />
          <span className="progress-label">
            Extracting entities from: <strong>{buildCurrent}</strong>
          </span>
        </div>
      )}

      <div className="doc-grid">
        {docs.map((doc) => (
          <div key={doc.id} className="doc-card">
            <h3>{doc.title}</h3>
            <p>{doc.text.trim()}</p>
          </div>
        ))}
      </div>

      <div className="recommended-section">
        <h3>Recommended Questions</h3>
        <p className="panel-sub">Try these multi-hop questions across the documents in Compare Methods:</p>
        <div className="samples">
          {recommendedQueries.map((q) => (
            <button key={q} className="sample-btn" onClick={() => onSelectQuery(q)}>
              {q}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
