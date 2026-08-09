import { fmtSeconds } from "../utils";

function MethodCard({ title, result, trueSrc, hint }) {
  if (!result) {
    return (
      <div className="method-card">
        <h4>{title}</h4>
        <p className="muted">{hint || "Not available yet."}</p>
      </div>
    );
  }
  const correct = result.best === trueSrc;
  return (
    <div className={`method-card ${correct ? "card-ok" : "card-warn"}`}>
      <div className="method-head">
        <h4>{title}</h4>
        <span className={`pill ${correct ? "ok" : "warn"}`}>{correct ? "correct" : "missed"}</span>
      </div>
      <div className="big">{result.best_name}</div>
      <div className="sub">node {result.best}</div>
      <div className="conf-track">
        <div className="conf-fill" style={{ width: `${result.confidence * 100}%` }} />
      </div>
      <div className="sub">
        confidence {Math.round(result.confidence * 100)}% · injection ≈{" "}
        {fmtSeconds(result.injection_time_est_s)}
      </div>
      <ul className="rank-list">
        {result.ranking.slice(0, 5).map((r) => (
          <li key={r.node} className={r.node === trueSrc ? "row-true" : ""}>
            <span className="rank-name">{r.name}</span>
            <span className="rank-bar">
              <span style={{ width: `${r.probability * 100}%` }} />
            </span>
            <span className="rank-prob">{Math.round(r.probability * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function TracerPanel({ traceResult }) {
  if (!traceResult) {
    return (
      <div className="card">
        <h3>Source tracing</h3>
        <p className="muted">
          Run a scenario, then press "Trace source" to localize the contamination.
        </p>
      </div>
    );
  }
  if (!traceResult.detected) {
    return (
      <div className="card">
        <h3>Source tracing</h3>
        <p className="muted">{traceResult.message}</p>
      </div>
    );
  }
  const trueSrc = traceResult.true_source;

  return (
    <div className="card">
      <div className="card-title">
        <span>Source tracing</span>
        <span className="pill warn">true source: {trueSrc}</span>
      </div>
      <MethodCard title="Bayesian (graph)" result={traceResult.bayesian} trueSrc={trueSrc} />
      <MethodCard
        title="GNN"
        result={traceResult.gnn}
        trueSrc={trueSrc}
        hint="Train the GNN model to enable this estimator."
      />
      <MethodCard title="Fused" result={traceResult.fused} trueSrc={trueSrc} />
    </div>
  );
}
