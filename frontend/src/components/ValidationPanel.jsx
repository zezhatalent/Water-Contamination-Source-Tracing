import * as d3 from "d3";

function MetricTile({ label, value, suffix }) {
  return (
    <div className="tile">
      <div className="tile-value">
        {value == null ? "–" : `${(value * 100).toFixed(1)}${suffix}`}
      </div>
      <div className="tile-label">{label}</div>
    </div>
  );
}

export default function ValidationPanel({ validation, onRun, busy }) {
  if (!validation) {
    return (
      <div className="card">
        <div className="card-title">
          <span>Validation</span>
          <button className="btn small" onClick={onRun} disabled={busy}>
            Run validation
          </button>
        </div>
        <p className="muted">
          Runs N randomized contamination scenarios and measures source-localization
          accuracy (top-1, top-3, mean rank, topological distance).
        </p>
      </div>
    );
  }

  const m = validation.metrics;
  const perSource = validation.per_source_accuracy;
  const cm = validation.confusion_matrix;
  const cmMax = Math.max(1, ...cm.flat());

  return (
    <div className="card">
      <div className="card-title">
        <span>Validation results</span>
        <button className="btn small" onClick={onRun} disabled={busy}>
          Re-run (20)
        </button>
      </div>

      <div className="tile-row">
        <MetricTile label="Detected" value={m.detection_rate} suffix="%" />
        <MetricTile label="Bayes top-1" value={m.bayesian_top1} suffix="%" />
        {m.gnn_top1 != null && <MetricTile label="GNN top-1" value={m.gnn_top1} suffix="%" />}
        <MetricTile label="Fused top-1" value={m.fused_top1} suffix="%" />
        <MetricTile label="Fused top-3" value={m.fused_top3} suffix="%" />
        <MetricTile label="Within 1 hop" value={m.fused_within_1hop} suffix="%" />
      </div>
      <div className="sub muted">
        {m.n_detectable} detectable / {m.n_scenarios} scenarios · mean rank {m.fused_mean_rank} ·
        mean distance {m.fused_mean_graph_distance} hops · injection-time MAE{" "}
        {m.injection_time_mae_s}s
      </div>

      <h4>Per-source top-1 accuracy (fused)</h4>
      <div className="bar-chart">
        {perSource.map((r) => (
          <div className="bar-row" key={r.node}>
            <span className="bar-label" title={r.name}>
              {r.node}
            </span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${(r.top1 ?? 0) * 100}%`,
                  background:
                    r.top1 == null ? "#334155"
                    : r.top1 === 1 ? "#22c55e"
                    : r.top1 >= 0.5 ? "#f59e0b" : "#ef4444",
                }}
              />
            </div>
            <span className="bar-val">{r.count}</span>
          </div>
        ))}
      </div>

      <h4>Confusion matrix (true → predicted)</h4>
      <div className="confusion-wrap">
        <div className="confusion" style={{ gridTemplateColumns: `repeat(${cm.length}, 1fr)` }}>
          {cm.flatMap((row, i) =>
            row.map((v, j) => (
              <div
                key={`${i}-${j}`}
                className="cm-cell"
                style={{ background: `rgba(239,68,68,${v / cmMax})` }}
                title={`true ${i} → predicted ${j}: ${v}`}
              />
            ))
          )}
        </div>
        <div className="sub muted">rows = true source, columns = predicted source</div>
      </div>
    </div>
  );
}
