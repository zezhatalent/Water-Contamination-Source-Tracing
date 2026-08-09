import { fmtSeconds } from "../utils";

export default function ControlPanel({
  busy,
  msg,
  scenario,
  detections,
  gnnStatus,
  onNewScenario,
  onTrace,
  onValidate,
  onTrain,
  step,
  maxStep,
  onStep,
  playing,
  onTogglePlay,
  speed,
  onSpeed,
}) {
  return (
    <div className="card">
      <h3>Controls</h3>
      <div className="btn-row">
        <button className="btn primary" onClick={() => onNewScenario({})} disabled={busy}>
          New random scenario
        </button>
        <button className="btn" onClick={() => onNewScenario({ source: 6 })} disabled={busy}>
          Inject at node 6
        </button>
        <button className="btn" onClick={onTrace} disabled={busy || !detections?.length}>
          Trace source
        </button>
        <button className="btn" onClick={() => onValidate(20)} disabled={busy}>
          Validate (20 runs)
        </button>
        <button className="btn accent" onClick={onTrain} disabled={busy}>
          Train GNN
        </button>
      </div>

      {msg && <p className="panel-msg">{msg}</p>}

      {scenario && (
        <div className="info-block">
          <h4>Scenario</h4>
          <dl>
            <dt>True source</dt>
            <dd>
              {scenario.source} · {scenario.source_name}
            </dd>
            <dt>Injected mass</dt>
            <dd>{scenario.mass_g} g</dd>
            <dt>Duration</dt>
            <dd>{scenario.duration_s}s</dd>
            <dt>Injection start</dt>
            <dd>{fmtSeconds(scenario.start_time_s)}</dd>
            <dt>Half-life</dt>
            <dd>{fmtSeconds(scenario.half_life_s)}</dd>
            <dt>Sensors triggered</dt>
            <dd>{detections?.length ?? 0}</dd>
          </dl>
        </div>
      )}

      <div className="info-block">
        <h4>Playback</h4>
        <div className="play-row">
          <button className="btn small" onClick={onTogglePlay} disabled={maxStep === 0}>
            {playing ? "Pause" : "Play"}
          </button>
          <select value={speed} onChange={(e) => onSpeed(Number(e.target.value))}>
            <option value={150}>slow</option>
            <option value={90}>normal</option>
            <option value={45}>fast</option>
            <option value={20}>very fast</option>
          </select>
        </div>
        <input
          className="step-slider"
          type="range"
          min={0}
          max={maxStep}
          value={Math.min(step, maxStep)}
          onChange={(e) => onStep(Number(e.target.value))}
          disabled={maxStep === 0}
        />
        <div className="slider-labels">
          <span>start</span>
          <span>step {Math.min(step, maxStep)}</span>
          <span>end</span>
        </div>
      </div>

      {gnnStatus && (
        <div className="info-block">
          <h4>GNN model</h4>
          {gnnStatus.state === "training" && <p className="muted">Training on synthetic scenarios…</p>}
          {gnnStatus.state === "done" && (
            <p>
              Trained in {gnnStatus.elapsed_s}s · {gnnStatus.train_samples} samples ·
              val acc {Math.round((gnnStatus.history.val_acc?.[gnnStatus.history.val_acc.length - 1] ?? 0) * 100)}%
            </p>
          )}
          {gnnStatus.state === "error" && <p className="muted">{gnnStatus.message}</p>}
        </div>
      )}
    </div>
  );
}
