import * as d3 from "d3";
import { clamp, fmtSeconds } from "../utils";

function Sparkline({ data }) {
  if (!data || data.length < 2) return <svg width={150} height={42} className="spark" />;
  const max = Math.max(...data, 1e-9);
  const min = Math.min(...data, 0);
  const span = max - min || 1;
  const line = d3
    .line()
    .x((d, i) => (i / (data.length - 1)) * 148)
    .y((d) => 40 - ((d - min) / span) * 36);
  return (
    <svg width={150} height={42} className="spark">
      <path d={line(data)} fill="none" stroke="#fbbf24" strokeWidth={1.4} />
    </svg>
  );
}

function valAt(arr, i) {
  if (!arr || !arr.length) return null;
  const v = arr[clamp(i, 0, arr.length - 1)];
  return v == null ? null : v;
}

export default function SensorPanel({ sensors, step }) {
  if (!sensors.length) {
    return (
      <div className="card">
        <h3>Sensors</h3>
        <p className="muted">No scenario loaded yet.</p>
      </div>
    );
  }
  const detectedCount = sensors.filter((s) => s.detected).length;

  return (
    <div className="card">
      <div className="card-title">
        <span>Sensors ({sensors.length})</span>
        <span className={detectedCount ? "badge-alert" : "muted"}>
          {detectedCount ? `${detectedCount} alarmed` : "all clean"}
        </span>
      </div>
      <div className="sensor-list">
        {sensors.map((s) => {
          const ph = valAt(s.ph, step);
          const turb = valAt(s.turbidity, step);
          const cond = valAt(s.conductivity, step);
          const c = valAt(s.concentration, step);
          return (
            <div key={s.node} className={`sensor ${s.detected ? "detected" : ""}`}>
              <div className="sensor-head">
                <span className="sensor-name">{s.name}</span>
                <span className="sensor-state">
                  {s.detected ? `alert @ ${fmtSeconds(s.detection_time_s)}` : "clean"}
                </span>
              </div>
              <div className="sensor-values">
                <span title="pH">pH {ph == null ? "–" : ph.toFixed(2)}</span>
                <span title="turbidity">NTU {turb == null ? "–" : turb.toFixed(2)}</span>
                <span title="conductivity">µS {cond == null ? "–" : cond.toFixed(0)}</span>
                <span title="concentration" className={c > 0 ? "hl" : ""}>
                  {c == null || c <= 0 ? "0" : `${c.toFixed(2)} mg/L`}
                </span>
              </div>
              <Sparkline data={s.turbidity} />
            </div>
          );
        })}
      </div>
    </div>
  );
}
