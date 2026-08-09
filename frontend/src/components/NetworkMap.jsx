import { useMemo } from "react";

const TYPE_COLOR = {
  source: "#22c55e",
  pump: "#f59e0b",
  junction: "#60a5fa",
  consumer: "#94a3b8",
  tank: "#22d3ee",
};
const CONTAM_COLOR = "#f87171";
const TRAIL_COLOR = "#fca5a5";

function pos(network, id) {
  const n = network.nodes.find((x) => x.id === id);
  return n ? { x: 70 + n.x * 66, y: 70 + (12 - n.y) * 46 } : { x: 0, y: 0 };
}

/**
 * D3-friendly React network map.
 * Nodes/pipes are positioned from the backend-provided layout coordinates;
 * D3 scale logic is used for sizing/colouring driven by the current
 * simulation step (contamination intensity, wavefront dots).
 */
export default function NetworkMap({ network, sim, scenario, detections, traceResult, step }) {
  const dtEff = sim?.dt_s || 90;

  const conc = (id, s) => sim?.node_concentration?.[`n${id}`]?.[s] ?? 0;

  const maxConc = useMemo(() => {
    if (!sim) return 1;
    let mx = 1e-9;
    for (const key in sim.node_concentration) {
      for (const v of sim.node_concentration[key]) if (v > mx) mx = v;
    }
    return mx;
  }, [sim]);

  const edges = useMemo(() => {
    if (!network || !sim) return [];
    return network.edges.map((e) => {
      const series = sim.node_concentration[`n${e.source}`] || [];
      const mx = Math.max(...series, 0);
      let frontStart = Infinity;
      if (mx > 0) {
        const th = mx * 0.12;
        for (let i = 0; i < series.length; i++) {
          if (series[i] >= th) { frontStart = i; break; }
        }
      }
      const K = Math.max(1, Math.round(e.travel_time_s / dtEff));
      return { ...e, frontStart, K, max: mx };
    });
  }, [network, sim, dtEff]);

  const injectSteps = scenario ? Math.max(1, Math.round(scenario.duration_s / dtEff)) : 0;

  if (!network || !sim) {
    return <div className="map-empty">Loading network…</div>;
  }

  const best = traceResult?.fused?.best ?? traceResult?.bayesian?.best;
  const trueSrc = traceResult?.true_source ?? scenario?.source;

  return (
    <svg className="network-svg" viewBox="0 0 940 660" preserveAspectRatio="xMidYMid meet">
      <defs>
        <marker
          id="arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M0,0 L10,5 L0,10 z" fill="#64748b" />
        </marker>
      </defs>

      {edges.map((e) => {
        const a = pos(network, e.source);
        const b = pos(network, e.target);
        const val = conc(e.source, step);
        const scaled = Math.min(1, val / maxConc);
        const stroke = val > 0 ? CONTAM_COLOR : "#475569";
        const opacity = val > 0 ? 0.35 + 0.65 * scaled : 0.55;
        const width = 1.5 + (e.flow_lps / 150) * 6;

        const dots = [];
        // leading wavefront + fading trail
        for (let k = 0; k < 3; k++) {
          const s = step - k;
          if (s >= e.frontStart && s <= e.frontStart + e.K) {
            const p = (s - e.frontStart) / e.K;
            dots.push({ x: a.x + (b.x - a.x) * p, y: a.y + (b.y - a.y) * p, o: 1 - k * 0.3, c: TRAIL_COLOR });
          }
        }
        // trailing edge of the contaminated slug
        const tailStart = e.frontStart + injectSteps;
        for (let k = 0; k < 3; k++) {
          const s = step - k;
          if (s >= tailStart && s <= tailStart + e.K) {
            const p = (s - tailStart) / e.K;
            dots.push({ x: a.x + (b.x - a.x) * p, y: a.y + (b.y - a.y) * p, o: 1 - k * 0.3, c: CONTAM_COLOR });
          }
        }

        return (
          <g key={`${e.source}-${e.target}`}>
            <line
              x1={a.x} y1={a.y} x2={b.x} y2={b.y}
              stroke={stroke} strokeWidth={width} opacity={opacity}
              markerEnd="url(#arrow)"
            >
              <title>{`${e.source} → ${e.target} · flow ${e.flow_lps} L/s · travel ${e.travel_time_s}s`}</title>
            </line>
            {dots.map((d, i) => (
              <circle key={i} cx={d.x} cy={d.y} r={2.5 + 5 * scaled} fill={d.c} opacity={d.o} />
            ))}
          </g>
        );
      })}

      {network.nodes.map((n) => {
        const p = pos(network, n.id);
        const val = conc(n.id, step);
        const scaled = Math.min(1, val / maxConc);
        const r = 9 + (n.demand_lps / 30) * 5;
        const detected = detections?.some((d) => d.node === n.id);

        return (
          <g key={n.id} transform={`translate(${p.x}, ${p.y})`}>
            {n.has_sensor && (
              <circle
                r={r + 6}
                fill="none"
                stroke={detected ? "#ef4444" : "#facc15"}
                strokeWidth={1.5}
                opacity={detected ? 0.45 + 0.55 * Math.abs(Math.sin(step * 0.25)) : 0.9}
              />
            )}
            {best === n.id && (
              <circle
                r={r + 9 + 2 * Math.abs(Math.sin(step * 0.2))}
                fill="none"
                stroke="#ef4444"
                strokeWidth={2.5}
                strokeDasharray="4 3"
              />
            )}
            {trueSrc === n.id && (
              <circle
                r={r + 9 + 2 * Math.abs(Math.sin(step * 0.2))}
                fill="none"
                stroke="#22c55e"
                strokeWidth={2}
              />
            )}
            <circle r={r} fill={TYPE_COLOR[n.type] || "#64748b"} stroke="#0f172a" strokeWidth={1.5}
                    opacity={0.25 + 0.75 * (1 - scaled)}>
              <title>{`${n.name} (node ${n.id})`}</title>
            </circle>
            {val > 0 && (
              <circle r={r} fill={CONTAM_COLOR} opacity={0.35 + 0.65 * scaled}>
                <title>{`${n.name} — ${val.toFixed(2)} mg/L`}</title>
              </circle>
            )}
            <text y={r + 15} textAnchor="middle" className="node-label">{n.name}</text>
          </g>
        );
      })}
    </svg>
  );
}
