export default function NetworkInfo({ network }) {
  if (!network) {
    return (
      <div className="card">
        <h3>Network</h3>
        <p className="muted">Loading…</p>
      </div>
    );
  }

  return (
    <div className="card">
      <h3>Network ({network.num_nodes} nodes · {network.num_edges} pipes)</h3>

      <h4>Junctions</h4>
      <table className="data-table">
        <thead>
          <tr>
            <th>id</th>
            <th>name</th>
            <th>type</th>
            <th>demand L/s</th>
            <th>sensor</th>
          </tr>
        </thead>
        <tbody>
          {network.nodes.map((n) => (
            <tr key={n.id}>
              <td>{n.id}</td>
              <td>{n.name}</td>
              <td>{n.type}</td>
              <td>{n.demand_lps}</td>
              <td>{n.has_sensor ? "●" : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h4>Pipes</h4>
      <table className="data-table">
        <thead>
          <tr>
            <th>from</th>
            <th>to</th>
            <th>L (m)</th>
            <th>D (mm)</th>
            <th>flow L/s</th>
            <th>v (m/s)</th>
            <th>t (s)</th>
          </tr>
        </thead>
        <tbody>
          {network.edges.map((e) => (
            <tr key={`${e.source}-${e.target}`}>
              <td>{e.source}</td>
              <td>{e.target}</td>
              <td>{e.length_m}</td>
              <td>{e.diameter_mm}</td>
              <td>{e.flow_lps}</td>
              <td>{e.velocity_mps}</td>
              <td>{e.travel_time_s}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
