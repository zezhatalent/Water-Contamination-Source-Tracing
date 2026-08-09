import { useEffect, useState } from "react";
import * as api from "./api";
import NetworkMap from "./components/NetworkMap";
import ControlPanel from "./components/ControlPanel";
import SensorPanel from "./components/SensorPanel";
import TracerPanel from "./components/TracerPanel";
import ValidationPanel from "./components/ValidationPanel";
import NetworkInfo from "./components/NetworkInfo";

export default function App() {
  const [network, setNetwork] = useState(null);
  const [payload, setPayload] = useState(null);
  const [scenario, setScenario] = useState(null);
  const [sensors, setSensors] = useState([]);
  const [detections, setDetections] = useState([]);
  const [sim, setSim] = useState(null);
  const [traceResult, setTraceResult] = useState(null);
  const [validation, setValidation] = useState(null);
  const [gnnStatus, setGnnStatus] = useState(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(90);

  useEffect(() => {
    api
      .getNetwork()
      .then(setNetwork)
      .catch((e) => setMsg(String(e)));
  }, []);

  useEffect(() => {
    if (network && !payload) newScenario();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [network]);

  async function newScenario(opts = {}) {
    setBusy(true);
    setMsg("");
    setTraceResult(null);
    try {
      const p = await api.newScenario(opts);
      applyPayload(p);
    } catch (e) {
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  }

  function applyPayload(p) {
    setPayload(p);
    setNetwork((prev) => prev ?? p.network);
    setScenario(p.scenario);
    setSensors(p.sensors);
    setDetections(p.detections);
    setSim(p.sim);
    setStep(0);
    setPlaying(true);
  }

  // animation loop
  useEffect(() => {
    if (!sim || !playing) return;
    const id = setInterval(() => {
      setStep((s) => {
        if (s >= sim.n_steps - 1) {
          setPlaying(false);
          return sim.n_steps - 1;
        }
        return s + 1;
      });
    }, speed);
    return () => clearInterval(id);
  }, [sim, playing, speed]);

  async function runTrace() {
    setBusy(true);
    setMsg("");
    try {
      setTraceResult(await api.trace());
    } catch (e) {
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runValidation(n = 20) {
    setBusy(true);
    setMsg("");
    try {
      setValidation(await api.runValidation({ n_scenarios: n, seed: 7, use_gnn: true }));
    } catch (e) {
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function trainGnn() {
    setBusy(true);
    setMsg("");
    setGnnStatus({ state: "training" });
    try {
      const r = await api.trainGnn({ n_scenarios: 300, epochs: 40, seed: 7 });
      setGnnStatus({ state: "done", ...r });
    } catch (e) {
      setGnnStatus({ state: "error", message: String(e) });
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  }

  const maxStep = sim ? sim.n_steps - 1 : 0;
  const simTime = sim && step != null ? (step * sim.dt_s).toFixed(0) : "0";

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>Water Contamination Source Tracing</h1>
          <p className="subtitle">
            AI + Graph Analysis · GNN / Bayesian source localization on a simulated
            water distribution network
          </p>
        </div>
        {busy && <div className="busy">Working…</div>}
      </header>

      {msg && <div className="error-banner">{msg}</div>}

      <main className="layout">
        <aside className="col-left">
          <ControlPanel
            busy={busy}
            msg={msg}
            scenario={scenario}
            detections={detections}
            gnnStatus={gnnStatus}
            onNewScenario={newScenario}
            onTrace={runTrace}
            onValidate={runValidation}
            onTrain={trainGnn}
            step={step}
            maxStep={maxStep}
            onStep={setStep}
            playing={playing}
            onTogglePlay={() => setPlaying((p) => !p)}
            speed={speed}
            onSpeed={setSpeed}
          />
          <TracerPanel traceResult={traceResult} />
        </aside>

        <section className="col-center">
          <div className="card map-card">
            <div className="card-title">
              <span>Network map &amp; contamination flow</span>
              <span className="muted">
                step {step} / {maxStep} · t = {simTime}s
              </span>
            </div>
            <NetworkMap
              network={network}
              sim={sim}
              scenario={scenario}
              detections={detections}
              traceResult={traceResult}
              step={step}
            />
            <div className="legend">
              <span><i className="dot source" /> source</span>
              <span><i className="dot pump" /> pump</span>
              <span><i className="dot junction" /> junction</span>
              <span><i className="dot consumer" /> consumer</span>
              <span><i className="dot tank" /> tank</span>
              <span><i className="ring sensor" /> sensor</span>
              <span><i className="ring trace" /> traced source</span>
              <span><i className="ring true" /> true source</span>
              <span><i className="ring alert" /> contamination</span>
            </div>
          </div>
          <ValidationPanel
            validation={validation}
            onRun={() => runValidation(20)}
            busy={busy}
          />
        </section>

        <aside className="col-right">
          <SensorPanel sensors={sensors} step={step} />
          <NetworkInfo network={network} />
        </aside>
      </main>
    </div>
  );
}
