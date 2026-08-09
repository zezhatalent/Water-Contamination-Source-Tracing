// Thin wrapper around the FastAPI backend.
// In development the Vite proxy forwards /api/* to http://127.0.0.1:8000.
// For a separately-hosted backend set VITE_API_BASE, e.g. "http://localhost:8000".

const BASE = import.meta.env.VITE_API_BASE || "";

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`API ${res.status}: ${text.slice(0, 300)}`);
  }
  return res.json();
}

export const getHealth = () => request("/");
export const getNetwork = () => request("/api/network");
export const newScenario = (body = {}) =>
  request("/api/scenario/new", { method: "POST", body: JSON.stringify(body) });
export const trace = () => request("/api/tracing/trace", { method: "POST" });
export const runValidation = (body) =>
  request("/api/validation/run", { method: "POST", body: JSON.stringify(body) });
export const trainGnn = (body) =>
  request("/api/gnn/train", { method: "POST", body: JSON.stringify(body) });
