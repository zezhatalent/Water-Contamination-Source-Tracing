export function fmtSeconds(s) {
  if (s == null) return "–";
  const mins = Math.floor(s / 60);
  const secs = Math.round(s % 60);
  return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
}

export function fmtHours(s) {
  if (s == null) return "–";
  const h = Math.floor(s / 3600);
  const m = Math.round((s % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function last(arr) {
  return arr && arr.length ? arr[arr.length - 1] : 0;
}

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
