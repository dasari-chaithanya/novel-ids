async function j(res) {
  if (!res.ok) {
    let msg = res.statusText;
    try { const b = await res.json(); msg = b.detail || msg; } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return res.json();
}
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(j);
export const api = {
  models: () => fetch("/api/models").then(j),
  results: () => fetch("/api/results").then(j),
  samples: () => fetch("/api/samples").then(j),
  sampleRow: (source, family) => fetch(`/api/sample-row?source=${source}${family ? `&family=${encodeURIComponent(family)}` : ""}`).then(j),
  analyzeFile: (file, mode = "auto") => { const f = new FormData(); f.append("file", file); f.append("mode", mode); return fetch("/api/analyze", { method: "POST", body: f }).then(j); },
  analyzeText: (text, mode = "auto") => { const f = new FormData(); f.append("text", text); f.append("mode", mode); return fetch("/api/analyze", { method: "POST", body: f }).then(j); },
  analyzeSample: (name, mode = "auto") => fetch(`/api/analyze/sample/${encodeURIComponent(name)}?mode=${mode}`, { method: "POST" }).then(j),
  row: (text, mode = "auto") => post("/api/analyze/row", { text, explain: true, mode }),
  attacks: () => fetch("/api/attacks").then(j),
  scanRows: (id, family, offset = 0) => fetch(`/api/history/${id}/rows?offset=${offset}${family ? `&family=${encodeURIComponent(family)}` : ""}`).then(j),
  history: () => fetch("/api/history").then(j),
  scan: (id) => fetch(`/api/history/${id}`).then(j),
  clear: () => fetch("/api/history", { method: "DELETE" }).then(j),
};
