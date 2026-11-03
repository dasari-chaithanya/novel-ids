import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { colorOf, n, pct } from "../components/common.jsx";

export default function History({ inspect }) {
  const [rows, setRows] = useState(null);
  const [sel, setSel] = useState(null);
  const load = () => api.history().then(setRows);
  useEffect(() => { load(); }, []);
  const open = async (id) => setSel(await api.scan(id));

  return (
    <>
      <div className="page-head">
        <h1>History</h1>
        <p>Every analysis is saved on this machine so you can reopen it or download the results.</p>
      </div>
      <div className="grid2" style={{ gridTemplateColumns: sel ? undefined : "1fr" }}>
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
            <h3>{rows ? `${rows.length} scans` : "Loading…"}</h3>
            {rows?.length > 0 && <button className="btn ghost" onClick={async () => { if (confirm("Delete all saved scans?")) { await api.clear(); setSel(null); load(); } }}>Clear history</button>}
          </div>
          {rows && rows.length === 0 ? <div className="empty">No scans yet. Analyze traffic or inspect a flow to start.</div> : (
            <div className="tablewrap">
              <table>
                <thead><tr><th>#</th><th>When (UTC)</th><th>Type</th><th>Name</th><th className="r">Flows</th><th className="r">Attacks</th></tr></thead>
                <tbody>
                  {(rows || []).map((r) => (
                    <tr key={r.id} className="click" onClick={() => open(r.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && open(r.id)}>
                      <td>{r.id}</td><td>{r.ts}</td><td>{r.kind}</td><td>{r.name}</td><td className="r">{n(r.n_rows)}</td><td className="r">{n(r.n_attack)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        {sel && (
          <div className="panel">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3>Scan {sel.id}: {sel.name}</h3>
              <button className="btn ghost" onClick={() => setSel(null)}>Close</button>
            </div>
            {sel.kind === "row" ? (
              <>
                <p style={{ margin: "10px 0" }}><b>{sel.summary.verdict === "attack" ? `Attack · ${sel.summary.family}` : "Normal"}</b> <span className="sub">P(attack) {pct(sel.summary.p_attack, 2)}{sel.summary.label ? ` · label ${sel.summary.label}` : ""}</span></p>
                <p className="mono">{sel.preview.raw}</p>
                <button className="btn" style={{ marginTop: 12 }} onClick={() => inspect(sel.preview.raw)}>Inspect again</button>
              </>
            ) : (
              <>
                <div className="kv" style={{ margin: "12px 0" }}>
                  <div><b>{n(sel.n_rows)}</b><span>{sel.summary.source_name} flows</span></div>
                  <div><b>{sel.summary.pct_attack.toFixed(1)}%</b><span>flagged as attack</span></div>
                </div>
                <div className="legend" style={{ marginBottom: 14 }}>
                  {sel.summary.family_counts.map((c) => <span key={c.class}><i style={{ background: colorOf(c.class) }} />{c.class} {n(c.count)}</span>)}
                </div>
                <a className="btn" style={{ textDecoration: "none", display: "inline-block" }} href={`/api/history/${sel.id}/download`}>Download results CSV</a>
              </>
            )}
          </div>
        )}
      </div>
    </>
  );
}
