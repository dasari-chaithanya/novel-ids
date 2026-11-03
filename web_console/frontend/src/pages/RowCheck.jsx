import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { ClassBars, Gauge, Occlusion, Pill, f3, pct } from "../components/common.jsx";
import ModePicker from "../components/ModePicker.jsx";

const FAMILIES = { nsl: ["Normal", "DoS/DDoS", "Recon", "Exploits"], unsw: ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"] };

export default function RowCheck({ initial, mode, setMode }) {
  const [text, setText] = useState(initial?.text || "");
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const [sel, setSel] = useState(null);

  const run = async (t = text, m = mode) => {
    if (!t.trim()) return;
    setBusy(true); setErr(null);
    try {
      const r = await api.row(t, m);
      setRes(r);
      setSel(r.primary.task1);
    } catch (e) { setErr(e.message); setRes(null); } finally { setBusy(false); }
  };
  const random = async (source, family) => {
    try { const r = await api.sampleRow(source, family); setText(r.text); run(r.text); } catch (e) { setErr(e.message); }
  };
  useEffect(() => { if (initial?.text) { setText(initial.text); run(initial.text); } }, [initial]);
  const changeMode = (m) => { setMode(m); if (res) run(text, m); };

  const chosen = res?.models.find((m) => m.id === sel);
  return (
    <>
      <div className="page-head">
        <h1>Inspect one flow</h1>
        <p>Paste one raw NSL-KDD or UNSW-NB15 record, or draw a random validation row. Every applicable model answers, with its class probabilities and which features drove the answer.</p>
      </div>
      <div className="grid2">
        <div>
          <div className="panel">
            <h3>Which model decides</h3>
            <ModePicker mode={mode} setMode={changeMode} />
          </div>
          <div className="panel">
            <h3>Record</h3>
            <textarea rows={6} value={text} onChange={(e) => setText(e.target.value)} aria-label="Raw record" placeholder="One raw record, comma separated" />
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" disabled={busy || !text.trim()} onClick={() => run()}>{busy ? "Checking…" : "Check this flow"}</button>
            </div>
            <p className="sub" style={{ margin: "16px 0 8px" }}>Random validation row</p>
            {Object.entries(FAMILIES).map(([src, fams]) => (
              <div className="chips" key={src}>
                <span className="sub" style={{ width: 86 }}>{src === "nsl" ? "NSL-KDD" : "UNSW-NB15"}</span>
                <button className="chip" onClick={() => random(src)}>any</button>
                {fams.map((f) => <button key={f} className="chip" onClick={() => random(src, f)}>{f}</button>)}
              </div>
            ))}
          </div>
          {res && (
            <div className="panel">
              <h3>Shared features seen by M3</h3>
              <div className="tablewrap">
                <table><thead><tr><th>Feature</th><th className="r">Raw</th><th className="r">Scaled</th><th>Available</th></tr></thead>
                  <tbody>{res.m3.features.map((f) => <tr key={f.name}><td>{f.name}</td><td className="r">{+f.raw.toPrecision(6)}</td><td className="r">{f.scaled.toFixed(4)}</td><td>{f.available ? "yes" : "no (not in this dataset)"}</td></tr>)}</tbody></table>
              </div>
            </div>
          )}
        </div>
        <div>
          {err && <div className="banner err" style={{ marginTop: 0 }}>{err}</div>}
          {!res && !err && <div className="panel empty">Pick a random row or paste a record to see the verdict.</div>}
          {res && (
            <>
              <div className="panel">
                <div className="verdict">
                  <span className={"word " + res.verdict}>{res.verdict === "attack" ? "Attack" : "Normal"}</span>
                  {res.verdict === "attack" && <span style={{ fontSize: 20, fontWeight: 600 }}>{res.family} <span className="sub">({pct(res.family_p)})</span></span>}
                </div>
                <p className="sub">{res.source_name} record · decided by {res.mode_name} (Task 1 binary, then Task 2 family){res.label && <> · true label <Pill name={res.label} /></>}</p>
                <Gauge p={res.p_attack} />
                {res.notes.length > 0 && <ul className="plain">{res.notes.map((x, i) => <li key={i}>{x}</li>)}</ul>}
              </div>
              <div className="panel">
                <h3>All models</h3>
                <div className="tablewrap">
                  <table><thead><tr><th>Task</th><th>Model</th><th>Answer</th><th className="r">Confidence</th><th /></tr></thead>
                    <tbody>{res.models.map((m) => {
                      const top = Math.max(...m.probabilities.map((p) => p.p));
                      return (
                        <tr key={m.id} className={"click" + (m.id === sel ? " sel" : "")} onClick={() => setSel(m.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setSel(m.id)}>
                          <td>{m.task}</td><td>{m.name}</td><td><Pill name={m.prediction} /></td><td className="r">{pct(top)}</td><td className="sub">{m.id === sel ? "shown" : "show"}</td>
                        </tr>);
                    })}</tbody></table>
                </div>
              </div>
              {chosen && (
                <div className="panel">
                  <h3>{chosen.name}</h3>
                  <ClassBars probs={chosen.probabilities} />
                  <h3 style={{ margin: "20px 0 10px" }}>What drove this answer</h3>
                  <Occlusion data={chosen.explanation} />
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
