import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Confusion, Pill, colorOf, f3, n, pct } from "../components/common.jsx";
import ModePicker from "../components/ModePicker.jsx";

function Summary({ s }) {
  const fams = s.family_counts.filter((c) => c.class !== "Normal");
  const total = fams.reduce((a, c) => a + c.count, 0) || 1;
  return (
    <div className="panel">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3>{s.source_name} · {n(s.n_rows)} flows</h3>
        <span className="sub">{s.seconds}s on {s.device.toUpperCase()} ({s.precision}) · {n(s.rows_per_s)} flows/s</span>
      </div>
      <p className="sub" style={{ margin: "4px 0 0" }}>Verdict by <b>{s.mode_name}</b>: {s.primary_names.join(" + ")}</p>
      <div className="kv" style={{ margin: "14px 0" }}>
        <div><b>{n(s.n_attack)}</b><span>flagged as attack ({s.pct_attack.toFixed(1)}%)</span></div>
        <div><b>{n(s.n_rows - s.n_attack)}</b><span>normal</span></div>
        {s.agreement_specialist_vs_pooled != null && <div><b>{pct(s.agreement_specialist_vs_pooled)}</b><span>specialist and pooled M3 agree</span></div>}
        <div><b>{n(s.labelled_rows)}</b><span>rows with a ground-truth label</span></div>
      </div>
      <p className="sub" style={{ marginBottom: 6 }}>Attack family of each flagged flow (filter them below)</p>
      <div className="stack" role="img" aria-label={fams.map((c) => `${c.class} ${c.count}`).join(", ")}>
        {fams.filter((c) => c.count).map((c) => <div key={c.class} style={{ width: (100 * c.count) / total + "%", background: colorOf(c.class) }} />)}
      </div>
      <div className="legend">{fams.map((c) => <span key={c.class}><i style={{ background: colorOf(c.class) }} />{c.class} {n(c.count)}</span>)}</div>
      {s.notes.length > 0 && <ul className="plain">{s.notes.slice(0, 8).map((x, i) => <li key={i}>{x}</li>)}</ul>}
    </div>
  );
}

function ModelTable({ s }) {
  return (
    <div className="panel">
      <h3>Every model that applies to {s.source_name}</h3>
      <div className="tablewrap">
        <table>
          <thead><tr><th>Task</th><th>Model</th><th>Role</th><th className="r">Predicted attacks</th>
            {s.labelled_rows > 0 && <><th className="r">Accuracy</th><th className="r">Macro-F1 / F1</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">FPR</th></>}</tr></thead>
          <tbody>
            {s.models.map((m) => {
              const lc = m.label_check;
              const attacks = m.counts.slice(1).reduce((a, b) => a + b, 0);
              return (
                <tr key={m.id}>
                  <td>{m.task === 1 ? "1 · binary" : "2 · family"}</td><td>{m.name}</td><td>{m.role}</td><td className="r">{n(attacks)}</td>
                  {s.labelled_rows > 0 && (m.task === 1
                    ? <><td className="r">{pct(lc.accuracy, 2)}</td><td className="r">{f3(lc.f1, 4)}</td><td className="r">{pct(lc.precision, 2)}</td><td className="r">{pct(lc.recall, 2)}</td><td className="r">{pct(lc.fpr, 2)}</td></>
                    : <><td className="r">{pct(lc.accuracy, 2)}</td><td className="r">{f3(lc.macro_f1)}</td><td className="r" colSpan={3}>{lc.supported_classes} classes present</td></>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {s.labelled_rows > 0 && <p className="sub" style={{ marginTop: 8 }}>Task 1 rows show attack F1; Task 2 rows show macro-F1 over the classes present in this file. Scores use the labels in your file.</p>}
    </div>
  );
}

function Families({ s }) {
  const t2 = s.models.filter((m) => m.task === 2 && m.label_check);
  if (!t2.length) return null;
  return (
    <div className="panel">
      <h3>Attack-family results against your labels</h3>
      <div className="grid-auto">
        {t2.map((m) => {
          const lc = m.label_check;
          const present = lc.per_class.map((r, i) => [r, i]).filter(([r]) => r.support || r.predicted);
          const idx = present.map(([, i]) => i);
          return (
            <div key={m.id}>
              <p style={{ margin: "4px 0 8px" }}><b>{m.name}</b> <span className="sub">macro-F1 {f3(lc.macro_f1)}</span></p>
              <Confusion cm={idx.map((i) => idx.map((j) => lc.confusion_matrix[i][j]))} classes={idx.map((i) => m.classes[i])} />
              <div className="tablewrap" style={{ marginTop: 8 }}>
                <table><thead><tr><th>Class</th><th className="r">Support</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th></tr></thead>
                  <tbody>{present.map(([r]) => <tr key={r.class}><td>{r.class}</td><td className="r">{n(r.support)}</td><td className="r">{pct(r.precision)}</td><td className="r">{pct(r.recall)}</td><td className="r">{f3(r.f1)}</td></tr>)}</tbody></table>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Preview({ res, inspect }) {
  const [family, setFamily] = useState(null);       // null = all flows
  const [page, setPage] = useState(null);           // server page for the chosen filter
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const ids = res.summary.models.map((m) => m.id);
  const counts = Object.fromEntries(res.summary.family_counts.map((c) => [c.class, c.count]));

  useEffect(() => { setFamily(null); setOffset(0); setPage(null); }, [res.id]);
  useEffect(() => {
    if (family == null && offset === 0) { setPage(null); return; }
    setLoading(true);
    api.scanRows(res.id, family, offset).then(setPage).catch(() => setPage(null)).finally(() => setLoading(false));
  }, [res.id, family, offset]);

  const rows = page ? page.rows : res.preview;
  const matching = page ? page.matching : (family ? counts[family] : res.summary.n_rows);
  const pick = (f) => { setFamily(f); setOffset(0); };
  return (
    <div className="panel">
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
        <h3>{family ? `${family} flows` : "All flows"} <span className="sub">({n(matching)}{rows.length < matching ? `, showing ${n(offset + 1)}–${n(offset + rows.length)}` : ""})</span></h3>
        <a className="btn ghost" href={`/api/history/${res.id}/download`}>Download all results (CSV)</a>
      </div>
      <div className="chips" role="group" aria-label="Filter by verdict" style={{ marginBottom: 10 }}>
        <button className={"chip" + (family == null ? " on" : "")} onClick={() => pick(null)}>All {n(res.summary.n_rows)}</button>
        {res.summary.family_counts.map((c) => (
          <button key={c.class} className={"chip" + (family === c.class ? " on" : "")} disabled={!c.count} onClick={() => pick(c.class)}>
            <i className="dot" style={{ background: colorOf(c.class) }} />{c.class} {n(c.count)}
          </button>
        ))}
      </div>
      {loading && <p className="sub">Loading…</p>}
      <div className="tablewrap" style={{ maxHeight: 460 }}>
        <table>
          <thead><tr><th>Line</th><th>Label</th><th>Verdict</th><th className="r">P(attack)</th><th>Family</th>
            {ids.map((i) => <th key={i}>{i.replace("task", "T").replace("_", " ").toUpperCase()}</th>)}<th /></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.line} className={r.raw ? "click" : ""} onClick={() => r.raw && inspect(r.raw)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && r.raw && inspect(r.raw)}>
                <td>{r.line}</td><td>{r.label ? <Pill name={r.label} /> : "—"}</td>
                <td style={{ color: r.verdict === "attack" ? "var(--bad)" : "var(--ok)", fontWeight: 600 }}>{r.verdict}</td>
                <td className="r">{pct(r.p_attack, 2)}</td><td>{r.verdict === "attack" ? r.family : "—"}</td>
                {ids.map((i) => <td key={i}>{r[i]}</td>)}<td className="sub">{r.raw ? "inspect →" : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {matching > 200 && (
        <div className="row" style={{ marginTop: 10, gap: 8 }}>
          <button className="btn ghost" disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - 200))}>← Previous 200</button>
          <button className="btn ghost" disabled={offset + 200 >= matching || loading} onClick={() => setOffset(offset + 200)}>Next 200 →</button>
        </div>
      )}
    </div>
  );
}

export default function Analyze({ inspect, mode, setMode }) {
  const [samples, setSamples] = useState([]);
  const [busy, setBusy] = useState(null);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [text, setText] = useState("");
  const [over, setOver] = useState(false);
  const fileRef = useRef();
  useEffect(() => { api.samples().then((d) => setSamples(d.files)).catch(() => {}); }, []);

  const go = async (label, fn) => {
    setBusy(label); setErr(null);
    try { setRes(await fn()); } catch (e) { setErr(e.message); } finally { setBusy(null); }
  };
  const onFile = (f) => f && go(f.name, () => api.analyzeFile(f, mode));

  return (
    <>
      <div className="page-head">
        <h1>Analyze traffic</h1>
        <p>Upload raw NSL-KDD or UNSW-NB15 records. The console detects the dataset, rebuilds the exact inputs the models were trained on, and runs every model that applies: the binary detectors (Task 1) and the attack-family classifiers (Task 2).</p>
      </div>
      <div className="grid2">
        <div>
          <div className="panel">
            <h3>1 · What traffic is it?</h3>
            <ModePicker mode={mode} setMode={setMode} />
          </div>
          <div className="panel">
            <h3>2 · Try a validation sample</h3>
            <p className="sub" style={{ marginBottom: 12 }}>Rows from the validation partitions in their raw format, with labels, so the console can score itself. The sealed test partitions are never used here.</p>
            <div className="stackcol">
              {samples.map((s) => (
                <button key={s.name} className="sample" disabled={!!busy} onClick={() => go(s.title, () => api.analyzeSample(s.name, mode))}>
                  <b>{s.title}</b><span>{n(s.rows)} rows · {Object.entries(s.class_counts).map(([k, v]) => `${k} ${v}`).join(" · ")}</span>
                </button>
              ))}
              {!samples.length && <p className="sub">No samples found (run tools/make_samples.py).</p>}
            </div>
            <p className="sub" style={{ marginTop: 10 }}>Download: {samples.map((s, i) => <React.Fragment key={s.name}>{i > 0 && " · "}<a href={`/api/samples/${s.name}`}>{s.name}</a></React.Fragment>)}</p>
          </div>
          <div className="panel">
            <h3>Or your own records</h3>
            <div className={"drop" + (over ? " over" : "")} role="button" tabIndex={0} onClick={() => fileRef.current.click()}
                 onKeyDown={(e) => e.key === "Enter" && fileRef.current.click()}
                 onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
                 onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0]); }}>
              <b>Drop a CSV here or click to choose</b>
              <span className="sub">NSL-KDD: 41 fields (+ label, difficulty) · UNSW-NB15: 47 fields (+ attack_cat, Label) · header optional</span>
            </div>
            <input ref={fileRef} type="file" accept=".csv,.txt" hidden onChange={(e) => onFile(e.target.files[0])} />
            <label className="sub" htmlFor="paste" style={{ display: "block", margin: "14px 0 6px" }}>Or paste rows (one record per line)</label>
            <textarea id="paste" rows={5} value={text} onChange={(e) => setText(e.target.value)} placeholder="0,tcp,http,SF,232,8153,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,5,5,0.2,0.2,0,0,1,0,0,30,255,1,0,0.03,0.04,0.03,0.01,0,0.01,normal,21" />
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" disabled={!!busy || !text.trim()} onClick={() => go("pasted rows", () => api.analyzeText(text, mode))}>Analyze pasted rows</button>
            </div>
          </div>
        </div>
        <div>
          {busy && <div className="panel"><p>Analyzing {busy}…</p></div>}
          {err && <div className="banner err" style={{ marginTop: 0 }}>{err}</div>}
          {!busy && !res && !err && <div className="panel empty">Results appear here. Start with a validation sample on the left.</div>}
          {res && !busy && <><Summary s={res.summary} /><ModelTable s={res.summary} /></>}
        </div>
      </div>
      {res && !busy && <><Families s={res.summary} /><Preview res={res} inspect={inspect} /></>}
    </>
  );
}
