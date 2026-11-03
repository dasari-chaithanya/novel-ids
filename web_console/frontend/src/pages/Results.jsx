import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { Confusion, Spark, f3, n, pct } from "../components/common.jsx";

const sel = (m) => (m.sealed?.checkpoint || m.sealed?.model || {});
const ok = (b) => <span className={"tag " + (b ? "ok" : "warn")}>{b ? "met" : "missed"}</span>;

function T1Row({ label, d, rows, sub }) {
  const p = d.precision_malicious, r = d.recall_malicious;
  return (
    <tr className={sub ? "subrow" : undefined}>
      <td>{label}</td><td className="r">{n(rows)}</td><td className="r">{f3(d.macro_f1, 4)}</td><td className="r">{pct(d.accuracy, 2)}</td>
      <td className="r">{pct(p, 2)} {ok(p >= 0.95)}</td><td className="r">{pct(r, 2)} {ok(r >= 0.95)}</td><td className="r">{pct(d.fpr, 2)}</td>
      <td className="r">{n(d.tp)} · {n(d.fp)} · {n(d.fn)}</td>
    </tr>
  );
}

export default function Results() {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => { api.results().then(setD).catch((e) => setErr(e.message)); }, []);
  if (err) return <div className="banner err">{err}</div>;
  if (!d) return <div className="panel empty" style={{ marginTop: 24 }}>Loading results…</div>;
  const M = Object.fromEntries(d.models.map((m) => [m.id, m]));
  const t1 = ["task1_m1", "task1_m2", "task1_m3_b1", "task1_m3_b2"].filter((k) => M[k]);
  const t2 = ["task2_m1", "task2_m2", "task2_m3"].filter((k) => M[k]);
  const T = (k) => M[k].sealed.test_metrics;

  return (
    <>
      <div className="page-head">
        <h1>Results</h1>
        <p>Sealed-test results for every model, each evaluated once after training, with the epoch chosen on validation. <a href="/report" target="_blank" rel="noreferrer">Open the full report</a> for the data contract, recipe history, audits and limitations.</p>
      </div>

      <div className="panel">
        <h3>Task 1 · binary detection (Normal vs Attack)</h3>
        <p className="sub" style={{ marginBottom: 12 }}>Targets: attack precision and recall at least 95%, false-positive rate under 5%.</p>
        <div className="tablewrap">
          <table>
            <thead><tr><th>Model</th><th className="r">Test rows</th><th className="r">Macro-F1</th><th className="r">Accuracy</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">FPR</th><th className="r">TP · FP · FN</th></tr></thead>
            <tbody>
              {t1.flatMap((k) => {
                const tm = T(k);
                const rows = [<T1Row key={k} label={M[k].name} d={tm} rows={M[k].sealed.test_rows} />];
                if (tm.nsl) rows.push(<T1Row key={k + "n"} sub label="  on NSL-KDD rows" d={tm.nsl} rows={tm.nsl.rows} />, <T1Row key={k + "u"} sub label="  on UNSW-NB15 rows" d={tm.unsw} rows={tm.unsw.rows} />);
                return rows;
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h3>Task 2 · attack family</h3>
        <div className="tablewrap">
          <table>
            <thead><tr><th>Model</th><th className="r">Test rows</th><th className="r">Classes</th><th className="r">Macro-F1</th><th className="r">Accuracy</th><th className="r">Weighted F1</th><th className="r">Attack P / R</th></tr></thead>
            <tbody>{t2.map((k) => { const tm = T(k); return (
              <tr key={k}><td>{M[k].name}</td><td className="r">{n(M[k].sealed.test_rows)}</td><td className="r">{tm.supported_classes}</td><td className="r">{f3(tm.macro_f1)}</td>
                <td className="r">{pct(tm.accuracy, 2)}</td><td className="r">{f3(tm.weighted_f1)}</td><td className="r">{pct(tm.attack_vs_normal.precision)} / {pct(tm.attack_vs_normal.recall)}</td></tr>); })}
              {M.task2_m3 && ["nsl", "unsw"].map((s) => (
                <tr key={s} className="subrow"><td>  M3 on {s === "nsl" ? "NSL-KDD" : "UNSW-NB15"} rows</td><td className="r">{n(T("task2_m3")[s].rows)}</td><td className="r">{T("task2_m3")[s].supported_classes}</td>
                  <td className="r">{f3(T("task2_m3")[s].macro_f1)}</td><td className="r">{pct(T("task2_m3")[s].accuracy, 2)}</td><td className="r">{f3(T("task2_m3")[s].weighted_f1)}</td><td className="r">{pct(T("task2_m3")[s].attack_vs_normal.precision)} / {pct(T("task2_m3")[s].attack_vs_normal.recall)}</td></tr>))}
            </tbody>
          </table>
        </div>
        <div className="tablewrap" style={{ marginTop: 14 }}>
          <table>
            <thead><tr><th>Class</th>{t2.map((k) => <th key={k} className="r">{M[k].input} F1 (support)</th>)}</tr></thead>
            <tbody>{["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"].map((c) => (
              <tr key={c}><td>{c}</td>{t2.map((k) => { const r = T(k).per_class[c]; return <td key={k} className="r">{r && r.support ? `${f3(r.f1)} (${n(r.support)})` : "N/A"}</td>; })}</tr>))}</tbody>
          </table>
        </div>
        <p className="sub" style={{ marginTop: 8 }}>N/A: NSL-KDD has no Backdoors or Generic/Fuzzers rows, so M1's head has four classes. On UNSW-NB15 many DoS, Exploits and Backdoor records share identical feature vectors, which limits how well any model can separate them.</p>
      </div>

      <div className="panel">
        <h3>Task 2 confusion matrices (sealed test)</h3>
        <div className="grid-auto">
          {t2.map((k) => (
            <div key={k}><p style={{ margin: "4px 0 8px" }}><b>{M[k].name}</b></p><Confusion cm={T(k).confusion_matrix} classes={M[k].classes} /></div>
          ))}
        </div>
      </div>

      <div className="panel">
        <h3>Validation macro-F1 by epoch</h3>
        <div className="cards">
          {[...t1, ...t2].map((k) => {
            const ep = M[k].epochs.map((e) => e.macro_f1);
            const lo = Math.floor(Math.min(...ep) * 50) / 50, hi = Math.min(1, Math.ceil(Math.max(...ep) * 50) / 50 + 0.005);
            return (
              <div key={k} className="card">
                <b>{M[k].name}</b>
                <Spark values={ep} best={sel(M[k]).epoch} lo={lo} hi={hi} />
                <span className="sub">epoch {sel(M[k]).epoch} selected · val {f3(ep[sel(M[k]).epoch - 1], 4)} · {(M[k].epochs.at(-1).train_seconds_total / 3600).toFixed(2)} h training</span>
              </div>
            );
          })}
        </div>
      </div>
    </>
  );
}
