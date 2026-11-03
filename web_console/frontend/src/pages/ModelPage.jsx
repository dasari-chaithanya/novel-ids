import React from "react";
import { f3, n, pct } from "../components/common.jsx";

export default function ModelPage({ info }) {
  if (!info) return <div className="panel empty" style={{ marginTop: 24 }}>Loading models…</div>;
  const par = info.parity;
  return (
    <>
      <div className="page-head">
        <h1>Models</h1>
        <p>The seven checkpoints this console serves. Each file is hash-checked at start-up against the training run, and the architecture source is the exact file the models were trained with. On a GPU the console runs BF16 autocast like the training evaluation; on CPU it falls back to FP32, where a few borderline rows can flip.</p>
      </div>
      <div className="cards">
        {info.models.map((m) => (
          <div key={m.id} className="card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <b>{m.name}</b>
              <span className={"tag " + (m.sha_ok ? "ok" : "warn")}>{m.sha_ok ? "hash verified" : "hash mismatch"}</span>
            </div>
            <span className="sub">Task {m.task} · input {m.input}{m.variant ? ` · ${m.variant}` : ""} · {m.role} · {m.classes.length} classes · {n(m.params)} parameters</span>
            <span className="sub">Selected epoch {m.epoch} · validation macro-F1 {f3(m.val?.macro_f1, 4)} · test macro-F1 {f3(m.sealed?.test_metrics?.macro_f1, 4)}</span>
            <span className="mono">{m.sha256}</span>
          </div>
        ))}
      </div>

      <div className="panel" style={{ marginTop: 20 }}>
        <h3>Does the console reproduce training?</h3>
        {!par ? <p className="sub">The parity check has not been run (backend/tools/parity_check.py).</p> : (
          <>
            <p className="sub" style={{ marginBottom: 12 }}>Every validation row was re-read from the raw dataset files through this console's parser and compared with the tensor used in training. Result: <b>{par.tensor_parity}</b>.</p>
            <div className="tablewrap">
              <table><thead><tr><th>Input</th><th className="r">Rows</th><th className="r">Max |difference|</th><th className="r">Rows not bit-identical</th><th>Labels agree</th></tr></thead>
                <tbody>{Object.entries(par.inputs).map(([k, r]) => <tr key={k}><td>{k}</td><td className="r">{n(r.rows)}</td><td className="r">{r.max_abs_diff}</td><td className="r">{n(r.rows_not_bit_identical)}</td><td>{r.label_binary_agreement ? "yes" : "no"}</td></tr>)}</tbody></table>
            </div>
            <div className="tablewrap" style={{ marginTop: 12 }}>
              <table><thead><tr><th>Model</th><th className="r">Rows</th><th>Console ({par.device}, {par.precision})</th><th>Stored at training (GPU, BF16)</th><th>Same</th></tr></thead>
                <tbody>{Object.entries(par.models).map(([k, r]) => {
                  const fmt = (x) => ("tp" in x ? `TP ${n(x.tp)} · FP ${n(x.fp)} · FN ${n(x.fn)}` : `macro-F1 ${f3(x.macro_f1, 4)} · acc ${pct(x.accuracy, 2)}`);
                  return <tr key={k}><td>{k}</td><td className="r">{n(r.rows)}</td><td>{fmt(r.website)}</td><td>{fmt(r.checkpoint_val)}</td><td>{r.match ? "identical" : "differs"}</td></tr>;
                })}</tbody></table>
            </div>
          </>
        )}
      </div>

      <div className="panel">
        <h3>Input formats</h3>
        <ul className="plain">
          <li><b>NSL-KDD</b>: the 41 KDD fields in their standard order, optionally followed by the attack label and difficulty (as in KDDTrain+.txt). Routed to M1 and M3.</li>
          <li><b>UNSW-NB15</b>: the 47 fields of the raw UNSW-NB15_1..4.csv records (srcip … ct_dst_src_ltm), optionally followed by attack_cat and Label. Routed to M2 and M3. The 45-column training-set/testing-set CSVs are a different feature set and are rejected.</li>
          <li>A header row with the standard column names is optional; columns are then matched by name.</li>
          <li>Categories never seen in training (a new service, say) are encoded as unknown and flagged in the notes.</li>
        </ul>
      </div>
    </>
  );
}
