import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { Pill, colorOf, f3, n, pct } from "../components/common.jsx";

const SRC = { nsl: "NSL-KDD", unsw: "UNSW-NB15" };

function FamilyCard({ f, test, testing }) {
  const attackNames = Object.entries(f.attack_names).filter(([, v]) => v.length);
  return (
    <div className="panel family" style={{ borderTop: `4px solid ${colorOf(f.family)}` }} id={"fam-" + f.index}>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
        <h3 style={{ margin: 0 }}><Pill name={f.family} /></h3>
        <span className="sub">in {f.datasets.map((s) => SRC[s]).join(" + ")}</span>
      </div>
      <p style={{ margin: "10px 0" }}>{f.description}</p>
      {f.note && <p className="sub" style={{ borderLeft: "3px solid var(--warn, #c97b2a)", paddingLeft: 8 }}>{f.note}</p>}

      {attackNames.length > 0 && (
        <>
          <p className="sub" style={{ margin: "12px 0 4px" }}>Original attack labels grouped here</p>
          {attackNames.map(([s, names]) => (
            <p key={s} style={{ margin: "2px 0", fontSize: 13 }}><b>{SRC[s]}:</b> {names.join(", ")}</p>
          ))}
        </>
      )}

      <p className="sub" style={{ margin: "14px 0 6px" }}>Quick test: run one random labelled validation row of this family</p>
      <div className="chips">
        {f.datasets.map((s) => (
          <button key={s} className="chip" disabled={!f.samples[s] || testing} onClick={() => test(s, f.family)}>
            {SRC[s]} sample {f.samples[s] ? `(${f.samples[s]} available)` : "(none)"}
          </button>
        ))}
      </div>

      {f.models.length > 0 && (
        <>
          <p className="sub" style={{ margin: "14px 0 6px" }}>How well each attack-family model recognises it (sealed test, evaluated once)</p>
          <div className="tablewrap">
            <table>
              <thead><tr><th>Model</th><th className="r">Test rows</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th></tr></thead>
              <tbody>
                {f.models.map((m) => (
                  <tr key={m.id}>
                    <td>{m.name}</td><td className="r">{n(m.support)}</td><td className="r">{pct(m.precision)}</td>
                    <td className="r">{pct(m.recall)}</td>
                    <td className="r"><span className="f1bar"><i style={{ width: (m.f1 * 100) + "%", background: colorOf(f.family) }} /></span>{f3(m.f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="sub" style={{ fontSize: 12, marginTop: 6 }}>Recall: share of this family's flows the model finds. Precision: share of flows it labels as this family that really are.</p>
        </>
      )}
    </div>
  );
}

export default function Attacks({ inspect }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [testing, setTesting] = useState(false);
  useEffect(() => { api.attacks().then(setData).catch((e) => setErr(e.message)); }, []);

  const test = async (source, family) => {
    setTesting(true); setErr(null);
    try { const r = await api.sampleRow(source, family); inspect(r.text); } catch (e) { setErr(e.message); } finally { setTesting(false); }
  };

  return (
    <>
      <div className="page-head">
        <h1>Attack families</h1>
        <p>The models sort every flagged flow into one of these families. For each family: what it is, which original attack labels belong to it, a one-click test on a real labelled flow, and how reliably each model recognises it.</p>
      </div>
      {err && <div className="banner err">{err}</div>}
      {!data && !err && <div className="panel"><p>Loading…</p></div>}
      {data && (
        <>
          <nav className="chips" aria-label="Jump to family" style={{ marginBottom: 14 }}>
            {data.families.map((f) => <a key={f.family} className="chip" href={"#fam-" + f.index} onClick={(e) => { e.preventDefault(); document.getElementById("fam-" + f.index).scrollIntoView({ behavior: "smooth" }); }}>{f.family}</a>)}
          </nav>
          <div className="grid-auto families">
            {data.families.map((f) => <FamilyCard key={f.family} f={f} test={test} testing={testing} />)}
          </div>
        </>
      )}
    </>
  );
}
