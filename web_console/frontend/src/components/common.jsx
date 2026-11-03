import React from "react";

export const CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"];
export const CLASS_COLORS = ["var(--c0)", "var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)"];
export const colorOf = (name) => CLASS_COLORS[Math.max(0, CLASSES.indexOf(name === "Attack" ? "DoS/DDoS" : name))];
export const pct = (x, d = 1) => (x == null ? "—" : (x * 100).toFixed(d) + "%");
export const f3 = (x, d = 3) => (x == null ? "—" : x.toFixed(d));
export const n = (x) => (x == null ? "—" : x.toLocaleString("en-US"));
export const ROLE = { specialist: "specialist", pooled: "pooled", ablation: "ablation" };

export function Gauge({ p, threshold = 0.5 }) {
  const thr = threshold * 100 + "%";
  const pos = Math.min(Math.max(p, 0.03), 0.97) * 100 + "%";
  return (
    <div>
      <div className="tape" style={{ "--thr": thr, "--p": pos }} role="img"
           aria-label={`Attack probability ${pct(p, 2)}; the model calls a flow an attack above ${pct(threshold, 0)}`}>
        <div className="thr"><span>decision 0.5</span></div>
        <div className="pin"><span>{pct(p, 2)}</span></div>
      </div>
      <div className="tape-ends"><span>0 normal</span><span>1 attack</span></div>
    </div>
  );
}

export function ClassBars({ probs }) {
  const top = probs.reduce((b, r, i) => (r.p > probs[b].p ? i : b), 0);
  return (
    <div className="bars">
      {probs.map((r, i) => (
        <div key={r.class} className={"bar" + (i === top ? " top" : "")}>
          <span className="nm">{r.class}</span>
          <div className="track"><div className="fill" style={{ width: Math.max(r.p * 100, 0.4) + "%", background: colorOf(r.class) }} /></div>
          <span className="val">{pct(r.p, 1)}</span>
        </div>
      ))}
    </div>
  );
}

export function Occlusion({ data }) {
  const items = data.items;
  const max = Math.max(...items.map((i) => Math.abs(i.delta)), 1e-6);
  return (
    <div className="bars">
      {items.map((r) => {
        const w = (Math.abs(r.delta) / max) * 50;
        const up = r.delta >= 0;
        return (
          <div key={r.feature} className="dv">
            <span title={r.feature}>{r.feature}</span>
            <div className="axis">
              <div className="seg" style={{ width: w + "%", left: up ? "50%" : 50 - w + "%", background: up ? "var(--bad)" : "var(--ok)", borderRadius: 3 }} />
            </div>
            <span className="val" style={{ textAlign: "right", color: "var(--ink-2)" }}>{r.delta > 0 ? "+" : ""}{r.delta.toFixed(2)}</span>
          </div>
        );
      })}
      <p className="sub" style={{ fontSize: 12.5 }}>
        How much the log-odds of <b>{data.target}</b> fall when one feature is blanked. Red bars support that answer, green bars argue against it. This is an occlusion sensitivity check, not SHAP.
      </p>
    </div>
  );
}

export function Confusion({ cm, classes }) {
  return (
    <div className="tablewrap">
      <table className="cm">
        <thead><tr><th>true ↓ / pred →</th>{classes.map((c) => <th key={c} className="r">{c}</th>)}</tr></thead>
        <tbody>
          {cm.map((row, i) => {
            const tot = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={i}><th>{classes[i]}</th>
                {row.map((v, j) => (
                  <td key={j} className={"r" + (i === j ? " diag" : "")} title={`${((100 * v) / tot).toFixed(1)}% of ${classes[i]}`}
                      style={v ? { background: `color-mix(in srgb, var(--accent) ${Math.round(6 + 60 * v / tot)}%, transparent)` } : undefined}>{n(v)}</td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Spark({ values, best, lo, hi, color = "var(--accent)", w = 220, h = 64 }) {
  if (!values?.length) return null;
  const L = 4, R = 4, T = 6, B = 6;
  const x = (i) => L + (i * (w - L - R)) / Math.max(values.length - 1, 1);
  const y = (v) => T + ((hi - Math.min(Math.max(v, lo), hi)) * (h - T - B)) / (hi - lo);
  const d = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="spark" role="img" aria-label={`Validation macro-F1 over ${values.length} epochs, from ${values[0].toFixed(3)} to ${values[values.length - 1].toFixed(3)}`}>
      <path d={d} fill="none" stroke={color} strokeWidth="2" />
      {values.map((v, i) => <circle key={i} cx={x(i)} cy={y(v)} r={i + 1 === best ? 3.6 : 2.2} fill={i + 1 === best ? color : "var(--panel)"} stroke={color} strokeWidth="1.4" />)}
    </svg>
  );
}

export const Pill = ({ name }) => <span className="pill" style={{ background: colorOf(name) }}>{name}</span>;
