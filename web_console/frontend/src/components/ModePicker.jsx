import React from "react";

// Which models decide the verdict. "auto" = the specialist for whichever dataset format the records are in.
export const MODES = [
  ["auto", "Auto", "Detect the dataset and use its specialist"],
  ["nsl", "NSL-KDD", "M1 specialist (12×12 grid, all NSL-KDD features)"],
  ["unsw", "UNSW-NB15", "M2 specialist (15×15 grid, all UNSW-NB15 features)"],
  ["pooled", "Mixed / pooled", "M3 model trained on both datasets (12 shared features)"],
];

export default function ModePicker({ mode, setMode }) {
  const cur = MODES.find(([k]) => k === mode);
  return (
    <div>
      <div className="seg-ctl" role="radiogroup" aria-label="Which model decides">
        {MODES.map(([k, label]) => (
          <button key={k} role="radio" aria-checked={mode === k} className={mode === k ? "on" : ""} onClick={() => setMode(k)}>{label}</button>
        ))}
      </div>
      <p className="sub" style={{ margin: "6px 0 0", fontSize: 12.5 }}>{cur[2]}. All applicable models still run; this picks which ones give the verdict.</p>
    </div>
  );
}
