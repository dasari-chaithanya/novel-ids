"""NOVEL-IDS · IDS-MTran console (Streamlit).

Same models, same preprocessing as the FastAPI console: it imports backend/app/engine.py and backend/app/gate2d.py,
so every prediction goes through the SHA-checked training architecture and the Gate 2D transform.

    streamlit run web_console/streamlit_app.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))
from app.engine import Engine, DEVICE, PRECISION  # noqa: E402
from app.gate2d import ParseError, M3_FEATURES  # noqa: E402

SAMPLES = BACKEND / "data" / "samples"
REPORTS = BACKEND / "data" / "reports"
SOURCE_NAME = {"nsl": "NSL-KDD", "unsw": "UNSW-NB15"}
MODES = {"auto": "Auto (dataset specialist)", "nsl": "NSL-KDD specialist (M1)",
         "unsw": "UNSW-NB15 specialist (M2)", "pooled": "Pooled model (M3, both datasets)"}
FAMILY_INFO = {
    "Normal": "Legitimate traffic. The first job of any IDS is to leave it alone.",
    "DoS/DDoS": "Floods or malformed packets that exhaust a host or link (neptune, smurf, teardrop).",
    "Recon": "Scanning and probing to map hosts, ports and services (ipsweep, nmap, portsweep, satan).",
    "Exploits": "Gaining access through a vulnerability, password guessing or a malicious payload.",
    "Backdoors": "Hidden remote access that bypasses authentication. UNSW-NB15 only and very rare.",
    "Generic/Fuzzers": "UNSW-NB15 only: generic attacks on block ciphers and fuzzers sending random data.",
}

st.set_page_config(page_title="NOVEL-IDS · IDS-MTran", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetric"] {background: rgba(76, 139, 245, 0.08); border: 1px solid rgba(76, 139, 245, 0.28); border-radius: 10px; padding: 10px 14px;}
.verdict {border-radius: 12px; padding: 16px 20px; font-size: 1.35rem; font-weight: 700;}
.v-attack {background: rgba(220, 70, 50, 0.14); color: #e0533f; border: 1px solid rgba(220, 70, 50, 0.45);}
.v-normal {background: rgba(40, 170, 100, 0.14); color: #2fae6b; border: 1px solid rgba(40, 170, 100, 0.45);}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the seven IDS-MTran checkpoints…")
def get_engine() -> Engine:
    return Engine()


eng = get_engine()


def primary(src: str, mode: str):
    if mode in SOURCE_NAME and mode != src:
        raise ValueError(f"You picked {SOURCE_NAME[mode]}, but the records are {SOURCE_NAME[src]}. "
                         f"Choose {SOURCE_NAME[src]}, Auto or Pooled.")
    if mode == "pooled":
        return eng.models["task1_m3_b1"], eng.models["task2_m3"]
    spec = eng.for_source(src)
    return (next(m for m in spec if m.task == 1 and m.entry["role"] == "specialist"),
            next(m for m in spec if m.task == 2 and m.entry["role"] == "specialist"))


def analyze(text: str, mode: str):
    run = eng.run(text)
    if run["n_ok"] == 0:
        raise ValueError("No row could be read: " + "; ".join(t for _, t in run["row_notes"][:5]))
    src = run["source"]
    m1, m2 = primary(src, mode)
    p_att = run["probs"][m1.id][:, 1]
    attack = p_att >= 0.5
    P2 = run["probs"][m2.id]
    fam = np.where(attack, P2[:, 1:].argmax(1) + 1, 0)
    rows = pd.DataFrame({
        "label": [None if l is None else eng.pre.classes[l] for l in run["labels"]],
        "verdict": np.where(attack, "attack", "normal"),
        "p_attack": p_att.round(4),
        "family": [m2.classes[i] for i in fam],
    })
    for mid, P in run["probs"].items():
        rows[mid] = [eng.models[mid].classes[i] for i in P.argmax(1)]
    return run, m1, m2, rows


# ------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛡️ NOVEL-IDS")
    st.caption("IDS-MTran re-evaluation · Team G1518")
    mode = st.selectbox("Decision model", list(MODES), format_func=MODES.get)
    st.divider()
    st.markdown(f"**Models loaded:** {len(eng.models)} / {len(eng.registry['models'])}")
    st.markdown(f"**Device:** `{DEVICE}` · `{PRECISION}`")
    bad = [m.id for m in eng.models.values() if not m.sha_ok]
    st.markdown("**Checkpoint hashes:** " + ("✅ all match" if not bad else f"⚠️ mismatch: {', '.join(bad)}"))
    if eng.errors:
        st.error("\n".join(f"{k}: {v}" for k, v in eng.errors.items()))
    st.divider()
    st.caption("Inputs are raw NSL-KDD (41 fields) or UNSW-NB15 (47 fields) records. "
               "The sample files are validation rows; sealed test rows are never shown.")

st.title("Network intrusion detection with IDS-MTran")
tab_an, tab_row, tab_fam, tab_res, tab_arch = st.tabs(
    ["📊 Analyze traffic", "🔎 Inspect one flow", "🧬 Attack families", "📈 Results", "🏗️ Architecture"])

# ------------------------------------------------------------------------------------------- analyze
with tab_an:
    meta = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))["files"]
    c1, c2 = st.columns([1, 1])
    with c1:
        src_kind = st.radio("Input", ["Sample file", "Upload CSV", "Paste rows"], horizontal=True)
    text, name = None, None
    if src_kind == "Sample file":
        pick = st.selectbox("Validation sample", meta, format_func=lambda f: f"{f['title']} ({f['rows']:,} rows)")
        st.caption(pick["description"])
        if st.button("Analyze sample", type="primary"):
            text, name = (SAMPLES / pick["name"]).read_text(encoding="utf-8"), pick["name"]
    elif src_kind == "Upload CSV":
        up = st.file_uploader("Raw NSL-KDD or UNSW-NB15 records", type=["csv", "txt"])
        if up is not None and st.button("Analyze file", type="primary"):
            text, name = up.getvalue().decode("utf-8", errors="replace"), up.name
    else:
        pasted = st.text_area("One record per line", height=140)
        if pasted.strip() and st.button("Analyze rows", type="primary"):
            text, name = pasted, "pasted rows"
    if text is not None:
        try:
            with st.spinner("Running every applicable model…"):
                st.session_state["an"] = (name, mode, *analyze(text, mode))
        except (ParseError, ValueError) as e:
            st.error(str(e))
    if "an" in st.session_state:
        name, used_mode, run, m1, m2, rows = st.session_state["an"]
        n, n_att = len(rows), int((rows.verdict == "attack").sum())
        st.subheader(f"{name} · {SOURCE_NAME[run['source']]}")
        k = st.columns(4)
        k[0].metric("Rows analysed", f"{n:,}")
        k[1].metric("Flagged as attack", f"{n_att:,}", f"{n_att / n:.1%}", delta_color="off")
        k[2].metric("Throughput", f"{n / max(run['seconds'], 1e-9):,.0f} rows/s")
        lab = rows.label.notna()
        if lab.any():
            acc = ((rows.verdict == "attack") == (rows.label != "Normal"))[lab].mean()
            k[3].metric("Task 1 accuracy vs labels", f"{acc:.1%}")
        st.caption(f"Verdict from **{m1.entry['name']}**, family from **{m2.entry['name']}** ({MODES[used_mode]}).")
        a, b = st.columns(2)
        with a:
            st.markdown("**Attack families (final verdict)**")
            fc = rows.family.value_counts().reindex(m2.classes, fill_value=0)
            st.bar_chart(fc, horizontal=True, height=260, color="#2e5e9e")
        with b:
            if lab.any():
                st.markdown("**Family confusion (true × predicted)**")
                ct = pd.crosstab(rows.label[lab], rows.family[lab]).reindex(index=m2.classes, columns=m2.classes, fill_value=0)
                st.dataframe(ct.style.background_gradient(cmap="Blues"), use_container_width=True)
        st.markdown("**Every model's answer**")
        per = []
        for mid in run["probs"]:
            m = eng.models[mid]
            r = {"model": m.entry["name"], "task": m.task, "role": m.entry["role"]}
            vc = rows[mid].value_counts()
            r.update({c: int(vc.get(c, 0)) for c in m.classes})
            per.append(r)
        st.dataframe(pd.DataFrame(per).fillna(""), use_container_width=True, hide_index=True)
        st.markdown("**Rows**")
        st.dataframe(rows, use_container_width=True, height=300)
        st.download_button("Download results (CSV)", rows.to_csv(index=False), "ids_mtran_results.csv", "text/csv")

# ------------------------------------------------------------------------------------------- one flow
with tab_row:
    c1, c2 = st.columns([1, 1])
    with c1:
        ds = st.selectbox("Take a random validation row from", ["nsl", "unsw"], format_func=SOURCE_NAME.get)
    with c2:
        famsel = st.selectbox("of family", ["any"] + eng.pre.classes)
    if st.button("🎲 Random row"):
        lines = [l for l in (SAMPLES / f"{ds}_validation_sample.csv").read_text(encoding="utf-8").splitlines() if l.strip()]
        if famsel != "any":
            labs = eng.pre.read("\n".join(lines))[2]
            lines = [l for l, v in zip(lines, labs) if v is not None and eng.pre.classes[v] == famsel]
        if lines:
            st.session_state["row_text"] = lines[np.random.randint(len(lines))]
        else:
            st.warning(f"No {famsel} rows in the {SOURCE_NAME[ds]} sample.")
    row_text = st.text_area("Record", key="row_text", height=90)
    if row_text.strip():
        try:
            run = eng.run(row_text.strip().splitlines()[0])
            if run["n_ok"] != 1:
                raise ValueError("; ".join(t for _, t in run["row_notes"]) or "row could not be read")
            m1, m2 = primary(run["source"], mode)
            p = float(run["probs"][m1.id][0, 1])
            P2 = run["probs"][m2.id][0]
            famname = m2.classes[int(P2[1:].argmax()) + 1] if p >= 0.5 else "Normal"
            lab = run["labels"][0]
            cls = "v-attack" if p >= 0.5 else "v-normal"
            st.markdown(f"<div class='verdict {cls}'>{'⚠️ ATTACK' if p >= 0.5 else '✅ NORMAL'} · {famname}"
                        f"<span style='font-weight:400;font-size:1rem'> &nbsp; P(attack) = {p:.3f}"
                        f"{'' if lab is None else ' · true label: ' + eng.pre.classes[lab]}</span></div>",
                        unsafe_allow_html=True)
            st.write("")
            cols = st.columns(len(run["probs"]))
            for col, (mid, P) in zip(cols, run["probs"].items()):
                m = eng.models[mid]
                with col:
                    st.markdown(f"**{m.entry['name']}**")
                    st.bar_chart(pd.Series(P[0], index=m.classes), height=180, color="#1f8a8a")
            m_exp = st.selectbox("Explain which model?", list(run["probs"]), format_func=lambda i: eng.models[i].entry["name"])
            ex = eng.explain(eng.models[m_exp], run["inputs"])
            st.caption(f"Occlusion: change in log-odds of **{ex['target']}** when each feature group is zeroed.")
            st.bar_chart(pd.DataFrame(ex["items"]).set_index("feature")["delta"], horizontal=True, height=300, color="#c97b1a")
            with st.expander("The 12 shared M3 features"):
                st.dataframe(pd.DataFrame({"feature": M3_FEATURES, "raw": run["raw12"][0], "scaled": run["inputs"]["M3"][0],
                                           "available": run["inputs"]["M3_mask"][0].astype(bool)}), hide_index=True)
        except (ParseError, ValueError) as e:
            st.error(str(e))

# ------------------------------------------------------------------------------------------- families
with tab_fam:
    for k, fam in enumerate(eng.pre.classes):
        with st.expander(f"**{fam}**", expanded=k < 2):
            st.write(FAMILY_INFO.get(fam, ""))
            names = {"NSL-KDD": sorted(n for n, v in eng.pre.nsl_map.items() if v == k),
                     "UNSW-NB15": sorted({n for n, v in eng.pre.unsw_map.items() if v == k and n})}
            for d, ns in names.items():
                if ns:
                    st.markdown(f"*{d} attacks:* " + ", ".join(f"`{n}`" for n in ns))
            recs = []
            for m in eng.models.values():
                pc = ((m.sealed or {}).get("test_metrics") or {}).get("per_class", {}).get(fam) if m.task == 2 else None
                if pc and pc.get("support"):
                    recs.append({"model": m.entry["name"], "support": pc["support"], "precision": pc["precision"],
                                 "recall": pc["recall"], "F1": pc["f1"]})
            if recs:
                st.dataframe(pd.DataFrame(recs).round(3), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------- results
with tab_res:
    st.markdown("Sealed-test results, each evaluated **once** after model selection on validation data.")
    recs = []
    for m in eng.models.values():
        tm = (m.sealed or {}).get("test_metrics") or {}
        recs.append({"model": m.entry["name"], "task": m.task, "input": m.input, "role": m.entry["role"],
                     "epoch": m.epoch, "params": m.params, "accuracy": tm.get("accuracy"), "macro-F1": tm.get("macro_f1"),
                     "sha256 ok": "✅" if m.sha_ok else "⚠️"})
    st.dataframe(pd.DataFrame(recs).round(4), hide_index=True, use_container_width=True)
    pick = st.selectbox("Training curve", list(eng.models), format_func=lambda i: eng.models[i].entry["name"])
    ep = eng.models[pick].epochs
    if ep:
        df = pd.DataFrame(ep)
        if "type" in df:
            df = df[df["type"] == "epoch"]
        cols = [c for c in ("train_loss", "val_loss", "macro_f1", "accuracy") if c in df]
        if "epoch" in df and cols:
            st.line_chart(df.set_index("epoch")[cols].astype(float), height=280)
    pr = REPORTS / "parity_report.json"
    if pr.exists():
        with st.expander("Parity check (console vs training)"):
            st.json(json.loads(pr.read_text(encoding="utf-8")), expanded=False)

# ------------------------------------------------------------------------------------------- architecture
with tab_arch:
    st.markdown("""
**IDS-MTran as implemented** (`ids_mtran_binary_gj.py`, class `IDSMTranBinary`)

1. **Input grid**: M1 1×12×12 · M2 1×15×15 · M3 2×9×9 (features + mask)
2. **Multi-scale CNN** (32 channels, BatchNorm + ReLU): P1 1×1 conv · P2 3×3 dilation 2 · P3 3×3 dilation 2 ‖ 3×3 dilation 3 → 1×1 projection
3. **Patching with Pooling**: 2×2 average pool → upsample → residual; P1 detail added into P2 and P3
4. **Tokens**: side² tokens, Linear 32 → 64, fixed sinusoidal positional encoding
5. **Three Transformer encoders**: 2 layers · 4 heads · FF 256 · dropout 0.2
6. **Cross Feature Enrichment**: concat 3×64 → Linear → LayerNorm + ReLU, plus the mean of the three branches
7. **Head**: mean-pool tokens → Linear → Task 1 (Normal / Attack) or Task 2 (attack family)
""")
    fig = Path(__file__).resolve().parents[1] / "paper" / "figures" / "F1_pipeline.png"
    if fig.exists():
        st.image(str(fig), caption="End-to-end pipeline (paper Figure 1)")
