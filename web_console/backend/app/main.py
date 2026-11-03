from __future__ import annotations
import csv
import io
import json
import random
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db
from .config import MAX_BATCH_ROWS, RESULTS_DIR, REPORTS_DIR, SAMPLES_DIR, STATIC_DIR
from .engine import Engine, DEVICE, PRECISION
from .gate2d import ParseError, M3_FEATURES

app = FastAPI(title="IDS-MTran API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
db.init()
engine = Engine()
SOURCE_NAME = {"nsl": "NSL-KDD", "unsw": "UNSW-NB15"}
MODES = {"auto": "Auto (dataset specialist)", "nsl": "NSL-KDD specialist (M1)", "unsw": "UNSW-NB15 specialist (M2)",
         "pooled": "Pooled model (M3, both datasets)"}
FAMILY_INFO = {
    "Normal": "Legitimate traffic. Every model's first job is to leave it alone: false alarms are what make an IDS unusable.",
    "DoS/DDoS": "Denial of service: floods or malformed packets that exhaust a host or link (e.g. neptune SYN floods, smurf, teardrop).",
    "Recon": "Reconnaissance: scanning and probing to map hosts, ports and services before an attack (ipsweep, nmap, portsweep, satan).",
    "Exploits": "Attempts to gain access or privileges through a vulnerability, password guessing or a malicious payload "
                "(NSL-KDD R2L/U2R attacks; UNSW-NB15 Exploits, Shellcode and Worms).",
    "Backdoors": "Hidden remote access that bypasses authentication. UNSW-NB15 only, and very rare (about 0.1% of rows).",
    "Generic/Fuzzers": "UNSW-NB15 only: Generic attacks against block ciphers and Fuzzers that send random data to crash a service.",
}
FAMILY_NOTES = {
    "Backdoors": "Hard by construction: many Backdoor flows are byte-identical to DoS or Exploits flows with a different "
                 "label, so no model can separate them (paper, Table 3b). Expect low F1 for every model.",
    "Exploits": "On UNSW-NB15, Exploits and DoS share many identical inputs; the two are often confused.",
}


def choose_primary(src: str, mode: str):
    """Task 1 + Task 2 models that decide the verdict. 'auto' = the specialist for the detected dataset."""
    if mode not in MODES:
        raise HTTPException(422, f"unknown mode '{mode}'; use one of {', '.join(MODES)}")
    if mode in SOURCE_NAME and mode != src:
        raise HTTPException(422, f"You chose {SOURCE_NAME[mode]}, but these records are in {SOURCE_NAME[src]} format. "
                                 f"Pick {SOURCE_NAME[src]}, Auto or Pooled.")
    if mode == "pooled":
        return engine.models["task1_m3_b1"], engine.models["task2_m3"]
    spec = engine.for_source(src)
    return (next(m for m in spec if m.task == 1 and m.entry["role"] == "specialist"),
            next(m for m in spec if m.task == 2 and m.entry["role"] == "specialist"))


def _read_json(name):
    p = REPORTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---- scoring ------------------------------------------------------------------------------
def score_binary(y, pred):
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"rows": int(len(y)), "tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": (tp + tn) / max(len(y), 1),
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def score_multi(y, pred, classes):
    k = len(classes)
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, pred), 1)
    per, f1s = [], []
    for c in range(k):
        sup, tp = int(cm[c].sum()), int(cm[c, c])
        npred = int(cm[:, c].sum())
        p = tp / npred if npred else 0.0
        r = tp / sup if sup else None
        f1 = (2 * p * r / (p + r) if p + r else 0.0) if r is not None else None
        if sup:
            f1s.append(f1)
        per.append({"class": classes[c], "support": sup, "predicted": npred, "precision": p, "recall": r, "f1": f1})
    return {"rows": int(len(y)), "accuracy": float((y == pred).mean()) if len(y) else 0.0,
            "macro_f1": float(np.mean(f1s)) if f1s else None, "supported_classes": len(f1s),
            "per_class": per, "confusion_matrix": cm.tolist()}


def analyze_text(text: str, name: str, kind: str, mode: str = "auto"):
    if text.count("\n") > MAX_BATCH_ROWS + 1:
        raise HTTPException(413, f"more than {MAX_BATCH_ROWS:,} rows; split the file or set IDS_MAX_ROWS")
    try:
        run = engine.run(text)
    except ParseError as e:
        raise HTTPException(422, str(e))
    n = run["n_ok"]
    if n == 0:
        raise HTTPException(422, "no row could be transformed: " + "; ".join(t for _, t in run["row_notes"][:5]))
    src = run["source"]
    labels = run["labels"]
    has_lab = [v is not None for v in labels]
    lab_idx = np.array([i for i, h in enumerate(has_lab) if h])
    y6 = np.array([labels[i] for i in lab_idx], dtype=np.int64)
    per_model = []
    for mid, P in run["probs"].items():
        m = engine.models[mid]
        pred = P.argmax(1)
        rec = {"id": mid, "name": m.entry["name"], "task": m.task, "role": m.entry["role"], "classes": m.classes,
               "counts": [int((pred == c).sum()) for c in range(len(m.classes))]}
        if m.task == 1:
            rec["n_attack"] = int(pred.sum())
            if len(lab_idx):
                rec["label_check"] = score_binary((y6 > 0).astype(int), pred[lab_idx])
        elif len(lab_idx):
            rec["label_check"] = score_multi(y6, pred[lab_idx], m.classes)
        per_model.append(rec)
    spec1, spec2 = choose_primary(src, mode)
    pool1 = engine.models.get("task1_m3_b1")
    p_att = run["probs"][spec1.id][:, 1]
    attack = p_att >= 0.5                                   # argmax of the 2-class head, as evaluated
    P2 = run["probs"][spec2.id]
    fam = np.where(attack, P2[:, 1:].argmax(1) + 1, 0)      # family shown only for flows called attacks
    summary = {
        "source": src, "source_name": SOURCE_NAME[src], "n_rows": n, "n_input": run["n_input"],
        "n_attack": int(attack.sum()), "pct_attack": float(attack.mean() * 100),
        "family_counts": [{"class": c, "count": int((fam == i).sum())} for i, c in enumerate(spec2.classes)],
        "agreement_specialist_vs_pooled": (float((run["probs"][pool1.id].argmax(1) == attack).mean())
                                           if pool1 and pool1.id in run["probs"] else None),
        "labelled_rows": int(len(lab_idx)), "seconds": round(run["seconds"], 3),
        "rows_per_s": round(n / run["seconds"]) if run["seconds"] > 0 else None, "device": str(DEVICE),
        "precision": PRECISION,
        "notes": run["notes"] + [f"row {run['line_no'][i] if i < len(run['line_no']) else i + 1}: {t}"
                                 for i, t in run["row_notes"][:20]],
        "primary": {"task1": spec1.id, "task2": spec2.id}, "models": per_model,
        "mode": mode, "mode_name": MODES[mode], "primary_names": [spec1.entry["name"], spec2.entry["name"]],
    }
    preview, out_rows = [], []
    order = [mid for mid in run["probs"]]
    for i in range(n):
        lab = labels[i]
        rec = {"line": run["line_no"][i], "label": None if lab is None else engine.pre.classes[lab],
               "verdict": "attack" if attack[i] else "normal", "p_attack": round(float(p_att[i]), 5),
               "family": spec2.classes[fam[i]], "family_p": round(float(P2[i, fam[i]]), 5)}
        for mid in order:
            m = engine.models[mid]
            P = run["probs"][mid]
            rec[mid] = m.classes[int(P[i].argmax())]
            rec[mid + "_p"] = round(float(P[i].max()), 5)
        rec["raw"] = ",".join(run["tokens"][i])             # kept so filtered rows can be inspected later
        out_rows.append(rec)
        if i < 200:
            preview.append(rec)
    sid = db.add(kind, name, f"{spec1.id}+{spec2.id}", n, int(attack.sum()), False, summary, preview)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
    (RESULTS_DIR / f"{sid}.csv").write_text(buf.getvalue(), encoding="utf-8")
    return {"id": sid, "name": name, "summary": summary, "preview": preview}


# ---- routes -------------------------------------------------------------------------------
class RowIn(BaseModel):
    text: str
    explain: bool = True
    mode: str = "auto"


@app.get("/api/health")
def health():
    return {"status": "ok", "device": str(DEVICE), "precision": PRECISION, "loaded": list(engine.models), "errors": engine.errors}


@app.get("/api/models")
def models():
    return {"device": str(DEVICE), "precision": PRECISION, "models": [m.summary() for m in engine.models.values()],
            "errors": engine.errors, "parity": _read_json("parity_report.json"),
            "m3_features": M3_FEATURES, "classes": engine.pre.classes}


@app.get("/api/results")
def results():
    return {"models": [m.summary() for m in engine.models.values()],
            "audits": {"conflicts": _read_json("task2_conflict_ceiling_audit.json"),
                       "labels": _read_json("task2_label_audit.json"),
                       "cpu_tests": _read_json("task2_cpu_tests.json")},
            "parity": _read_json("parity_report.json"),
            "report_available": (REPORTS_DIR / "ids_mtran_full_report.html").exists()}


@app.post("/api/analyze")
async def analyze(file: UploadFile | None = File(None), text: str | None = Form(None), mode: str = Form("auto")):
    if file is not None:
        raw = await file.read()
        body, name = raw.decode("utf-8", errors="replace"), file.filename or "upload.csv"
    elif text:
        body, name = text, "pasted rows"
    else:
        raise HTTPException(422, "send a CSV file or pasted rows")
    return analyze_text(body, name, "batch", mode)


@app.get("/api/modes")
def modes():
    return [{"id": k, "name": v} for k, v in MODES.items()]


@app.get("/api/attacks")
def attacks():
    """Attack-family catalog: what each family is, which raw attack names map to it, where it occurs, how many
    labelled sample rows exist, and each Task 2 model's sealed-test precision / recall / F1 for it."""
    meta = SAMPLES_DIR / "samples.json"
    files = json.loads(meta.read_text(encoding="utf-8"))["files"] if meta.exists() else []
    sample_counts = {f["name"].split("_")[0]: f["class_counts"] for f in files if f["name"].endswith("_validation_sample.csv")}
    out = []
    for k, fam in enumerate(engine.pre.classes):
        names = {"nsl": sorted(n for n, v in engine.pre.nsl_map.items() if v == k),
                 "unsw": sorted({n for n, v in engine.pre.unsw_map.items() if v == k and n})}
        per_model = []
        for m in engine.models.values():
            if m.task != 2 or fam not in m.classes:
                continue
            pc = ((m.sealed or {}).get("test_metrics") or {}).get("per_class", {}).get(fam)
            if pc and pc.get("support"):
                per_model.append({"id": m.id, "name": m.entry["name"], "input": m.input, "support": pc["support"],
                                  "precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"]})
        out.append({"family": fam, "index": k, "description": FAMILY_INFO.get(fam, ""), "note": FAMILY_NOTES.get(fam),
                    "attack_names": names, "datasets": [s for s in ("nsl", "unsw") if names[s] or (fam == "Normal")],
                    "samples": {s: c.get(fam, 0) for s, c in sample_counts.items()}, "models": per_model})
    return {"families": out, "modes": modes()}


@app.post("/api/analyze/row")
def analyze_row(body: RowIn):
    line = next((l for l in body.text.splitlines() if l.strip()), "")
    try:
        run = engine.run(line)
    except ParseError as e:
        raise HTTPException(422, str(e))
    if run["n_ok"] != 1:
        raise HTTPException(422, "; ".join(n for _, n in run["row_notes"]) or "row could not be read")
    src = run["source"]
    lab = run["labels"][0]
    out = []
    for mid, P in run["probs"].items():
        m = engine.models[mid]
        rec = {"id": mid, "name": m.entry["name"], "task": m.task, "role": m.entry["role"],
               "probabilities": [{"class": c, "p": float(p)} for c, p in zip(m.classes, P[0])],
               "prediction": m.classes[int(P[0].argmax())]}
        if body.explain:
            rec["explanation"] = engine.explain(m, run["inputs"])
        out.append(rec)
    m3 = {"features": [{"name": n, "raw": float(r), "scaled": float(s), "available": bool(a)}
                       for n, r, s, a in zip(M3_FEATURES, run["raw12"][0], run["inputs"]["M3"][0],
                                             run["inputs"]["M3_mask"][0])]}
    p1, p2 = choose_primary(src, body.mode)
    spec1 = next(r for r in out if r["id"] == p1.id)
    spec2 = next(r for r in out if r["id"] == p2.id)
    p_att = spec1["probabilities"][1]["p"]
    fam_p = spec2["probabilities"]
    fam = max(fam_p[1:], key=lambda r: r["p"]) if p_att >= 0.5 else fam_p[0]
    res = {"source": src, "source_name": SOURCE_NAME[src], "label": None if lab is None else engine.pre.classes[lab],
           "verdict": "attack" if p_att >= 0.5 else "normal", "p_attack": p_att, "family": fam["class"],
           "family_p": fam["p"], "models": out, "m3": m3, "notes": run["notes"] + [n for _, n in run["row_notes"]],
           "seconds": run["seconds"], "mode": body.mode, "mode_name": MODES[body.mode],
           "primary": {"task1": p1.id, "task2": p2.id}}
    db.add("row", "single row", f"{spec1['id']}+{spec2['id']}", 1, int(p_att >= 0.5), False,
           {"source": src, "verdict": res["verdict"], "family": res["family"], "p_attack": p_att, "label": res["label"]},
           {"raw": line[:2000]})
    return res


@app.get("/api/samples")
def samples():
    meta = SAMPLES_DIR / "samples.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {"files": []}


@app.get("/api/samples/{name}")
def sample_file(name: str):
    p = SAMPLES_DIR / name
    if p.parent != SAMPLES_DIR or not p.is_file() or p.suffix != ".csv":
        raise HTTPException(404, "sample not found")
    return FileResponse(p, media_type="text/csv", filename=name)


@app.get("/api/sample-row")
def sample_row(source: str = "nsl", family: str | None = None):
    p = SAMPLES_DIR / f"{source}_validation_sample.csv"
    if not p.exists():
        raise HTTPException(404, "no sample file for this source")
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if family:
        run = engine.pre.read("\n".join(lines))
        idx = [i for i, v in enumerate(run[2]) if v is not None and engine.pre.classes[v] == family]
        if not idx:
            raise HTTPException(404, f"no {family} rows in the {source} sample")
        lines = [lines[i] for i in idx]
    return {"text": random.choice(lines)}


@app.post("/api/analyze/sample/{name}")
def analyze_sample(name: str, mode: str = "auto"):
    p = SAMPLES_DIR / name
    if p.parent != SAMPLES_DIR or not p.is_file():
        raise HTTPException(404, "sample not found")
    return analyze_text(p.read_text(encoding="utf-8"), name, "batch", mode)


@app.get("/api/history")
def history():
    return db.list_scans()


@app.get("/api/history/{sid}")
def history_item(sid: int):
    s = db.get_scan(sid)
    if not s:
        raise HTTPException(404, "scan not found")
    return s


@app.get("/api/history/{sid}/rows")
def history_rows(sid: int, family: str | None = None, offset: int = 0, limit: int = 200):
    """Rows of one batch scan, optionally only those whose final verdict is a given family ('Normal' = not flagged)."""
    p = RESULTS_DIR / f"{sid}.csv"
    if not p.exists():
        raise HTTPException(404, "no results file for this scan")
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    verdict_of = lambda r: r["family"] if r["verdict"] == "attack" else "Normal"
    counts = {}
    for r in rows:
        counts[verdict_of(r)] = counts.get(verdict_of(r), 0) + 1
    sel = rows if not family else [r for r in rows if verdict_of(r) == family]
    limit = max(1, min(limit, 1000))
    page = sel[offset:offset + limit]
    for r in page:
        for k in ("line",):
            r[k] = int(r[k])
        for k in [k for k in r if k == "p_attack" or k.endswith("_p")]:
            r[k] = float(r[k])
        r["label"] = r["label"] or None
    return {"total": len(rows), "matching": len(sel), "counts": counts, "offset": offset, "rows": page,
            "has_raw": bool(rows) and "raw" in rows[0]}


@app.get("/api/history/{sid}/download")
def history_download(sid: int):
    p = RESULTS_DIR / f"{sid}.csv"
    if not p.exists():
        raise HTTPException(404, "no results file for this scan (single-row scans are not exported)")
    return FileResponse(p, media_type="text/csv", filename=f"ids_mtran_scan_{sid}.csv")


@app.delete("/api/history")
def history_clear():
    db.delete_all()
    for f in RESULTS_DIR.glob("*.csv"):
        f.unlink()
    return {"ok": True}


@app.get("/report")
def full_report():
    p = REPORTS_DIR / "ids_mtran_full_report.html"
    if not p.exists():
        raise HTTPException(404, "report not generated yet")
    return FileResponse(p, media_type="text/html")


# ---- serve built frontend ------------------------------------------------------------------
if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = STATIC_DIR / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(STATIC_DIR / "index.html")
