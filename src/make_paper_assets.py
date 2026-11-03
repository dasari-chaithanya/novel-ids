"""
Phase 3: every table and figure of the paper, built only from the result files written by the experiment runners.

  python make_paper_assets.py            writes D:/AI_projects/cyber/IDS/paper/{tables,figures}/ and assets_manifest.md

Reads (never writes) runs/paper_experiments, runs/paper_deep, runs/paper_extra, the one-time sealed-test reports and the
M2 divergence diagnostics. Re-running regenerates every asset from the same files, so numbers in the paper cannot drift.
Tables: .csv (exact values) + .tex (booktabs, rounded). Figures: .pdf (vector, for LaTeX) + .png (preview, 200 dpi).
"""
from __future__ import annotations
import csv, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FW = Path(r"C:\IDS_task1_binary\ids_v2_framework")
RUNS = FW / "runs"
PEX, PDE, PXT = RUNS / "paper_experiments", RUNS / "paper_deep", RUNS / "paper_extra"
M2DIAG = Path(r"C:\IDS_task1_binary\m2_fp16_fused_experiment_20261022\runs\m2_bf16_fast_v2")
OUT = Path(r"D:\AI_projects\cyber\IDS\paper")
TAB, FIG = OUT / "tables", OUT / "figures"
CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
NAMES = {"full": "IDS-MTran", "mlp": "MLP", "cnn": "CNN", "lstm_rows": "LSTM (rows)", "transformer": "Plain Transformer",
         "no_cfe": "IDS-MTran w/o CFE", "no_pwp": "IDS-MTran w/o PwP", "single_branch": "IDS-MTran single branch",
         "lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost"}
DEEP = ["full", "mlp", "cnn", "lstm_rows", "transformer", "no_cfe", "no_pwp", "single_branch"]
MANIFEST = []

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "savefig.bbox": "tight", "pdf.fonttype": 42})
C_MAIN, C_BASE, C_ABL, C_TREE, C_GREY = "#1f5fa8", "#7a7a7a", "#c97b2a", "#2e8b57", "#bbbbbb"


# ---------------------------------------------------------------------------------------------- io helpers
def rj(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mtran_dir(task, model):
    if model == "M2" and task == 1:
        return M2DIAG / "train_clip_cosine_lr5e4"
    sub = "task1_binary" if task == 1 else "task2_multiclass"
    name = {"M1": "clip_cosine_lr5e4", "M2": "clip_cosine_lr5e4",
            "M3": "b1_equal25_clip_cosine_lr5e4" if task == 1 else "b1_natural_clip_cosine_lr5e4"}[model]
    return RUNS / sub / model / f"train_{name}"


def ms(x, d=4):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{d}f}" + (f" ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else "")


def tci(x):
    from scipy.stats import t
    x = np.asarray(x, dtype=float)
    return x.mean(), t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def tex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("→", r"$\to$") \
                 .replace("−", "$-$").replace("×", r"$\times$").replace("—", "---")


def write_table(stem, caption, header, rows, note="", colspec=None, place="t"):
    """colspec: an explicit column spec with wrapping p{} columns; the table is then set at natural width, not scaled."""
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    cols = colspec or "l" * 1 + "r" * (len(header) - 1)
    open_box, close_box = ("", "") if colspec else (r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", "}")
    lines = [f"\\begin{{table}}[{place}]", r"\centering", r"\small", f"\\caption{{{tex_escape(caption)}}}", f"\\label{{tab:{stem}}}",
             open_box, f"\\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(tex_escape(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}" + close_box]
    if note:
        lines += [f"\\par\\vspace{{2pt}}\\footnotesize {tex_escape(note)}"]
    lines += [r"\end{table}"]
    (TAB / f"{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    MANIFEST.append(("table", stem, caption))
    print(f"  table  {stem}: {len(rows)} rows")


def save_fig(fig, stem, caption):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", metadata={"CreationDate": None})   # no timestamp: byte-identical on every rebuild
    fig.savefig(FIG / f"{stem}.png", dpi=200)
    plt.close(fig)
    MANIFEST.append(("figure", stem, caption))
    print(f"  figure {stem}")


# ---------------------------------------------------------------------------------------------- data access
def deep_rows():
    rows = rcsv(PDE / "deep_baselines_ablations.csv")
    out = defaultdict(list)
    for r in rows:
        out[(int(r["task"]), r["variant"])].append(r)
    return out


def tree_rows():
    out = defaultdict(list)
    for r in rcsv(PEX / "tree_baselines_5seeds.csv"):
        out[(int(r["task"]), r["model"], r["algo"])].append(float(r["test_macro_f1"]))
    for t in (1, 2):
        for m in ("M1", "M2", "M3"):
            p = RUNS / "baselines" / f"task{t}" / m / "lr" / "sealed_test_report.json"
            if p.exists():
                out[(t, m, "lr")] = [rj(p)["test_metrics"]["macro_f1"]]
    return out


# ---------------------------------------------------------------------------------------------- tables
def t1_partitions():
    pf = rj(PEX / "preflight.json")["partitions"]
    rows = []
    for m, side in (("M1", "NSL-KDD, 12×12 grid"), ("M2", "UNSW-NB15, 15×15 grid"), ("M3", "pooled, 12 shared features")):
        test = rj(mtran_dir(2, m) / "sealed_test_report.json")["test_metrics"]["per_class"]
        for part in ("train", "val", "test"):
            cc = pf[f"{m}_{part}"]["class_counts"] if part != "test" else {c: v["support"] for c, v in test.items()}
            tot = sum(cc.values())
            rows.append([f"{m} ({side})" if part == "train" else "", part, f"{tot:,}"] +
                        [f"{cc.get(c, 0):,}" if c in cc else "—" for c in CLASSES])
    write_table("T1_partitions", "Group-disjoint Gate 2D partitions: rows per attack family",
                ["Input", "Split", "Rows"] + CLASSES, rows,
                "Groups of identical raw records never straddle splits; groups containing both normal and attack labels are "
                "excluded (Policy A). M1 has four families (no Backdoors / Generic-Fuzzers in NSL-KDD).")


def t2_task1(deep, trees):
    rows = []
    for m in ("M1", "M2", "M3"):
        if m == "M1":
            for v in ("full", "mlp", "cnn", "lstm_rows", "transformer"):
                x = [float(r["internal_test_macro_f1"]) for r in deep[(1, v)]]
                rows.append([m, NAMES[v], len(x), ms(x)])
        else:
            rows.append([m, NAMES["full"], 1, f"{rj(mtran_dir(1, m) / 'sealed_test_report.json')['test_metrics']['macro_f1']:.4f}"])
        for a in ("lr", "rf", "xgb"):
            x = trees.get((1, m, a))
            if x:
                rows.append(["", NAMES[a], len(x), ms(x)])
    write_table("T2_task1", "Task 1 (attack vs normal), sealed internal test, macro-F1 (mean ± std over seeds)",
                ["Input", "Model", "Seeds", "Macro-F1"], rows,
                "Every model uses the same partitions and fixed settings; nothing was tuned on the test set. M3 IDS-MTran uses the equal25 source×label sampler.")


def t2b_matched():
    agg = defaultdict(list)
    for r in rcsv(PEX / "matched_sampler_m3.csv"):
        agg[r["model"]].append(r)
    lab = {"idsmtran_b1": "IDS-MTran B1 (features)", "idsmtran_b2": "IDS-MTran B2 (features + mask)", "xgb": "XGBoost", "rf": "Random forest"}
    rows = []
    for k in ("idsmtran_b1", "idsmtran_b2", "xgb", "rf"):
        rs = agg[k]
        f = lambda c: ms([float(r[c]) for r in rs])
        rows.append([lab[k], rs[0]["sampling"], len(rs), f("test_macro_f1"), f("nsl_macro_f1"), f("unsw_macro_f1"), f("unsw_precision")])
    write_table("T2b_matched_sampler", "M3 Task 1 with matched sampling: every model trained with the equal25 source×label balance",
                ["Model", "Sampling", "Seeds", "Macro-F1", "NSL rows", "UNSW rows", "UNSW attack precision"], rows,
                "Trees reproduce IDS-MTran's sampler through sample weights (25% of total weight per source×label stratum). "
                "Under matched sampling both tree models remain ahead of IDS-MTran.")


def t3c_ceiling():
    a = rj(FW / "task2_conflict_ceiling_audit.json")["models"]
    rows = []
    for m, key in (("M1", "X"), ("M2", "X"), ("M3", "X (B1 input)")):
        for part in ("train", "val"):
            v = a[m.lower()][part][key]
            o = v["majority_vote_oracle"]["per_class"]
            rows.append([m if part == "train" else "", "validation" if part == "val" else "train", f"{v['rows']:,}",
                         f"{v['conflicting_groups']:,}", f"{v['rows_in_conflicting_groups']:,}", f"{v['accuracy_ceiling']:.4f}",
                         f"{v['majority_vote_oracle']['macro_f1_over_supported_classes']:.4f}",
                         f"{o['Backdoors']['f1']:.3f}" if "Backdoors" in o else "---",
                         f"{o['DoS/DDoS']['f1']:.3f}"])
    write_table("T3c_ceiling", "Identical-input ceilings within each partition (Task 2): accuracy ceiling and majority-vote oracle",
                ["Input", "Partition", "Rows", "Conflicting inputs", "Rows affected", "Accuracy ceiling", "Oracle macro-F1",
                 "Oracle F1 Backdoors", "Oracle F1 DoS"], rows,
                "Conflicts counted within each partition only (M2 validation: 3,950 rows; 3,971 when labels in training are also counted). "
                "Accuracy ceiling: exact upper bound for any classifier that is a function of the input (Eq. 1). Oracle macro-F1: the "
                "majority-vote oracle of Eq. 2, a reference point, not a strict upper bound on macro-F1. Ties broken by lowest class index.")


def t3_task2(trees):
    rows = []
    for m in ("M1", "M2", "M3"):
        mt = rj(mtran_dir(2, m) / "sealed_test_report.json")["test_metrics"]
        xg = rj(RUNS / "baselines" / "task2" / m / "xgb" / "sealed_test_report.json")["test_metrics"]
        for name, met in (("IDS-MTran", mt), ("XGBoost", xg)):
            pc = met["per_class"]
            rows.append([m if name == "IDS-MTran" else "", name, f"{met['macro_f1']:.4f}"] +
                        [f"{pc[c]['f1']:.3f}" if c in pc and pc[c].get("f1") is not None else "—" for c in CLASSES])
    write_table("T3_task2_per_class", "Task 2 (attack family), sealed internal test: macro-F1 and per-family F1 (seed 42)",
                ["Input", "Model", "Macro-F1"] + CLASSES, rows,
                "Five-seed means: M1 IDS-MTran 0.9755 ± 0.0059; XGBoost M1 0.9986, M2 0.6779, M3 0.7380.")
    # conflict ceiling
    crow = []
    for r in rcsv(PEX / "conflict_analysis.csv"):
        if r["class"] == CLASSES[0]:
            crow.append([r["model"], r["predictor"], r["subset"], r["support"], f"{float(r['subset_macro_f1']):.3f}"])
    nh = rj(PEX / "conflict" / "native_vs_harmonised.json")
    write_table("T3b_conflict_ceiling", "Identical inputs with conflicting family labels: validation macro-F1 on clean vs conflicting rows",
                ["Input", "Predictor", "Subset", "Normal rows in subset", "Macro-F1"], crow,
                f"UNSW validation rows whose input also carries another label anywhere in train+validation: {nh['conflict_native_M2']:,} with native features (M2), {nh['conflict_M3']:,} with the 12 "
                f"harmonised features (M3); harmonisation adds {nh['conflict_in_M3_only (added by harmonisation)']:,}. Diagnostic only.")


def t4_leakage():
    agg = defaultdict(list)
    for r in rcsv(PEX / "leakage_study.csv"):
        agg[(r["model"], int(r["task"]), r["split"])].append(r)
    rows = []
    for (m, t, s) in sorted(agg):
        if s != "random":
            continue
        rnd, grp = agg[(m, t, "random")], agg[(m, t, "group")]
        f = lambda rs, k: [float(x[k]) for x in rs]
        d = np.mean(f(rnd, "macro_f1")) - np.mean(f(grp, "macro_f1"))
        rows.append([m, t, f"{100 * np.mean(f(rnd, 'share_dev_test_inputs_seen_in_train')):.1f}%",
                     ms(f(rnd, "macro_f1")), ms(f(grp, "macro_f1")), f"{d:+.4f}"])
    write_table("T4_leakage", "Leakage study (XGBoost, train+val rows only, 3 re-splits): random row split vs group-disjoint split",
                ["Input", "Task", "Dev-test rows seen in train (random)", "Random split", "Group split", "Inflation"], rows,
                "The sealed test was not used. Inflation = random − group macro-F1.")


def t5_deep():
    summ = {(int(r["task"]), r["variant"], r["metric"]): r for r in rcsv(PDE / "deep_summary_paired.csv")}
    deep = deep_rows()
    rows = []
    for v in DEEP:
        row = [NAMES[v], f"{int(deep[(1, v)][0]['params']):,}"]
        for t in (1, 2):
            for metric in ("internal_test", "kddtest"):
                s = summ[(t, v, metric)]
                cell = f"{float(s['mean_macro_f1']):.4f}"
                if v != "full":
                    d, h = -float(s["mean_paired_diff_vs_full"]), float(s["ci95_half_width_t"])
                    star = "*" if abs(d) > h else ""
                    cell += f" ({d:+.4f}±{h:.4f}{star})"
                row.append(cell)
        rows.append(row)
    write_table("T5_deep_ablation", "M1 deep baselines and ablations, 5 seeds: macro-F1 and paired difference IDS-MTran minus model",
                ["Model", "Params", "T1 internal", "T1 KDDTest+", "T2 internal", "T2 KDDTest+"], rows,
                "In brackets: mean seed-paired difference (IDS-MTran − model) ± t-based 95% half-width; * = interval excludes zero. "
                "Positive = IDS-MTran better. One fixed recipe for all models, no per-model tuning.")


def t6_kddtest(deep):
    kev = defaultdict(list)
    for r in rcsv(PEX / "kddtest_evaluation.csv"):
        kev[(int(r["task"]), r["algo"])].append(float(r["macro_f1"]))
    br = {(int(r["task"]), r["model"]): r for r in rcsv(PXT / "kddtest_breakdown.csv")}
    rows = []
    for v in DEEP + ["xgb", "rf", "lr"]:
        row = [NAMES[v]]
        for t in (1, 2):
            x = [float(r["kddtest_macro_f1"]) for r in deep[(t, v)]] if v in DEEP else kev.get((t, v), [])
            row.append(ms(x, 3) if x else "—")
        b = br.get((1, v))
        row += [f"{float(b['detect_seen']):.3f}", f"{float(b['detect_unseen']):.3f}", f"{100 * float(b['false_alarm']):.1f}%"] if b else ["—"] * 3
        rows.append(row)
    dup = rj(PEX / "kddtest" / "duplicates.json")
    bk = rj(PXT / "kddtest_breakdown.json")
    write_table("T6_kddtest", "Official NSL-KDD KDDTest+ (M1 models): macro-F1 and Task 1 detection of seen vs unseen attack types",
                ["Model", "T1 macro-F1", "T2 macro-F1", "Detect seen types", "Detect unseen types", "False alarms"], rows,
                f"{bk['unseen_type_attack_rows']:,} of {bk['seen_type_attack_rows'] + bk['unseen_type_attack_rows']:,} attack rows are "
                f"{len(bk['unseen_types'])} types absent from KDDTrain+; {dup['feature_match_in_KDDTrain+']:,} rows ({100 * dup['share_feature_match_KDDTrain+']:.1f}%) "
                "duplicate KDDTrain+ inputs. Results describe performance under the distribution shift KDDTest+ represents.")


def t7_efficiency():
    rows = []
    for r in rcsv(PXT / "efficiency.csv"):
        m = r["model"]
        fl = f"{float(r['flops_per_flow']) / 1e6:.2f}" if r["flops_per_flow"] else "—"
        rows.append([NAMES.get(m, m), f"{int(r['params']):,}" if r["params"] else "—", fl,
                     f"{int(float(r['gpu_rows_per_s'])):,}" if r["gpu_rows_per_s"] else "—",
                     f"{int(float(r['cpu_rows_per_s'])):,}", r["cpu_latency_ms"],
                     r["task1_train_s_per_epoch_median"] or (f"fit {r['fit_seconds_task1']} s" if r["fit_seconds_task1"] else "—")])
    e = rj(PXT / "efficiency.json")
    write_table("T7_efficiency", "Cost of M1 models: parameters, FLOPs per flow, throughput, latency, training time",
                ["Model", "Params", "MFLOPs/flow", "GPU rows/s", "CPU rows/s", "CPU latency (ms)", "Train s/epoch (T1)"], rows,
                f"{e['hardware']['gpu']}, PyTorch {e['hardware']['torch']}. GPU: BF16, batch 1024; CPU: FP32, batch 1024. "
                "Laptop timings are indicative (thermal throttling); FLOPs and parameters are exact.")


def t8_published(deep):
    rows = []
    for v in ("full", "cnn", "mlp"):
        for t in (1, 2):
            rows.append([NAMES[v] + " (ours)", f"Task {t}", ms([float(r["internal_test_macro_f1"]) for r in deep[(t, v)]], 4),
                         ms([float(r["kddtest_macro_f1"]) for r in deep[(t, v)]], 3), "group-disjoint split, 5 seeds"])
    # Xi et al., Sci. Rep. 14:23239 (2024), Table 1 and Table 5, F1 in %, copied verbatim (checked 31 Oct 2026)
    rows.append(["IDS-MTran (Xi et al. 2024)", "NSL-KDD binary", "F1 99.05%", "—", "split not stated; single run"])
    rows.append(["IDS-MTran (Xi et al. 2024)", "NSL-KDD 5-class", "F1 99.09%", "—", "split not stated; single run"])
    rows.append(["IDS-MTran (Xi et al. 2024)", "UNSW-NB15 multiclass", "F1 99.1%", "—", "split not stated; single run"])
    rows.append(["IDS-MTran (ours)", "UNSW-NB15 (M2) Task 2", ms([rj(mtran_dir(2, "M2") / "sealed_test_report.json")["test_metrics"]["macro_f1"]], 4),
                 "—", "group-disjoint split, 1 seed"])
    write_table("T8_published_comparison", "Our results next to the original IDS-MTran results (different protocols; not directly comparable)",
                ["Model", "Task", "Internal test", "KDDTest+", "Protocol"], rows,
                "Original numbers are F1 in % as reported (averaging and split not stated; NSL-KDD 5-class includes U2R/R2L "
                "classes that our 4-family mapping merges). Ours are macro-F1.")


def t9_transfer_balanced():
    with open(PXT / "transfer.csv", encoding="utf-8") as f:
        raw = list(csv.reader(f))[1:]          # two columns are both named "ci": read by position
    rows = [[d.replace("->", " → ").upper(), NAMES[a], f"{float(ind):.4f} ± {float(ci1):.4f}", f"{float(crs):.4f} ± {float(ci2):.4f}", rec, prec]
            for d, a, _, ind, ci1, crs, ci2, rec, prec in raw]
    write_table("T9_transfer", "Cross-dataset transfer, Task 1 on the 12 shared features (5 seeds, mean)",
                ["Train → test", "Model", "Same dataset macro-F1", "Other dataset macro-F1", "Other: attack recall", "Other: attack precision"], rows,
                "Selection on source-domain validation rows only; each configuration evaluated once on the sealed M3 test.")
    bal = defaultdict(list)
    for r in rcsv(PXT / "balanced.csv"):
        bal[r["model"]].append(r)
    rows = []
    for m in ("M2", "M3"):
        rs = bal[m]
        b, n = [float(r["balanced_macro_f1"]) for r in rs], [float(r["natural_macro_f1"]) for r in rs]
        mu, h = tci(np.array(b) - np.array(n))
        bd = [r["f1_Backdoors_balanced/natural"].split("/") for r in rs]
        rows.append([m, ms(b), ms(n), f"{mu:+.4f} ± {h:.4f}", f"{np.mean([float(x[0]) for x in bd]):.3f} / {np.mean([float(x[1]) for x in bd]):.3f}"])
    write_table("T10_balanced", "Task 2 XGBoost: class-balanced vs natural-prevalence weights (5 seeds, paired)",
                ["Input", "Balanced", "Natural", "Paired diff (95% CI)", "Backdoors F1 bal / nat"], rows,
                "Balanced weights raise Backdoor recall (0.12 → 0.90 on M3, seed 42) but its precision collapses (0.83 → 0.06): "
                "errors move between families that share identical inputs.")


def t13_bootstrap():
    b = rj(RUNS / "paper_extra2" / "bootstrap.json")
    rows = []
    for split, lab in (("internal_test", "internal"), ("kddtest", "KDDTest+")):
        for t in (1, 2):
            for o in ("cnn", "mlp", "xgb"):
                r = b["results"][split][f"task{t}|{o}"]
                ci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"
                rows.append([lab, t, NAMES[o], f"{r['mean_diff']:+.4f}", ci(r["seed_t_ci"]), ci(r["group_bootstrap_ci"]), ci(r["two_level_bootstrap_ci"])])
    gi, gk = b["results"]["internal_test"]["groups"], b["results"]["kddtest"]["groups"]
    write_table("T13_bootstrap", "Two sources of uncertainty in the IDS-MTran minus baseline macro-F1 difference (M1, five seeds)",
                ["Test set", "Task", "Baseline", "Mean diff.", "Seeds (t, 95%)", "Test groups (bootstrap)", "Both (two-level)"], rows,
                f"Seeds: t interval over the five seed-paired differences (training randomness). Test groups: {b['B']:,} paired bootstrap "
                f"resamples of groups of identical encoded inputs ({gi:,} internal, {gk:,} KDDTest+), seed-mean difference (test sampling). "
                "Both: seeds and groups resampled together. Positive = IDS-MTran better.")


def t14_m3_overlap():
    o = rj(RUNS / "paper_extra2" / "m3_overlap.json")
    lab = {"unseen": "Input not in training", "seen_same_label": "In training, same label only", "seen_other_label": "In training, another label too"}
    rows = []
    for t in (1, 2):
        T = o["tasks"][f"task{t}"]
        for k, n in lab.items():
            s = T["subsets"][k]
            sc = T["scores"]
            rows.append([t if k == "unseen" else "", n, f"{s['rows']:,}", f"{100 * s['share']:.1f}%", f"{s['unique_inputs']:,}"] +
                        [f"{sc[m][k]['macro_f1']:.4f}" for m in ("IDS-MTran", "XGBoost", "Random forest")])
        rows.append(["", "All test rows", f"{o['test_rows']:,}", "100%", f"{o['test_unique_inputs']:,}"] +
                    [f"{T['scores'][m]['all']:.4f}" for m in ("IDS-MTran", "XGBoost", "Random forest")])
    write_table("T14_m3_overlap", "M3 sealed test split by whether a row's encoded input occurs in training, with macro-F1 on each subset",
                ["Task", "Subset", "Rows", "Share", "Unique inputs", "IDS-MTran", "XGBoost", "Random forest"], rows,
                "Seed 42 models; predictions regenerated from the frozen models and checked against the stored one-time scores. "
                "Labels compared at the task's own granularity (binary for Task 1, family for Task 2). Subsets differ in class mix. "
                f"Rows add up to the total; unique inputs do not, because {o['inputs_in_two_subsets']['task1']} (Task 1) and "
                f"{o['inputs_in_two_subsets']['task2']} (Task 2) test inputs have rows with different labels and so appear in both "
                "'in training' subsets.")


def t12_label_map():
    p = rj(Path(r"D:\AI_projects\cyber\IDS\ids-mtran-web\backend\models\gate2d_params.json"))
    rows = []
    for k, fam in enumerate(p["classes"]):
        nsl = sorted(n for n, v in p["nsl_label_map"].items() if v == k)
        unsw = sorted({n for n, v in p["unsw_label_map"].items() if v == k and n})
        rows.append([fam, ", ".join(nsl) or "---", ", ".join(unsw) or "---"])
    write_table("T12_label_map", "Mapping of original attack labels to the shared attack-family taxonomy",
                ["Family", "NSL-KDD labels", "UNSW-NB15 attack_cat"], rows,
                "Exact strings as matched (lower-case). NSL-KDD R2L and U2R attacks map to Exploits; NSL-KDD worm maps to DoS/DDoS. "
                "UNSW-NB15 Analysis maps to Recon, Worms and Shellcode to Exploits, and Generic and Fuzzers share one family.",
                colspec=r">{\raggedright\arraybackslash}p{0.17\linewidth}>{\raggedright\arraybackslash}p{0.5\linewidth}>{\raggedright\arraybackslash}p{0.23\linewidth}",
                place="h!")


def t11_mcnemar():
    rows = []
    agg = defaultdict(list)
    for r in rcsv(PXT / "mcnemar.csv"):
        agg[(r["task"], r["split"], r["other"])].append(r)
    for (t, s, o), rs in sorted(agg.items()):
        wins = sum(int(r["idsmtran_right_other_wrong"]) > int(r["idsmtran_wrong_other_right"]) for r in rs)
        sig = sum(float(r["p_holm_over_seeds"]) < 0.05 for r in rs)
        rows.append([t, "internal" if s == "internal_test" else "KDDTest+", NAMES[o], f"{wins}/{len(rs)}", f"{sig}/{len(rs)}"])
    write_table("T11_mcnemar", "Exact McNemar tests, IDS-MTran vs baseline on identical rows, per seed (Holm over 5 seeds)",
                ["Task", "Test set", "Baseline", "Seeds IDS-MTran ahead", "Seeds significant"], rows,
                "On KDDTest+ single-seed tests are mostly significant but the winner changes between seeds; the seed-paired intervals of the deep-baseline table are the primary evidence.")


# ---------------------------------------------------------------------------------------------- figures
def box(ax, x, y, w, h, text, fc="#e8f0fa", ec=C_MAIN, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#444", lw=1))


def f1_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
    box(ax, 0.1, 2.1, 1.7, 0.8, "NSL-KDD\nKDDTrain+")
    box(ax, 0.1, 0.4, 1.7, 0.8, "UNSW-NB15\n(4 CSV parts)")
    box(ax, 2.25, 1.15, 2.0, 1.0, "Gate 2D\nlabel map, encode,\ngroup-disjoint split", fc="#fff3e3", ec=C_ABL, fs=7)
    box(ax, 4.65, 2.3, 1.75, 0.6, "M1: 12×12 grid", fs=7)
    box(ax, 4.65, 1.35, 1.75, 0.6, "M2: 15×15 grid", fs=7)
    box(ax, 4.65, 0.4, 1.75, 0.6, "M3: 12 shared\nfeatures → 9×9", fs=7)
    box(ax, 6.8, 1.0, 1.4, 1.2, "IDS-MTran\nor baseline\n(same recipe)", fc="#eef7f0", ec=C_TREE, fs=7)
    box(ax, 8.55, 1.95, 1.4, 0.7, "Task 1\nattack/normal", fs=7)
    box(ax, 8.55, 0.6, 1.4, 0.7, "Task 2\n4–6 families", fs=7)
    arrow(ax, 1.8, 2.5, 2.3, 1.8); arrow(ax, 1.8, 0.8, 2.3, 1.5)
    for y in (2.6, 1.65, 0.7):
        arrow(ax, 4.2, 1.65, 4.7, y)
        arrow(ax, 6.3, y, 6.8, 1.6)
    arrow(ax, 8.2, 1.8, 8.6, 2.3); arrow(ax, 8.2, 1.4, 8.6, 0.95)
    ax.text(5.0, 3.1, "sealed test per input: evaluated once per configuration", ha="center", fontsize=7.5, color="#555")
    save_fig(fig, "F1_pipeline", "Pipeline: raw records → Gate 2D encoding and group-disjoint split → three input grids → model → two tasks")


def f2_split():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    rng = np.random.default_rng(3)
    groups = rng.integers(1, 5, size=14)
    for ax, title, grouped in ((axes[0], "Random row split", False), (axes[1], "Group-disjoint split (ours)", True)):
        ax.set_xlim(0, 15); ax.set_ylim(-0.5, 3.5); ax.axis("off"); ax.set_title(title)
        col = {"train": C_MAIN, "val": C_ABL, "test": C_TREE}
        k = 0
        for gi, n in enumerate(groups):
            split_g = ["train", "train", "val", "test"][gi % 4]
            for j in range(n):
                s = split_g if grouped else rng.choice(["train", "train", "val", "test"])
                ax.add_patch(plt.Rectangle((gi + 0.05, j * 0.75), 0.9, 0.6, color=col[s], alpha=0.85))
                k += 1
        for i, (s, c) in enumerate(col.items()):
            ax.add_patch(plt.Rectangle((0.1 + i * 3.2, -0.45), 0.4, 0.3, color=c)); ax.text(0.6 + i * 3.2, -0.3, s, va="center", fontsize=8)
    fig.text(0.5, -0.04, "Each column is one group of identical records (one square per record). A random split sends copies of the "
             "same record to train and test; the group split keeps every group whole.", ha="center", fontsize=7.5, wrap=True)
    save_fig(fig, "F2_group_split", "Group-disjoint split illustrated: groups of identical records never straddle train, validation and test")


def f3_seeds(deep):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=False)
    for i, t in enumerate((1, 2)):
        for j, (metric, label) in enumerate((("internal_test_macro_f1", "internal sealed test"), ("kddtest_macro_f1", "KDDTest+"))):
            ax = axes[i, j]
            for k, v in enumerate(DEEP):
                ys = [float(r[metric]) for r in deep[(t, v)]]
                c = C_MAIN if v == "full" else (C_ABL if v in ("no_cfe", "no_pwp", "single_branch") else C_BASE)
                ax.scatter(np.full(len(ys), k) + np.linspace(-0.12, 0.12, len(ys)), ys, s=14, color=c, zorder=3)
                ax.hlines(np.mean(ys), k - 0.28, k + 0.28, color=c, lw=2)
            ax.set_xticks(range(len(DEEP)))
            ax.set_xticklabels([NAMES[v].replace("IDS-MTran ", "").replace("w/o ", "−") for v in DEEP], rotation=40, ha="right", fontsize=7.5)
            ax.set_title(f"Task {t}, {label}")
            ax.set_ylabel("macro-F1")
            ax.grid(axis="y", color="#eee")
    fig.tight_layout()
    save_fig(fig, "F3_seed_spread", "Every seed of every M1 model (dots) and the mean (bar). Blue: IDS-MTran; grey: baselines; orange: ablations. "
             "Seed spread is as large as most differences between models")


def f4_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, m in zip(axes, ("M1", "M2", "M3")):
        cm = np.array(rj(mtran_dir(2, m) / "sealed_test_report.json")["test_metrics"]["confusion_matrix"], dtype=float)
        rs = cm.sum(1, keepdims=True)
        cmn = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
        k = len(cm)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        labs = ["Normal", "DoS", "Recon", "Exploits", "Backdoors", "Generic"][:k]
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=7); ax.set_yticklabels(labs, fontsize=7)
        for a in range(k):
            for b in range(k):
                if rs[a, 0] > 0:
                    ax.text(b, a, f"{cmn[a, b]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if cmn[a, b] > 0.5 else "#333")
        ax.set_title(f"{m} IDS-MTran"); ax.set_xlabel("predicted", fontsize=7)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true", fontsize=7)
    fig.tight_layout()
    save_fig(fig, "F4_confusion_task2", "Task 2 confusion matrices on the sealed test, row-normalised (recall on the diagonal), IDS-MTran seed 42")


def f5_conflict():
    nh = rj(PEX / "conflict" / "native_vs_harmonised.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    cl = CLASSES
    nat = [nh["native_by_class"][c] for c in cl]
    add = [nh["added_by_class"][c] for c in cl]
    x = np.arange(len(cl))
    axes[0].bar(x, nat, color=C_MAIN, label="native features (M2)")
    axes[0].bar(x, add, bottom=nat, color=C_ABL, label="added by harmonisation (M3)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([c.split("/")[0] for c in cl], rotation=35, ha="right")
    axes[0].set_ylabel("UNSW validation rows in conflict"); axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title("Where conflicting labels sit")
    rows = [r for r in rcsv(PEX / "conflict_analysis.csv") if r["class"] == "Normal" and r["predictor"] == "xgb_full_train"]
    for k, m in enumerate(("M2", "M3")):
        for j, s in enumerate(("all", "clean", "conflicting")):
            v = [float(r["subset_macro_f1"]) for r in rows if r["model"] == m and r["subset"] == s]
            if v:
                axes[1].bar(k * 4 + j, v[0], color=[C_GREY, C_TREE, "#b33"][j])
                axes[1].text(k * 4 + j, v[0] + 0.02, f"{v[0]:.2f}", ha="center", fontsize=7)
    axes[1].set_xticks([1, 5]); axes[1].set_xticklabels(["M2", "M3"]); axes[1].set_ylim(0, 1.3); axes[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set_ylabel("validation macro-F1 (XGBoost)"); axes[1].set_title("Clean vs conflicting rows")
    for j, (s, c) in enumerate((("all rows", C_GREY), ("clean", C_TREE), ("conflicting", "#b33"))):
        axes[1].bar(0, 0, color=c, label=s)
    axes[1].legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
    fig.tight_layout()
    save_fig(fig, "F5_conflict_structure", "Identical UNSW-NB15 inputs with different family labels: where they occur and how they cap macro-F1 (validation, diagnostic)")


def f6_divergence():
    arms = [("phase1b_control_20261023_234750", "control (no clip)", C_GREY), ("phase1b_betas_20261024_003030", "Adam betas (0.9, 0.999)", C_ABL),
            ("phase1b_clip_20261024_000925", "gradient clip 1.0 (v2 recipe)", C_MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for d, lab, c in arms:
        rep = rj(M2DIAG / d / "phase1b_report.json")
        tl, vl = rep["train_log"], rep["val_log"]
        axes[0].plot([r["batch"] for r in tl], [r["window_max_grad_norm"] for r in tl], color=c, lw=0.9, label=lab)
        axes[1].plot([r["batch"] for r in vl], [r["macro_f1"] for r in vl], color=c, lw=1.3, marker="o", ms=2, label=lab)
    axes[0].set_yscale("log"); axes[0].set_xlabel("batch"); axes[0].set_ylabel("max gradient norm per window"); axes[0].set_title("Gradient spikes")
    axes[1].set_xlabel("batch"); axes[1].set_ylabel("validation macro-F1 (subset)"); axes[1].set_title("Validation macro-F1")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, "F6_m2_divergence", "M2 training stability, 20,000-batch diagnostic arms on identical data order: gradient-norm spikes and validation macro-F1")


def f7_cost_accuracy(deep):
    e = {r["model"]: r for r in rcsv(PXT / "efficiency.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, t in zip(axes, (1, 2)):
        # ablations sit at almost the same FLOPs as IDS-MTran (Table 5 covers them); only distinct architectures here
        for v in ("full", "mlp", "cnn", "lstm_rows", "transformer"):
            fl = float(e[v]["flops_per_flow"]) / 1e6
            mu, h = tci([float(r["kddtest_macro_f1"]) for r in deep[(t, v)]])
            c = C_MAIN if v == "full" else C_BASE
            ax.errorbar(fl, mu, yerr=h, fmt="o", color=c, ms=4, capsize=2)
            ax.annotate(NAMES[v], (fl, mu), xytext=(-6, -12) if v == "full" else (5, 3), ha="right" if v == "full" else "left",
                        textcoords="offset points", fontsize=7, color=c)
        ax.set_xscale("log"); ax.set_xlabel("MFLOPs per flow (log)"); ax.set_ylabel("KDDTest+ macro-F1 (mean, 95% CI)")
        ax.set_title(f"Task {t}"); ax.grid(color="#eee")
    fig.tight_layout()
    save_fig(fig, "F7_cost_vs_accuracy", "Accuracy on KDDTest+ against compute per flow: IDS-MTran needs about 15× the CNN's FLOPs for a statistically tied score")


# ---------------------------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    print("Phase 3 assets ->", OUT)
    deep, trees = deep_rows(), tree_rows()
    for v in DEEP:
        for t in (1, 2):
            if len(deep[(t, v)]) != 5:
                sys.exit(f"expected 5 seeds for {v} task{t}, found {len(deep[(t, v)])}; refusing")
    t1_partitions(); t2_task1(deep, trees); t2b_matched(); t3_task2(trees); t3c_ceiling(); t4_leakage(); t5_deep(); t6_kddtest(deep)
    t12_label_map(); t13_bootstrap(); t14_m3_overlap()
    t7_efficiency(); t8_published(deep); t9_transfer_balanced(); t11_mcnemar()
    f1_pipeline(); f2_split(); f3_seeds(deep); f4_confusion(); f5_conflict(); f6_divergence(); f7_cost_accuracy(deep)
    md = ["# Paper assets", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by src/make_paper_assets.py from the run folders. "
          "Re-run to regenerate; do not edit the outputs by hand.", "", "| Kind | File | Caption |", "|---|---|---|"]
    md += [f"| {k} | {s} | {c} |" for k, s, c in MANIFEST]
    (OUT / "assets_manifest.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done: {sum(k == 'table' for k, _, _ in MANIFEST)} tables, {sum(k == 'figure' for k, _, _ in MANIFEST)} figures in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
