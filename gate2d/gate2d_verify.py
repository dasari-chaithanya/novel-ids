#!/usr/bin/env python
"""gate2d_verify.py - independent verification of the Gate 2D materialization.

Separate artifact for run r2: does NOT import, execute, or modify
gate2d_materialize.py; own pinned constants; read-only on all inputs.
Scope: parent/raw hashes, manifest/sha256 self-consistency, independent raw
re-parse (group keys, aggregations, conflicts, partitions, signature,
determinism), registry/excluded CSV cross-checks, npz header checks, and
row-level/feature checks on non-sealed npz files. Sealed test npz files are
restricted to sha256 + npy header inspection. Limitations: the fitted numeric
transforms are re-verified structurally (range/mask/pad/one-hot/affine) but not
independently refit; m2_train X is 1.88GB and is header-only; determinism is
same-host only.
"""

import ast
import csv
import hashlib
import json
import os
import struct
import sys
import time
import zipfile

import numpy as np

OUT_DIR = r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2"
SPEC_PATH = os.path.join(OUT_DIR, "gate2d_specification.md")
SCRIPT_PATH = os.path.join(OUT_DIR, "gate2d_materialize.py")

PARENT_PHASE1_SPEC = r"C:\IDS_task1_binary\phase1_design_20261019\phase1_design_spec.md"
PARENT_PHASE1_SPEC_SHA256 = "f58e96b2c5a5973a71d97f1645963d3b4320b60d4bbb5f6f5d2f0022349093be"
PARENT_GATE2B_SCRIPT = r"C:\IDS_task1_binary\phase2_materialization_20261019\gate2b_materialize.py"
PARENT_GATE2B_SCRIPT_SHA256 = "32e6521ddc14787ef64a1a3ab83b65a896630aa741357bbe6103694ca0f81705"

RAW_INPUTS = [
    {"dataset": "nsl", "file_id": 1,
     "path": r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\NSL-KDD\KDDTrain+.txt",
     "sha256": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
     "size": 19109424},
    {"dataset": "unsw", "file_id": 1,
     "path": r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_1.csv",
     "sha256": "7d851bbeabd27894ce39c8e78835c73341fc946652fb7743b9eff193b55eb511",
     "size": 168979718},
    {"dataset": "unsw", "file_id": 2,
     "path": r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_2.csv",
     "sha256": "6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8",
     "size": 165221021},
    {"dataset": "unsw", "file_id": 3,
     "path": r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_3.csv",
     "sha256": "ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640",
     "size": 154588103},
    {"dataset": "unsw", "file_id": 4,
     "path": r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_4.csv",
     "sha256": "cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a",
     "size": 97588754},
]

SEED_ASCII = b"42"
SERVICE_MISSING = "<missing>"
SMALL_GROUP_ROWS = 30
NSL_ROWS_EXP = 125973
NSL_GROUPS_EXP = 125957
UNSW_SHARD_ROWS_EXP = [700001, 700001, 700001, 440044]
UNSW_RAW_ROWS_EXP = 2540047
UNSW_KEPT_EXP = 2540044
UNSW_GROUPS_EXP = 2046657
REGISTRY_ROWS_EXP = 2172614
EXCLUDED_ROWS_EXP = 102
EFFECTIVE_NSL_EXP = 125959
EFFECTIVE_UNSW_EXP = 2539757
EFFECTIVE_TOTAL_EXP = 2665716
M3_NSL_MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1]

NSL_BIN0 = {"normal"}
NSL_BIN1 = {
    "neptune", "smurf", "pod", "teardrop", "land", "back", "apache2",
    "udpstorm", "processtable", "mailbomb", "worm", "ipsweep", "nmap",
    "portsweep", "satan", "mscan", "saint", "buffer_overflow", "ftp_write",
    "guess_passwd", "httptunnel", "imap", "loadmodule", "multihop", "named",
    "perl", "phf", "ps", "rootkit", "sendmail", "snmpgetattack", "snmpguess",
    "spy", "sqlattack", "warezclient", "warezmaster", "xlock", "xsnoop",
    "xterm",
}

C2 = {
    "m1": {"train": (100752, 100758, 53789, 46969),
           "val": (12640, 12641, 6737, 5904),
           "test": (12558, 12560, 6810, 5750)},
    "m2": {"train": (1637644, 2031909, 1773462, 258447),
           "val": (204735, 253105, 222041, 31064),
           "test": (204183, 254743, 223087, 31656)},
    "m3": {"train": (1738396, 2132667, 1827251, 305416),
           "val": (217375, 265746, 228778, 36968),
           "test": (216741, 267303, 229897, 37406)},
}

NPZ_FILES = ["m1_train.npz", "m1_val.npz", "m1_test.npz",
             "m2_train.npz", "m2_val.npz", "m2_test.npz",
             "m3_train.npz", "m3_val.npz", "m3_test.npz"]
SEALED = {"m1_test.npz", "m2_test.npz", "m3_test.npz"}
NON_SEALED_LOAD = ["m1_train.npz", "m1_val.npz", "m2_val.npz",
                   "m3_train.npz", "m3_val.npz"]
HEADER_ONLY = ["m2_train.npz"] + sorted(SEALED)
OTHER_OUTPUTS = ["group_registry.csv", "excluded_groups.csv", "stage_counts.json",
                 "materialization_report.md", "manifest.json", "sha256.txt"]
EXPECTED_FILES = set(NPZ_FILES + OTHER_OUTPUTS + ["gate2d_materialize.py",
                                                  "gate2d_specification.md"])

FAILS = []
NCHECKS = [0]


class VerificationError(Exception):
    pass


def check(name, ok, detail=""):
    NCHECKS[0] += 1
    if not ok:
        FAILS.append(name)
    print("[V] %s %s%s" % ("PASS" if ok else "FAIL", name,
                           (" - " + detail) if detail else ""), flush=True)
    return ok


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key16_parts(tag, fields):
    parts = [tag.encode("ascii"), struct.pack("<I", len(fields))]
    for token in fields:
        tb = token.encode("utf-8")
        parts.append(struct.pack("<I", len(tb)))
        parts.append(tb)
    digest = hashlib.blake2b(b"".join(parts), digest_size=16).digest()
    return struct.unpack(">QQ", digest)


def classify(hi, lo):
    digest = hashlib.blake2b(SEED_ASCII + struct.pack(">QQ", int(hi), int(lo)),
                             digest_size=16).digest()
    r = int.from_bytes(digest, "big") % 100
    return 0 if r < 80 else (1 if r < 90 else 2)


def hexkey(hi, lo):
    return "%016x%016x" % (int(hi), int(lo))


def aggregate(hi, lo, y):
    order = np.lexsort((lo, hi))
    h2 = hi[order]
    l2 = lo[order]
    n = order.size
    new = np.empty(n, bool)
    new[0] = True
    if n > 1:
        new[1:] = (h2[1:] != h2[:-1]) | (l2[1:] != l2[:-1])
    starts = np.nonzero(new)[0]
    ends = np.append(starts[1:], n)
    counts = (ends - starts).astype(np.int64)
    cum = np.zeros(n + 1, np.int64)
    np.cumsum(y[order].astype(np.int64), out=cum[1:])
    g1 = (cum[ends] - cum[starts]).astype(np.int64)
    g0 = counts - g1
    g_first = np.minimum.reduceat(order.astype(np.int64), starts)
    return {"order": order, "counts": counts, "g_hi": h2[starts], "g_lo": l2[starts],
            "g0": g0, "g1": g1, "g_first": g_first, "n_groups": starts.size}


def group_codes(g_hi, g_lo, g0, g1):
    codes = np.empty(g_hi.size, np.uint8)
    for i in range(g_hi.size):
        codes[i] = classify(int(g_hi[i]), int(g_lo[i]))
    conflict = (g0 > 0) & (g1 > 0)
    codes[conflict] = 255
    return codes


def group_hex_list(g_hi, g_lo, codes, code):
    idx = np.nonzero(codes == code)[0]
    return [hexkey(g_hi[i], g_lo[i]) for i in idx]


def signature_hash(listed):
    lines = []
    for model, by_code in listed:
        for code in (0, 1, 2):
            hexes = sorted(by_code[code])
            h = hashlib.sha256("\n".join(hexes).encode("ascii")).hexdigest()
            lines.append("%s|%s|%d|%s" % (model, ("train", "val", "test")[code],
                                          len(hexes), h))
    return hashlib.sha256("\n".join(lines).encode("ascii")).hexdigest()


def deep_find(obj, key):
    out = []

    def rec(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == key:
                    out.append((path + "/" + k, v))
                rec(v, path + "/" + k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                rec(v, "%s/%d" % (path, i))
    rec(obj, "")
    return out


def npy_header_and_zipinfo(npz_path, member):
    with zipfile.ZipFile(npz_path) as zf:
        info = zf.getinfo(member)
        with zf.open(member) as fh:
            magic = fh.read(6)
            if magic != b"\x93NUMPY":
                raise VerificationError("bad npy magic in %s/%s" % (npz_path, member))
            ver = fh.read(2)
            if ver[0] == 1:
                hlen = struct.unpack("<H", fh.read(2))[0]
            else:
                hlen = struct.unpack("<I", fh.read(4))[0]
            hdr = fh.read(hlen).decode("latin1")
    return ast.literal_eval(hdr.strip()), info


def npz_members(npz_path):
    with zipfile.ZipFile(npz_path) as zf:
        return sorted(zf.namelist())


def row_index_map(expected_ids, npz_ids):
    order = np.argsort(expected_ids, kind="stable")
    sorted_ids = expected_ids[order]
    pos = np.searchsorted(sorted_ids, npz_ids)
    clipped = np.clip(pos, 0, max(len(sorted_ids) - 1, 0))
    valid = sorted_ids[clipped] == npz_ids
    return order[clipped], valid


def onehot_block(Xflat, off, vocab_n, row_pos, tag):
    if vocab_n == 0:
        return check("onehot_%s" % tag, False, "empty vocab")
    blk = Xflat[:, off:off + vocab_n]
    sums = blk.sum(axis=1)
    present = row_pos >= 0
    ok_sum = np.array_equal(sums, present.astype(np.float32))
    r = np.nonzero(present)[0]
    ok_val = bool(np.array_equal(blk[r, row_pos[r]],
                                 np.ones(r.size, np.float32))) if r.size else True
    return check("onehot_%s" % tag, bool(ok_sum and ok_val),
                 "present=%d unseen=%d" % (r.size, int((~present).sum())))


def parse_nsl():
    spec = RAW_INPUTS[0]
    with open(spec["path"], "rb") as fh:
        data = fh.read()
    pieces = data.split(b"\n")
    if pieces and pieces[-1] == b"":
        pieces.pop()
    n = len(pieces)
    hi = np.empty(n, np.uint64)
    lo = np.empty(n, np.uint64)
    y = np.empty(n, np.uint8)
    proto_t, proto_ix, proto_id = [], {}, np.empty(n, np.uint16)
    svc_t, svc_ix, svc_id = [], {}, np.empty(n, np.uint16)
    flag_t, flag_ix, flag_id = [], {}, np.empty(n, np.uint16)
    row_ids = np.empty(n, "S15")
    for i, raw in enumerate(pieces):
        if b"\r" in raw:
            raise VerificationError("NSL row %d contains CR" % i)
        toks = raw.decode("utf-8").split(",")
        if len(toks) != 43:
            raise VerificationError("NSL row %d has %d fields" % (i, len(toks)))
        label = toks[41]
        if label in NSL_BIN0:
            y[i] = 0
        elif label in NSL_BIN1:
            y[i] = 1
        else:
            raise VerificationError("NSL row %d unmapped label %r" % (i, label))
        hi[i], lo[i] = key16_parts("nsl", toks[0:41])
        pt = toks[1]
        pi = proto_ix.get(pt)
        if pi is None:
            pi = len(proto_t)
            proto_ix[pt] = pi
            proto_t.append(pt)
        proto_id[i] = pi
        st = toks[2]
        si = svc_ix.get(st)
        if si is None:
            si = len(svc_t)
            svc_ix[st] = si
            svc_t.append(st)
        svc_id[i] = si
        ft = toks[3]
        fi = flag_ix.get(ft)
        if fi is None:
            fi = len(flag_t)
            flag_ix[ft] = fi
            flag_t.append(ft)
        flag_id[i] = fi
        row_ids[i] = ("nsl_1_%07d" % (i + 1)).encode("ascii")
    return {"n": n, "hi": hi, "lo": lo, "y": y, "row_ids": row_ids,
            "proto_t": proto_t, "proto_id": proto_id,
            "svc_t": svc_t, "svc_id": svc_id,
            "flag_t": flag_t, "flag_id": flag_id,
            "raw_rows": n}


def parse_unsw():
    unsw_inputs = [x for x in RAW_INPUTS if x["dataset"] == "unsw"]
    total = sum(UNSW_SHARD_ROWS_EXP) - 3
    hi = np.empty(total, np.uint64)
    lo = np.empty(total, np.uint64)
    y = np.empty(total, np.uint8)
    ind = np.zeros((total, 3), np.uint8)
    proto_t, proto_ix, proto_id = [], {}, np.empty(total, np.uint16)
    state_t, state_ix, state_id = [], {}, np.empty(total, np.uint16)
    svc_t, svc_ix, svc_id = [], {}, np.empty(total, np.uint16)
    row_ids = np.empty(total, "S15")
    shard_rows = []
    drops = []
    prev_last = None
    w = 0
    for spec in unsw_inputs:
        with open(spec["path"], "rb") as fh:
            data = fh.read()
        pieces = data.split(b"\r\n")
        if pieces and pieces[-1] == b"":
            pieces.pop()
        for raw in pieces:
            if b"\n" in raw:
                raise VerificationError("UNSW p%d contains bare LF" % spec["file_id"])
        shard_rows.append(len(pieces))
        start = 0
        if prev_last is not None:
            if pieces[0] != prev_last:
                raise VerificationError("UNSW boundary mismatch before p%d" % spec["file_id"])
            drops.append("unsw_%d_0000001" % spec["file_id"])
            start = 1
        prev_last = pieces[-1]
        for ridx in range(start, len(pieces)):
            toks = pieces[ridx].decode("utf-8").split(",")
            if len(toks) != 49:
                raise VerificationError("UNSW p%d row %d has %d fields"
                                        % (spec["file_id"], ridx, len(toks)))
            lab = toks[48]
            if lab not in ("0", "1"):
                raise VerificationError("UNSW p%d row %d label=%r"
                                        % (spec["file_id"], ridx, lab))
            y[w] = 0 if lab == "0" else 1
            hi[w], lo[w] = key16_parts("unsw", toks[4:47])
            pt = toks[4]
            pi = proto_ix.get(pt)
            if pi is None:
                pi = len(proto_t)
                proto_ix[pt] = pi
                proto_t.append(pt)
            proto_id[w] = pi
            stt = toks[5]
            si = state_ix.get(stt)
            if si is None:
                si = len(state_t)
                state_ix[stt] = si
                state_t.append(stt)
            state_id[w] = si
            stk = toks[13]
            sci = svc_ix.get(stk)
            if sci is None:
                sci = len(svc_t)
                svc_ix[stk] = sci
                svc_t.append(stk)
            svc_id[w] = sci
            ind[w, 0] = 1 if toks[37] == "" else 0
            ind[w, 1] = 1 if toks[38] == "" else 0
            ind[w, 2] = 1 if toks[39] == " " else 0
            row_ids[w] = ("unsw_%d_%07d" % (spec["file_id"], ridx + 1)).encode("ascii")
            w += 1
    return {"n": w, "hi": hi[:w], "lo": lo[:w], "y": y[:w],
            "row_ids": row_ids[:w], "ind": ind[:w],
            "proto_t": proto_t, "proto_id": proto_id[:w],
            "state_t": state_t, "state_id": state_id[:w],
            "svc_t": svc_t, "svc_id": svc_id[:w],
            "shard_rows": shard_rows, "drops": drops,
            "raw_rows": sum(shard_rows)}


def service_codes(tokens, ids, vocab_map):
    code_per_token = np.empty(len(tokens), np.uint16)
    for i, t in enumerate(tokens):
        s = t.strip()
        if s == SERVICE_MISSING:
            code_per_token[i] = 1
        elif s in vocab_map:
            code_per_token[i] = vocab_map[s] + 2
        else:
            code_per_token[i] = 0
    return code_per_token[ids]


def vocab_and_rowpos(token_ids, tokens, train_sel):
    present = sorted(set(int(v) for v in np.unique(token_ids[train_sel])))
    vocab = sorted(tokens[i] for i in present)
    index = {t: r for r, t in enumerate(vocab)}
    pos = np.full(len(tokens), -1, np.int64)
    for i in present:
        pos[i] = index[tokens[i]]
    return vocab, pos[token_ids]


def compare_registry(reg_iter, ds_name, ag, codes):
    fs = np.argsort(ag["g_first"], kind="stable")
    g_hi = ag["g_hi"]
    g_lo = ag["g_lo"]
    counts = ag["counts"]
    g0 = ag["g0"]
    g1 = ag["g1"]
    g_first = ag["g_first"]
    bad = 0
    first_bad = ""
    for j in range(fs.size):
        i = int(fs[j])
        row = next(reg_iter, None)
        if row is None:
            raise VerificationError("registry ended early at ds=%s j=%d" % (ds_name, j))
        exp_key = hexkey(g_hi[i], g_lo[i])
        if codes[i] == 255:
            exp_lab, exp_part = "conflict", "excluded"
        else:
            exp_lab = "0" if g1[i] == 0 else "1"
            exp_part = ("train", "val", "test")[int(codes[i])]
        exp_small = "1" if (codes[i] != 255 and counts[i] < SMALL_GROUP_ROWS) else "0"
        exp_rid = "%s_1_%07d" % (ds_name, g_first[i] + 1) if ds_name == "nsl" \
            else None
        okrow = (row[0] == ds_name and row[1] == exp_key
                 and int(row[2]) == int(counts[i]) and row[3] == exp_lab
                 and row[4] == exp_part and row[5] == exp_small)
        if okrow and exp_rid is not None:
            okrow = row[6] == exp_rid
        if not okrow:
            bad += 1
            if not first_bad:
                first_bad = "row=%s exp=(%s,%s,%d,%s,%s,%s)" % (
                    row[:7], ds_name, exp_key, int(counts[i]), exp_lab, exp_part,
                    exp_small)
    return bad, first_bad


def main():
    t0 = time.time()
    verifier_sha = sha256_file(os.path.abspath(__file__))
    print("[V] gate2d_verify.py sha256=%s" % verifier_sha, flush=True)
    check("workdir_out_dir", os.path.dirname(os.path.abspath(__file__)) == OUT_DIR)

    check("parent_phase1_spec", sha256_file(PARENT_PHASE1_SPEC) == PARENT_PHASE1_SPEC_SHA256)
    check("parent_gate2b_script", sha256_file(PARENT_GATE2B_SCRIPT) == PARENT_GATE2B_SCRIPT_SHA256)
    for spec in RAW_INPUTS:
        ok = (os.path.getsize(spec["path"]) == spec["size"]
              and sha256_file(spec["path"]) == spec["sha256"])
        check("raw_input_%s_%d" % (spec["dataset"], spec["file_id"]), ok)

    actual_files = set(os.listdir(OUT_DIR))
    expected_present = set(EXPECTED_FILES) | {"gate2d_verify.py"}
    check("inventory_exact", actual_files == expected_present,
          "extra=%s missing=%s" % (sorted(actual_files - expected_present),
                                   sorted(expected_present - actual_files)))

    with open(os.path.join(OUT_DIR, "manifest.json"), "r", encoding="utf-8") as fh:
        man = json.load(fh)
    with open(os.path.join(OUT_DIR, "stage_counts.json"), "r", encoding="utf-8") as fh:
        sc = json.load(fh)

    sha_lines = [ln.split("  ", 1) for ln in
                 open(os.path.join(OUT_DIR, "sha256.txt"), "r", encoding="utf-8")
                 .read().strip().splitlines()]
    check("sha256_txt_entries", len(sha_lines) == 16, "n=%d" % len(sha_lines))
    sha_bad = [nm for h, nm in sha_lines
               if not os.path.isfile(os.path.join(OUT_DIR, nm))
               or sha256_file(os.path.join(OUT_DIR, nm)) != h]
    check("sha256_txt_values", not sha_bad, "bad=%s" % sha_bad[:4])

    check("manifest_spec_sha",
          man["spec"]["sha256"] == sha256_file(SPEC_PATH)
          and man["spec"]["bytes"] == os.path.getsize(SPEC_PATH))
    check("manifest_script_sha",
          man["script"]["sha256"] == sha256_file(SCRIPT_PATH)
          and man["script"]["bytes"] == os.path.getsize(SCRIPT_PATH))

    out_recs = man["outputs"]
    check("manifest_outputs_count", len(out_recs) == 15, "n=%d" % len(out_recs))
    rec_bad = []
    for rec in out_recs:
        p = os.path.join(OUT_DIR, rec["file"])
        if (not os.path.isfile(p) or os.path.getsize(p) != rec["bytes"]
                or sha256_file(p) != rec["sha256"]):
            rec_bad.append(rec["file"])
    check("manifest_outputs_hashes", not rec_bad, "bad=%s" % rec_bad[:4])

    apx_bad = []
    for rec in man.get("approved_sources", []):
        p = rec.get("path")
        if p and os.path.isfile(p) and rec.get("sha256"):
            if sha256_file(p) != rec["sha256"]:
                apx_bad.append(rec.get("name", p))
    check("approved_sources_hashes", not apx_bad, "bad=%s" % apx_bad[:4])

    print("[V] parsing NSL raw ...", flush=True)
    nsl = parse_nsl()
    check("nsl_rows", nsl["n"] == NSL_ROWS_EXP, "n=%d" % nsl["n"])
    ag_nsl = aggregate(nsl["hi"], nsl["lo"], nsl["y"])
    check("nsl_groups", ag_nsl["n_groups"] == NSL_GROUPS_EXP,
          "n=%d" % ag_nsl["n_groups"])
    codes_nsl_raw = group_codes(ag_nsl["g_hi"], ag_nsl["g_lo"], ag_nsl["g0"], ag_nsl["g1"])
    conflict_nsl = (ag_nsl["g0"] > 0) & (ag_nsl["g1"] > 0)
    check("nsl_conflicts", int(conflict_nsl.sum()) == 7
          and int(ag_nsl["counts"][conflict_nsl].sum()) == 14)

    print("[V] parsing UNSW raw ...", flush=True)
    unsw = parse_unsw()
    check("unsw_shard_rows", unsw["shard_rows"] == UNSW_SHARD_ROWS_EXP,
          "got=%s" % unsw["shard_rows"])
    check("unsw_boundary_drops", unsw["drops"] == ["unsw_2_0000001", "unsw_3_0000001",
                                                   "unsw_4_0000001"])
    check("unsw_kept_rows", unsw["n"] == UNSW_KEPT_EXP, "n=%d" % unsw["n"])
    ag_unsw = aggregate(unsw["hi"], unsw["lo"], unsw["y"])
    check("unsw_groups", ag_unsw["n_groups"] == UNSW_GROUPS_EXP,
          "n=%d" % ag_unsw["n_groups"])
    codes_unsw_raw = group_codes(ag_unsw["g_hi"], ag_unsw["g_lo"], ag_unsw["g0"], ag_unsw["g1"])
    conflict_unsw = (ag_unsw["g0"] > 0) & (ag_unsw["g1"] > 0)
    check("unsw_conflicts", int(conflict_unsw.sum()) == 95
          and int(ag_unsw["counts"][conflict_unsw].sum()) == 287)

    by_hi = {0: {}, 1: {}, 2: {}}
    for code in (0, 1, 2):
        by_hi[0][code] = group_hex_list(ag_nsl["g_hi"], ag_nsl["g_lo"], codes_nsl_raw, code)
        by_hi[1][code] = group_hex_list(ag_unsw["g_hi"], ag_unsw["g_lo"], codes_unsw_raw, code)
    merged = {code: by_hi[0][code] + by_hi[1][code] for code in (0, 1, 2)}
    sig_raw = signature_hash([("m1", by_hi[0]), ("m2", by_hi[1]), ("m3", merged)])

    reg_path = os.path.join(OUT_DIR, "group_registry.csv")
    with open(reg_path, "r", encoding="utf-8", newline="") as fh:
        reg_iter = csv.reader(fh)
        header = next(reg_iter)
        check("registry_header",
              header == ["dataset", "group_key_hex", "rows", "label", "partition",
                         "small_group", "first_row_id"])
        bad_nsl, fb_nsl = compare_registry(reg_iter, "nsl", ag_nsl, codes_nsl_raw)
        check("registry_nsl_block", bad_nsl == 0, "bad=%d %s" % (bad_nsl, fb_nsl))
        fs_u = np.argsort(ag_unsw["g_first"], kind="stable")
        bad_u = 0
        fb_u = ""
        seen_u = 0
        for j in range(fs_u.size):
            i = int(fs_u[j])
            row = next(reg_iter, None)
            if row is None:
                raise VerificationError("registry ended early in unsw block j=%d" % j)
            exp_key = hexkey(ag_unsw["g_hi"][i], ag_unsw["g_lo"][i])
            if codes_unsw_raw[i] == 255:
                exp_lab, exp_part = "conflict", "excluded"
            else:
                exp_lab = "0" if ag_unsw["g1"][i] == 0 else "1"
                exp_part = ("train", "val", "test")[int(codes_unsw_raw[i])]
            exp_small = "1" if (codes_unsw_raw[i] != 255
                                and ag_unsw["counts"][i] < SMALL_GROUP_ROWS) else "0"
            okrow = (row[0] == "unsw" and row[1] == exp_key
                     and int(row[2]) == int(ag_unsw["counts"][i])
                     and row[3] == exp_lab and row[4] == exp_part
                     and row[5] == exp_small)
            if not okrow:
                bad_u += 1
                if not fb_u:
                    fb_u = "row=%s exp=(unsw,%s,%d,%s,%s,%s)" % (
                        row[:7], exp_key, int(ag_unsw["counts"][i]), exp_lab,
                        exp_part, exp_small)
            seen_u += 1
        check("registry_unsw_block", bad_u == 0, "bad=%d %s" % (bad_u, fb_u))
        extra = next(reg_iter, None)
        check("registry_no_extra_rows", extra is None)
    total_reg = ag_nsl["n_groups"] + ag_unsw["n_groups"]
    check("registry_total_rows", total_reg == REGISTRY_ROWS_EXP,
          "n=%d" % total_reg)

    exc_path = os.path.join(OUT_DIR, "excluded_groups.csv")
    with open(exc_path, "r", encoding="utf-8", newline="") as fh:
        exc_iter = csv.reader(fh)
        exc_header = next(exc_iter)
        check("excluded_header",
              exc_header == ["dataset", "group_key_hex", "rows", "label0_rows",
                             "label1_rows", "first_row_id", "reason"])
        exc_bad = 0
        exc_first = ""
        n_exc = 0
        for ds_name, ag, codes in (("nsl", ag_nsl, codes_nsl_raw),
                                   ("unsw", ag_unsw, codes_unsw_raw)):
            fs = np.argsort(ag["g_first"], kind="stable")
            for j in range(fs.size):
                i = int(fs[j])
                if codes[i] != 255:
                    continue
                row = next(exc_iter, None)
                if row is None:
                    raise VerificationError("excluded csv ended early (%s)" % ds_name)
                n_exc += 1
                okrow = (row[0] == ds_name
                         and row[1] == hexkey(ag["g_hi"][i], ag["g_lo"][i])
                         and int(row[2]) == int(ag["counts"][i])
                         and int(row[3]) == int(ag["g0"][i])
                         and int(row[4]) == int(ag["g1"][i])
                         and row[6] == "binary_label_conflict")
                if not okrow:
                    exc_bad += 1
                    if not exc_first:
                        exc_first = str(row[:7])
        check("excluded_rows", n_exc == EXCLUDED_ROWS_EXP and exc_bad == 0,
              "n=%d bad=%d %s" % (n_exc, exc_bad, exc_first))

    codes2_nsl = group_codes(ag_nsl["g_hi"], ag_nsl["g_lo"], ag_nsl["g0"], ag_nsl["g1"])
    codes2_unsw = group_codes(ag_unsw["g_hi"], ag_unsw["g_lo"], ag_unsw["g0"], ag_unsw["g1"])
    sig2 = signature_hash([("m1", {c: group_hex_list(ag_nsl["g_hi"], ag_nsl["g_lo"], codes2_nsl, c) for c in (0, 1, 2)}),
                           ("m2", {c: group_hex_list(ag_unsw["g_hi"], ag_unsw["g_lo"], codes2_unsw, c) for c in (0, 1, 2)}),
                           ("m3", {c: group_hex_list(ag_nsl["g_hi"], ag_nsl["g_lo"], codes2_nsl, c) + group_hex_list(ag_unsw["g_hi"], ag_unsw["g_lo"], codes2_unsw, c) for c in (0, 1, 2)})])
    check("assignment_deterministic",
          np.array_equal(codes2_nsl, codes_nsl_raw)
          and np.array_equal(codes2_unsw, codes_unsw_raw) and sig2 == sig_raw)
    man_sig = man["partition"]["signature_sha256"]
    check("signature_matches_manifest", sig_raw == man_sig,
          "recomputed=%s manifest=%s" % (sig_raw, man_sig))

    rowpart_nsl = np.empty(nsl["n"], np.uint8)
    rowpart_nsl[ag_nsl["order"]] = np.repeat(codes_nsl_raw, ag_nsl["counts"])
    rowpart_unsw = np.empty(unsw["n"], np.uint8)
    rowpart_unsw[ag_unsw["order"]] = np.repeat(codes_unsw_raw, ag_unsw["counts"])
    eff_nsl = int(ag_nsl["counts"][codes_nsl_raw != 255].sum())
    eff_unsw = int(ag_unsw["counts"][codes_unsw_raw != 255].sum())
    check("effective_rows", eff_nsl == EFFECTIVE_NSL_EXP
          and eff_unsw == EFFECTIVE_UNSW_EXP
          and eff_nsl + eff_unsw == EFFECTIVE_TOTAL_EXP,
          "nsl=%d unsw=%d" % (eff_nsl, eff_unsw))

    train_nsl = rowpart_nsl == 0
    train_unsw = rowpart_unsw == 0
    vocab_proto_nsl, pos_proto_nsl = vocab_and_rowpos(nsl["proto_id"], nsl["proto_t"], train_nsl)
    vocab_svc_nsl, pos_svc_nsl = vocab_and_rowpos(nsl["svc_id"], nsl["svc_t"], train_nsl)
    vocab_flag_nsl, pos_flag_nsl = vocab_and_rowpos(nsl["flag_id"], nsl["flag_t"], train_nsl)
    width_m1 = len(vocab_proto_nsl) + len(vocab_svc_nsl) + len(vocab_flag_nsl) + 38
    check("m1_width", width_m1 == man["fitting"]["m1"]["width"],
          "recomputed=%d manifest=%d" % (width_m1, man["fitting"]["m1"]["width"]))
    vocab_proto_unsw, pos_proto_unsw = vocab_and_rowpos(unsw["proto_id"], unsw["proto_t"], train_unsw)
    vocab_state_unsw, pos_state_unsw = vocab_and_rowpos(unsw["state_id"], unsw["state_t"], train_unsw)
    vocab_svc_unsw, pos_svc_unsw = vocab_and_rowpos(unsw["svc_id"], unsw["svc_t"], train_unsw)
    width_m2 = (len(vocab_proto_unsw) + len(vocab_state_unsw) + len(vocab_svc_unsw)
                + 40 + 3)
    check("m2_width", width_m2 == man["fitting"]["m2"]["width"],
          "recomputed=%d manifest=%d" % (width_m2, man["fitting"]["m2"]["width"]))

    svc_train_tokens = set()
    for i in np.unique(nsl["svc_id"][train_nsl]):
        svc_train_tokens.add(nsl["svc_t"][int(i)].strip())
    for i in np.unique(unsw["svc_id"][train_unsw]):
        svc_train_tokens.add(unsw["svc_t"][int(i)].strip())
    svc_vocab = sorted(t for t in svc_train_tokens if t != SERVICE_MISSING)
    m3_fit = man["fitting"]["m3"]
    check("m3_service_vocab",
          svc_vocab == sorted(m3_fit["service_vocab"])
          and len(svc_vocab) == m3_fit["service_vocab_size"],
          "recomputed=%d manifest=%d" % (len(svc_vocab), m3_fit["service_vocab_size"]))
    svc_map = {t: i for i, t in enumerate(svc_vocab)}
    codes_svc_nsl = service_codes(nsl["svc_t"], nsl["svc_id"], svc_map)
    codes_svc_unsw = service_codes(unsw["svc_t"], unsw["svc_id"], svc_map)
    denom = len(svc_vocab) + 1

    route = m3_fit["service_routing"]
    route_bad = []
    for ds_name, codes, rowpart in (("nsl", codes_svc_nsl, rowpart_nsl),
                                    ("unsw", codes_svc_unsw, rowpart_unsw)):
        for pname, pc in (("train", 0), ("val", 1), ("test", 2)):
            sel = rowpart == pc
            got = {"known": int((codes[sel] >= 2).sum()),
                   "missing": int((codes[sel] == 1).sum()),
                   "unknown": int((codes[sel] == 0).sum())}
            exp = route[ds_name][pname]
            if got != exp:
                route_bad.append("%s/%s got=%s exp=%s" % (ds_name, pname, got, exp))
        sel_all = rowpart != 255
        got_all = {"known": int((codes[sel_all] >= 2).sum()),
                   "missing": int((codes[sel_all] == 1).sum()),
                   "unknown": int((codes[sel_all] == 0).sum())}
        if got_all != route[ds_name]["total"]:
            route_bad.append("%s/total got=%s exp=%s" % (ds_name, got_all,
                                                         route[ds_name]["total"]))
    check("service_routing_recompute", not route_bad, "; ".join(route_bad[:3]))

    parts = sc["partitions"]
    m1_pc = {"excluded": int(ag_nsl["counts"][codes_nsl_raw == 255].sum()),
             "train": int(ag_nsl["counts"][codes_nsl_raw == 0].sum()),
             "val": int(ag_nsl["counts"][codes_nsl_raw == 1].sum()),
             "test": int(ag_nsl["counts"][codes_nsl_raw == 2].sum())}
    m2_pc = {"excluded": int(ag_unsw["counts"][codes_unsw_raw == 255].sum()),
             "train": int(ag_unsw["counts"][codes_unsw_raw == 0].sum()),
             "val": int(ag_unsw["counts"][codes_unsw_raw == 1].sum()),
             "test": int(ag_unsw["counts"][codes_unsw_raw == 2].sum())}
    m3_pc = {k: m1_pc[k] + m2_pc[k] for k in m1_pc}
    check("partitions_m1", parts["m1"]["by_partition_rows"] == m1_pc,
          "got=%s" % m1_pc)
    check("partitions_m2", parts["m2"]["by_partition_rows"] == m2_pc,
          "got=%s" % m2_pc)
    check("partitions_m3", parts["m3"]["by_partition_rows"] == m3_pc,
          "got=%s" % m3_pc)

    def group_summary(ag, codes, eff_rows):
        out = {}
        for pc, name in ((0, "train"), (1, "val"), (2, "test"), (255, "excluded")):
            sel = codes == pc
            rec = {"groups": int(sel.sum()),
                   "rows": int(ag["counts"][sel].sum()),
                   "label0_rows": int(ag["g0"][sel].sum()),
                   "label1_rows": int(ag["g1"][sel].sum())}
            rec["share_pct"] = None if name == "excluded" else round(
                100.0 * rec["rows"] / eff_rows, 4)
            out[name] = rec
        return out

    def holdout(ag, codes):
        out = {}
        for pc, name in ((1, "val"), (2, "test")):
            sel = codes == pc
            c = ag["counts"][sel]
            out[name] = {"groups": int(sel.sum()), "rows": int(c.sum()),
                         "groups_lt30": int((c < SMALL_GROUP_ROWS).sum()),
                         "rows_in_groups_lt30": int(c[c < SMALL_GROUP_ROWS].sum()),
                         "label0_rows": int(ag["g0"][sel].sum()),
                         "label1_rows": int(ag["g1"][sel].sum())}
        return out

    sum_m1 = group_summary(ag_nsl, codes_nsl_raw, eff_nsl)
    sum_m2 = group_summary(ag_unsw, codes_unsw_raw, eff_unsw)
    merged_counts = np.concatenate([ag_nsl["counts"], ag_unsw["counts"]])
    merged_g0 = np.concatenate([ag_nsl["g0"], ag_unsw["g0"]])
    merged_g1 = np.concatenate([ag_nsl["g1"], ag_unsw["g1"]])
    merged_codes = np.concatenate([codes_nsl_raw, codes_unsw_raw])
    sum_m3 = group_summary({"counts": merged_counts, "g0": merged_g0, "g1": merged_g1},
                           merged_codes, eff_nsl + eff_unsw)
    for mname, got_sum, got_hold, eff, agm, cdm in (
            ("m1", sum_m1, holdout(ag_nsl, codes_nsl_raw), eff_nsl, ag_nsl, codes_nsl_raw),
            ("m2", sum_m2, holdout(ag_unsw, codes_unsw_raw), eff_unsw, ag_unsw, codes_unsw_raw),
            ("m3", sum_m3, holdout({"counts": merged_counts, "g0": merged_g0, "g1": merged_g1},
                                   merged_codes), eff_nsl + eff_unsw, None, None)):
        exp_sum = parts[mname]["groups"]
        ok_sum = True
        for pname in ("train", "val", "test", "excluded"):
            for k in ("groups", "rows", "label0_rows", "label1_rows", "share_pct"):
                if got_sum[pname][k] != exp_sum[pname][k]:
                    ok_sum = False
        check("summary_%s_stage_counts" % mname, ok_sum)
        exp_hold = parts[mname]["holdout_support"]
        ok_hold = True
        for pname in ("val", "test"):
            if got_hold[pname] != exp_hold[pname]:
                ok_hold = False
        check("holdout_%s_stage_counts" % mname, ok_hold)

    c2_ok = True
    for mname, got_sum in (("m1", sum_m1), ("m2", sum_m2), ("m3", sum_m3)):
        for pname in ("train", "val", "test"):
            g, r, l0, l1 = C2[mname][pname]
            gs = got_sum[pname]
            if (gs["groups"], gs["rows"], gs["label0_rows"], gs["label1_rows"]) != (g, r, l0, l1):
                c2_ok = False
                print("[V] C2 mismatch %s/%s got=%s exp=%s" % (
                    mname, pname,
                    (gs["groups"], gs["rows"], gs["label0_rows"], gs["label1_rows"]),
                    (g, r, l0, l1)))
    check("c2_expected_table_exact", c2_ok)

    man_sum_ok = True
    for mname, got_sum in (("m1", sum_m1), ("m2", sum_m2), ("m3", sum_m3)):
        for pname in ("train", "val", "test", "excluded"):
            if man["partition"][mname + "_summary"][pname]["rows"] != got_sum[pname]["rows"]:
                man_sum_ok = False
    check("manifest_summaries_consistent", man_sum_ok)

    print("[V] npz structural checks ...", flush=True)
    rec_by_file = {rec["file"]: rec for rec in out_recs}
    for name in NPZ_FILES:
        rec = rec_by_file[name]
        members = npz_members(os.path.join(OUT_DIR, name))
        exp_members = ["M.npy", "X.npy", "ds.npy", "row_id.npy", "y.npy"] \
            if name.startswith("m3") else ["X.npy", "ds.npy", "row_id.npy", "y.npy"]
        check("npz_members_%s" % name, members == exp_members,
              "got=%s" % members)
        is_sealed = name in SEALED
        check("npz_sealed_flag_%s" % name, bool(rec.get("sealed")) == is_sealed,
              "manifest=%s" % rec.get("sealed"))
        dt_ok = True
        for member in exp_members:
            hdr, info = npy_header_and_zipinfo(os.path.join(OUT_DIR, name), member)
            if info.date_time != (1980, 1, 1, 0, 0, 0):
                dt_ok = False
            mrec = rec["arrays"][member[:-4]]
            if (np.dtype(hdr["descr"]) != np.dtype(mrec["dtype"])
                    or list(hdr["shape"]) != list(mrec["shape"])
                    or hdr["fortran_order"] is not False):
                check("npz_header_%s_%s" % (name, member), False,
                      "hdr=%s rec=%s" % (hdr, mrec))
        check("npz_timestamps_%s" % name, dt_ok)

    expected_row_ids_nsl = nsl["row_ids"]
    expected_row_ids_unsw = unsw["row_ids"]
    all_ids = np.concatenate([expected_row_ids_nsl, expected_row_ids_unsw])
    all_y = np.concatenate([nsl["y"], unsw["y"]]).astype(np.int64)
    all_ds = np.concatenate([np.full(nsl["n"], b"nsl", "S4"),
                             np.full(unsw["n"], b"unsw", "S4")])
    all_codes_svc = np.concatenate([codes_svc_nsl, codes_svc_unsw])

    for name in NON_SEALED_LOAD:
        model = name.split("_")[0]
        part = name.split("_")[1].split(".")[0]
        pc = {"train": 0, "val": 1, "test": 2}[part]
        if model == "m1":
            exp_ids = expected_row_ids_nsl[rowpart_nsl == pc]
            exp_y = nsl["y"][rowpart_nsl == pc].astype(np.int64)
        elif model == "m2":
            exp_ids = expected_row_ids_unsw[rowpart_unsw == pc]
            exp_y = unsw["y"][rowpart_unsw == pc].astype(np.int64)
        else:
            sel = np.concatenate([rowpart_nsl, rowpart_unsw]) == pc
            exp_ids = all_ids[sel]
            exp_y = all_y[sel]
        with np.load(os.path.join(OUT_DIR, name), allow_pickle=False) as z:
            got_ids = z["row_id"]
            got_y = z["y"]
            X = z["X"]
            M = z["M"] if "M" in z.files else None
            ds_col = z["ds"]
            check("npz_rowid_set_%s" % name,
                  np.array_equal(np.sort(got_ids), np.sort(exp_ids)),
                  "got=%d exp=%d" % (got_ids.size, exp_ids.size))
            if model == "m3":
                idx, valid = row_index_map(all_ids, got_ids)
                check("npz_rowid_alignment_%s" % name, bool(valid.all()))
                check("npz_y_%s" % name,
                      bool(np.array_equal(got_y, all_y[idx])),
                      "y aligned mismatch")
                check("npz_ds_%s" % name,
                      bool(np.array_equal(ds_col, all_ds[idx])))
                codes_aligned = all_codes_svc[idx]
            else:
                src_ids = expected_row_ids_nsl if model == "m1" else expected_row_ids_unsw
                src_y = nsl["y"] if model == "m1" else unsw["y"]
                idx, valid = row_index_map(src_ids, got_ids)
                check("npz_rowid_alignment_%s" % name, bool(valid.all()))
                check("npz_y_%s" % name,
                      bool(np.array_equal(got_y, src_y[idx].astype(np.int64))),
                      "y aligned mismatch")
                check("npz_ds_%s" % name,
                      bool(np.all(ds_col == (b"nsl" if model == "m1" else b"unsw"))))
            Xf = X.reshape(X.shape[0], -1)
            finite = bool(np.isfinite(X).all())
            in_range = bool(X.min() >= -1e-6 and X.max() <= 1.0 + 1e-6)
            check("npz_X_range_%s" % name, finite and in_range,
                  "min=%s max=%s" % (X.min(), X.max()))
            if model == "m1":
                check("npz_X_dtype_%s" % name, X.dtype == np.float32)
                check("npz_pad_zero_%s" % name,
                      bool(np.all(Xf[:, width_m1:] == 0.0)))
                onehot_block(Xf, 0, len(vocab_proto_nsl), pos_proto_nsl[idx],
                             "%s_proto" % name)
                onehot_block(Xf, len(vocab_proto_nsl), len(vocab_svc_nsl),
                             pos_svc_nsl[idx], "%s_service" % name)
                onehot_block(Xf, len(vocab_proto_nsl) + len(vocab_svc_nsl),
                             len(vocab_flag_nsl), pos_flag_nsl[idx],
                             "%s_flag" % name)
            elif model == "m2":
                check("npz_X_dtype_%s" % name, X.dtype == np.float32)
                check("npz_pad_zero_%s" % name,
                      bool(np.all(Xf[:, width_m2:] == 0.0)))
                off_st = len(vocab_proto_unsw)
                off_sv = off_st + len(vocab_state_unsw)
                onehot_block(Xf, 0, len(vocab_proto_unsw), pos_proto_unsw[idx],
                             "%s_proto" % name)
                onehot_block(Xf, off_st, len(vocab_state_unsw), pos_state_unsw[idx],
                             "%s_state" % name)
                onehot_block(Xf, off_sv, len(vocab_svc_unsw), pos_svc_unsw[idx],
                             "%s_service" % name)
                off_i = off_sv + len(vocab_svc_unsw) + 40
                ind_exp = unsw["ind"][idx]
                check("npz_indicators_%s" % name,
                      bool(np.array_equal(Xf[:, off_i:off_i + 3], ind_exp.astype(np.float32))))
            else:
                check("npz_X_dtype_%s" % name, X.dtype == np.float32)
                svc_vals = np.round(X[:, 11].astype(np.float64) * denom).astype(np.int64)
                check("npz_m3_service_column_%s" % name,
                      bool(np.array_equal(svc_vals, codes_aligned.astype(np.int64))),
                      "codes mismatch count=%d" % int((svc_vals != codes_aligned).sum()))
                check("npz_m3_service_range_%s" % name,
                      bool(X[:, 11].min() >= 0.0
                           and X[:, 11].max() <= 1.0 + 1e-6))
                check("npz_m3_mask_dtype_%s" % name, M.dtype == np.uint8)
                check("npz_m3_mask_values_%s" % name,
                      bool(np.isin(M, (0, 1)).all()))
                zero_ok = bool(np.count_nonzero((M == 0) & (X != 0.0)) == 0)
                check("npz_m3_mask_zero_%s" % name, zero_ok)
                is_nsl = ds_col == b"nsl"
                exp_mask = np.where(is_nsl[:, None],
                                    np.array(M3_NSL_MASK, np.uint8), 1).astype(np.uint8)
                check("npz_m3_mask_expected_%s" % name,
                      bool(np.array_equal(M, exp_mask)))

    check("m2_train_header_only",
          sha256_file(os.path.join(OUT_DIR, "m2_train.npz"))
          == rec_by_file["m2_train.npz"]["sha256"])

    rec_rep = sc["reconciliation"]
    check("stage1_boundary_vs_recon",
          sc["stage1_boundary"]["raw_pool_rows"] == NSL_ROWS_EXP + UNSW_RAW_ROWS_EXP
          and sc["stage1_boundary"]["post_boundary_rows"]
          == NSL_ROWS_EXP + UNSW_KEPT_EXP)
    check("stage2_conflicts_vs_recon",
          sc["stage2_conflicts"]["nsl"] == {"groups": 7, "rows": 14}
          and sc["stage2_conflicts"]["unsw"] == {"groups": 95, "rows": 287}
          and sc["stage2_conflicts"]["total"] == {"groups": 102, "rows": 301})
    check("stage3_effective_vs_recon",
          sc["stage3_effective"] == {"nsl": EFFECTIVE_NSL_EXP,
                                     "unsw": EFFECTIVE_UNSW_EXP,
                                     "total": EFFECTIVE_TOTAL_EXP})

    print("[V] elapsed=%.1fs" % (time.time() - t0), flush=True)
    if FAILS:
        print("VERIFY RESULT: FAIL (%d checks, %d failures)" % (NCHECKS[0], len(FAILS)))
        for f in FAILS:
            print("  FAILED: %s" % f)
        return 1
    print("VERIFY RESULT: PASS (%d checks)" % NCHECKS[0])
    print("VERIFIER SHA256: %s" % verifier_sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
