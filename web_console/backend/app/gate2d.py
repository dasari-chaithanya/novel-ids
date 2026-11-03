"""
Raw NSL-KDD / UNSW-NB15 rows  ->  the exact Gate 2D model inputs used in training.

This is a line-for-line port of the transforms in
C:\\IDS_task1_binary\\phase2_gate2d_materialized_r2\\gate2d_materialize.py
(parse_nsl_store / parse_unsw_store / build_m1 / build_m2 / build_m3), driven by the
train-fitted parameters in models/gate2d_params.json. tools/parity_check.py proves the
output is byte-identical to the materialised validation tensors.

  M1  NSL-KDD   41 native fields -> one-hot proto/service/flag + 38 scaled numerics -> (1,12,12)
  M2  UNSW-NB15 47 native fields -> one-hot proto/state/service + 40 numerics + 3 missing flags -> (1,15,15)
  M3  either    12 harmonised features + availability mask -> padded (1,9,9) [+ mask channel for B2]
"""
from __future__ import annotations
import csv
import io
import json
from pathlib import Path
import numpy as np

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
NSL_EXTRA = ["label", "difficulty"]
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
    "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "sjit", "djit", "stime", "ltime", "sintpkt", "dintpkt", "tcprtt", "synack",
    "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm"]
UNSW_EXTRA = ["attack_cat", "label"]

NSL_NUM_COLS = [0] + list(range(4, 41))                    # 38 numeric (Gate 2D C.5)
UNSW_NUM_COLS = list(range(6, 13)) + list(range(14, 47))   # 40 numeric (Gate 2D D.5)
UNSW_MARK_IDX = {37: 0, 38: 1, 39: 2}                      # blank -> missing indicator
M3_PROTOCODES = {"tcp": 0, "udp": 1, "icmp": 2, "ipv6-icmp": 2, "icmpv6": 2}
M3_PROTO_OTHER = 3
M3_FEATURES = ["flow_duration", "src_bytes", "dst_bytes", "protocol", "src_byte_rate", "dst_byte_rate",
               "total_bytes", "src_byte_ratio", "dst_byte_ratio", "src_packets", "dst_packets", "service"]


class ParseError(ValueError):
    pass


class Gate2D:
    def __init__(self, path: str | Path):
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        self.params = p
        self.classes = p["classes"]
        self.nsl_map, self.unsw_map = p["nsl_label_map"], p["unsw_label_map"]
        m1, m2, m3 = p["m1"], p["m2"], p["m3"]
        self.m1_vocab = {k: {t: i for i, t in enumerate(v)} for k, v in m1["vocabs"].items()}
        self.m1_off, self.m1_num = m1["offsets"], m1["numeric"]
        self.m2_vocab = {k: {t: i for i, t in enumerate(v)} for k, v in m2["vocabs"].items()}
        self.m2_off, self.m2_num = m2["offsets"], m2["numeric"]
        self.m2_missing = {int(k): v for k, v in m2["missing_transformed"].items()}
        self.m3_params = m3["params"]
        self.m3_code = {t: i + m3["service_policy"]["known_code_base"] for i, t in enumerate(m3["service_vocab"])}
        self.m3_missing_token = m3["service_policy"]["missing_token"]
        self.m3_missing_code = m3["service_policy"]["missing_code"]
        self.m3_unknown_code = m3["service_policy"]["unknown_code"]
        self.m3_log = set(m3["log1p_cols"])
        self.mask = {"nsl": np.array(m3["masks"]["nsl"], np.uint8), "unsw": np.array(m3["masks"]["unsw"], np.uint8)}
        # one human-readable name per occlusion group, per model input
        self.groups = {"M1": self._groups_m1(), "M2": self._groups_m2(),
                       "M3": [(n, [k]) for k, n in enumerate(M3_FEATURES)]}

    # ------------------------------------------------------------------ parsing
    def read(self, text: str):
        """CSV text (raw dataset lines, with or without a header) -> (source, token rows, labels, row numbers, notes)."""
        rows = [r for r in csv.reader(io.StringIO(text)) if r and any(c.strip() for c in r)]
        if not rows:
            raise ParseError("no rows found")
        head = [c.strip().lower() for c in rows[0]]
        notes = []
        if "protocol_type" in head or ("duration" in head and "flag" in head):
            src, idx = "nsl", self._header_index(head, NSL_COLUMNS, NSL_EXTRA)
            rows = rows[1:]
        elif "proto" in head and "sbytes" in head:
            if "srcip" not in head and "stime" not in head:
                raise ParseError("This looks like the UNSW-NB15 training-set/testing-set CSV (45 derived columns). "
                                 "The models were trained on the raw UNSW-NB15_1..4.csv records (49 columns).")
            src, idx = "unsw", self._header_index(head, UNSW_COLUMNS, UNSW_EXTRA)
            rows = rows[1:]
        else:
            n = len(rows[0])
            if n in (41, 42, 43):
                src = "nsl"
            elif n in (47, 48, 49):
                src = "unsw"
            else:
                raise ParseError(f"first row has {n} fields; expected NSL-KDD (41-43) or raw UNSW-NB15 (47-49)")
            idx = None
            notes.append(f"no header row: read as raw {'NSL-KDD' if src == 'nsl' else 'UNSW-NB15'} records")
        width = 41 if src == "nsl" else 47
        tokens, labels, line_no, errors = [], [], [], []
        for i, r in enumerate(rows):
            if idx is not None:
                feat = [r[j] if j is not None and j < len(r) else "" for j in idx["features"]]
                extra = [r[j] if j is not None and j < len(r) else None for j in idx["extra"]]
            else:
                if len(r) < width:
                    errors.append(f"row {i + 1}: {len(r)} fields, expected at least {width}")
                    continue
                feat, extra = r[:width], (r[width:] + [None, None])[:2]
            tokens.append(feat)
            labels.append(self._label(src, extra))
            line_no.append(i + 1)
        if not tokens:
            raise ParseError("; ".join(errors[:5]) or "no usable rows")
        notes += errors[:20]
        if len(errors) > 20:
            notes.append(f"... {len(errors) - 20} more malformed rows skipped")
        return src, tokens, labels, line_no, notes

    @staticmethod
    def _header_index(head, cols, extra):
        pos = {h: i for i, h in enumerate(head)}
        missing = [c for c in cols if c not in pos]
        if missing:
            raise ParseError(f"header is missing {len(missing)} required column(s): {', '.join(missing[:8])}"
                             + (" ..." if len(missing) > 8 else ""))
        return {"features": [pos[c] for c in cols], "extra": [pos.get(c) for c in extra]}

    def _label(self, src, extra):
        """Ground-truth 6-class index from the label columns, if the user supplied them; else None."""
        if src == "nsl":
            lab = extra[0]
            if lab is None:
                return None
            return self.nsl_map.get(lab.strip().lower().rstrip("."))
        cat, binary = extra
        if cat is None and binary is None:
            return None
        if cat is not None:
            c = self.unsw_map.get(cat.strip().lower())
            if c is not None:
                return c
        return 0 if (binary or "").strip() == "0" else None

    # ------------------------------------------------------------------ transforms
    @staticmethod
    def _c43(x, prm):
        """gate2d_materialize.transform_c43_column for one float64 value."""
        if prm["log1p"]:
            x = np.log1p(x)
        x = min(max(x, prm["clip_lo"]), prm["clip_hi"])
        if prm["degenerate_zero_range"]:
            return 0.0
        return (x - prm["min"]) / (prm["max"] - prm["min"])

    @staticmethod
    def _f32(tok, where):
        try:
            return float(np.float32(float(tok)))   # the materializer stores parsed values as float32
        except ValueError:
            raise ParseError(f"{where}: non-numeric value {tok!r}")

    def m1(self, toks):
        """NSL tokens -> (144,) float32 + list of unseen categorical notes."""
        T = np.zeros(144, np.float32)
        unseen = []
        for name, j, off in (("protocol_type", 1, "proto"), ("service", 2, "service"), ("flag", 3, "flag")):
            k = self.m1_vocab[name].get(toks[j])
            if k is None:
                unseen.append(f"{name}={toks[j]!r}")
            else:
                T[self.m1_off[off] + k] = 1.0
        on = self.m1_off["numeric"]
        for j, c in enumerate(NSL_NUM_COLS):
            T[on + j] = np.float32(self._c43(self._f32(toks[c], NSL_COLUMNS[c]), self.m1_num[j]))
        return T, unseen

    def m2(self, toks):
        """UNSW tokens -> (225,) float32 + list of unseen categorical notes."""
        T = np.zeros(225, np.float32)
        unseen = []
        for name, j, off in (("proto", 4, "proto"), ("state", 5, "state"), ("service", 13, "service")):
            k = self.m2_vocab[name].get(toks[j])
            if k is None:
                unseen.append(f"{name}={toks[j]!r}")
            else:
                T[self.m2_off[off] + k] = 1.0
        on, oi = self.m2_off["numeric"], self.m2_off["indicators"]
        for j, c in enumerate(UNSW_NUM_COLS):
            mi = UNSW_MARK_IDX.get(c)
            if mi is not None and toks[c].strip() == "":
                T[on + j] = np.float32(self.m2_missing[j])
                T[oi + mi] = 1.0
                continue
            T[on + j] = np.float32(self._c43(self._f32(toks[c], UNSW_COLUMNS[c]), self.m2_num[j]))
        return T, unseen

    def m3_raw(self, src, toks):
        """Harmonised 12 raw values (build_m3_raw_nsl / build_m3_raw_unsw), before scaling."""
        if src == "nsl":
            dur, sb, db = (self._f32(toks[c], NSL_COLUMNS[c]) for c in (0, 4, 5))
            proto, svc, sp, dp = toks[1], toks[2], 0.0, 0.0
        else:
            dur, sb, db = (self._f32(toks[c], UNSW_COLUMNS[c]) for c in (6, 7, 8))
            proto, svc = toks[4], toks[13]
            sp, dp = self._f32(toks[16], "spkts"), self._f32(toks[17], "dpkts")
        tot = sb + db
        s = svc.strip()
        code = self.m3_missing_code if s == self.m3_missing_token else self.m3_code.get(s, self.m3_unknown_code)
        x = [dur, sb, db, float(M3_PROTOCODES.get(proto.strip().lower(), M3_PROTO_OTHER)),
             sb / dur if dur > 0 else 0.0, db / dur if dur > 0 else 0.0, tot,
             min(max(sb / tot, 0.0), 1.0) if tot > 0 else 0.0,
             min(max(db / tot, 0.0), 1.0) if tot > 0 else 0.0, sp, dp, float(code)]
        x = np.nan_to_num(np.array(x, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(x, 0.0, None), code == self.m3_unknown_code

    def m3(self, src, toks):
        raw, unknown = self.m3_raw(src, toks)
        mask = self.mask[src]
        X = np.empty(12, np.float64)
        for k, prm in enumerate(self.m3_params):
            c = raw[k]
            if prm.get("kind") == "service_affine":
                X[k] = c / prm["denom"]
                continue
            c = min(max(c, prm["clip_lo"]), prm["clip_hi"])
            if prm["log1p"]:
                c = np.log1p(max(c, 0.0))
            X[k] = (c - prm["min"]) / prm["span"]
        X[mask == 0] = 0.0
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return X, mask.copy(), raw, ["service=%r (unseen in M3 training)" % toks[2 if src == "nsl" else 13]] if unknown else []

    def transform(self, src, tokens):
        """All rows -> {"M1"|"M2": (N,cells), "M3": (N,12), "M3_mask": (N,12)}, per-row notes, per-row raw M3 values."""
        spec_name = "M1" if src == "nsl" else "M2"
        fn = self.m1 if src == "nsl" else self.m2
        cells = 144 if src == "nsl" else 225
        n = len(tokens)
        S = np.zeros((n, cells), np.float32)
        X3 = np.zeros((n, 12), np.float32)
        M3 = np.zeros((n, 12), np.uint8)
        R3 = np.zeros((n, 12), np.float64)
        notes, ok = [], np.ones(n, bool)
        for i, t in enumerate(tokens):
            try:
                S[i], u1 = fn(t)
                X3[i], M3[i], R3[i], u3 = self.m3(src, t)
                if u1 or u3:
                    notes.append((i, "unseen category: " + ", ".join(u1 + u3)))
            except ParseError as e:
                ok[i] = False
                notes.append((i, str(e)))
        return {spec_name: S, "M3": X3, "M3_mask": M3}, R3, ok, notes

    # ------------------------------------------------------------------ occlusion groups
    def _groups_m1(self):
        o = self.m1_off
        g = [("protocol_type", list(range(o["proto"], o["service"]))),
             ("service", list(range(o["service"], o["flag"]))),
             ("flag", list(range(o["flag"], o["numeric"])))]
        g += [(NSL_COLUMNS[c], [o["numeric"] + j]) for j, c in enumerate(NSL_NUM_COLS)]
        return g

    def _groups_m2(self):
        o = self.m2_off
        g = [("proto", list(range(o["proto"], o["state"]))), ("state", list(range(o["state"], o["service"]))),
             ("service", list(range(o["service"], o["numeric"])))]
        for j, c in enumerate(UNSW_NUM_COLS):
            cells = [o["numeric"] + j] + ([o["indicators"] + UNSW_MARK_IDX[c]] if c in UNSW_MARK_IDX else [])
            g.append((UNSW_COLUMNS[c], cells))
        return g
