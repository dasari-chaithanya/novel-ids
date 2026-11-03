#!/usr/bin/env python
# Gate 2D materializer, run r2 (Task 1 binary: NSL-KDD + UNSW-NB15 dev only).
# Authorized 2026-10-19 under Gate 2D. Implements the owner-approved B1/B2/B3
# decisions recorded in gate2d_specification.md v1.1 (same directory); B2 uses
# the owner-confirmed full 16-byte digest (unsigned BE int modulo 100).
# Frozen key serialization = Phase 1 spec section F.1; the Phase 1 spec and the
# Gate 2B materializer are immutable parents whose hashes are re-verified at
# run time.
# Fail-closed design: T08 must pass before any raw-data stage; the materialize
# stage refuses to write unless all pre-write validation gates pass.
# Protected assets (never read, enumerate, or touch): ids-mtran-web tree,
# KDDTest+.txt, sealed V2 test artifacts, any .pt/.pth/.joblib files.
# Raw inputs are read-only inputs; no training and no GPU use in this script.

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time

import numpy as np

SPEC_PATH = r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2\gate2d_specification.md"
PARENT_PHASE1_SPEC = r"C:\IDS_task1_binary\phase1_design_20261019\phase1_design_spec.md"
PARENT_PHASE1_SPEC_SHA256 = "f58e96b2c5a5973a71d97f1645963d3b4320b60d4bbb5f6f5d2f0022349093be"
PARENT_GATE2B_SCRIPT = r"C:\IDS_task1_binary\phase2_materialization_20261019\gate2b_materialize.py"
PARENT_GATE2B_SCRIPT_SHA256 = "32e6521ddc14787ef64a1a3ab83b65a896630aa741357bbe6103694ca0f81705"
OUT_DIR = r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2"
PARTITION_SEED = 42
PARTITION_SEED_ASCII = b"42"

STOP_T08 = "GATE 2D BLOCKED \u2014 T08 KEY CONTRACT NOT VALIDATED"
STOP_INPUT = "GATE 2D BLOCKED \u2014 INPUT HASH MISMATCH"
STOP_RECON = "GATE 2D BLOCKED \u2014 RECONCILIATION MISMATCH"
STOP_PARENT = "GATE 2D BLOCKED \u2014 PARENT ARTIFACT HASH MISMATCH"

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

# ---------------------------------------------------------------------------
# Frozen key contract (spec section F.1)
# digest input = ASCII tag (no length prefix) || u32-LE field count ||
#               (u32-LE UTF-8 byte length || UTF-8 token bytes) per field
# BLAKE2b digest_size=16; logged group identifiers = lowercase hex.
# Expected values below were derived independently (separate streaming-hash
# derivation plus a hand-assembled hex check for T08-01), not by this script.
# ---------------------------------------------------------------------------

def dataset_group_key(tag, fields):
    parts = [tag.encode("ascii"), struct.pack("<I", len(fields))]
    for token in fields:
        token_bytes = token.encode("utf-8")
        parts.append(struct.pack("<I", len(token_bytes)))
        parts.append(token_bytes)
    return hashlib.blake2b(b"".join(parts), digest_size=16).digest()


def dataset_group_id(tag, fields):
    return dataset_group_key(tag, fields).hex()


def partition_order_key(group_key_16):
    return hashlib.blake2b(PARTITION_SEED_ASCII + group_key_16, digest_size=16).digest()


T08_VECTORS = [
    {"id": "T08-01", "category": "empty_fields", "tag": "nsl", "fields": [""],
     "expected": "786f953b45b2c076adfc0019788e1ba9"},
    {"id": "T08-02", "category": "empty_fields", "tag": "unsw", "fields": ["", "", ""],
     "expected": "16c468ea35cac532ff976ba0c85c99fc"},
    {"id": "T08-03", "category": "empty_fields", "tag": "nsl", "fields": [],
     "expected": "45cde5e19948ef0447fa21115f0baefe"},
    {"id": "T08-04", "category": "empty_fields", "tag": "unsw", "fields": [" "],
     "expected": "f3f9e42666ef806373fbf2e9c11b4f9a"},
    {"id": "T08-05", "category": "multibyte_utf8", "tag": "unsw",
     "fields": ["caf\u00e9", "\u65e5\u672c\u8a9e"],
     "expected": "a57ad8b44a7b3b11df078da962036ec4"},
    {"id": "T08-06", "category": "byte_encodings", "tag": "nsl", "fields": ["\u00e9"],
     "expected": "134f3af4b622efad0d3ef8099a5fdc71"},
    {"id": "T08-07", "category": "byte_encodings", "tag": "nsl", "fields": ["e\u0301"],
     "expected": "2189d96c2d01c2ff4130a76835de618b"},
    {"id": "T08-08", "category": "byte_encodings", "tag": "nsl", "fields": ["\U0001D11E"],
     "expected": "7b5577d3efe07ea2aa4b51826ddee791"},
    {"id": "T08-09", "category": "length_boundaries", "tag": "nsl", "fields": ["a" * 255],
     "expected": "36586c7c1ef8d1491a728c0a31d05061"},
    {"id": "T08-10", "category": "length_boundaries", "tag": "nsl", "fields": ["b" * 256],
     "expected": "ba37c3ddde7e97c0c1ad11071cad9a8f"},
    {"id": "T08-11", "category": "length_boundaries", "tag": "unsw", "fields": ["c" * 65536],
     "expected": "f90fc09b3c0baeeeb2b5d8582d7e2510"},
    {"id": "T08-12", "category": "tag_bytes", "tag": "nsl", "fields": ["1", "2", "3"],
     "expected": "e26d707cf8151a1d6022785b66d15fe5"},
    {"id": "T08-13", "category": "cross_dataset_separation", "tag": "unsw", "fields": ["1", "2", "3"],
     "expected": "8b5ff2dced166b7166ba3a273852de38"},
    {"id": "T08-14", "category": "prefix_ambiguity", "tag": "nsl", "fields": ["ab", "c"],
     "expected": "5c441982db7afc83accaee4ebaa19ab8"},
    {"id": "T08-15", "category": "prefix_ambiguity", "tag": "nsl", "fields": ["a", "bc"],
     "expected": "45566998e801c1ebccdffbc348fd3f37"},
    {"id": "T08-16", "category": "field_order", "tag": "nsl", "fields": ["tcp", "3"],
     "expected": "e63d5f763a3c130d3d8eeeae679c1f6d"},
    {"id": "T08-17", "category": "field_order", "tag": "nsl", "fields": ["3", "tcp"],
     "expected": "fab79e6894e22c260446c7b3997e6214"},
    {"id": "T08-18", "category": "serialized_example", "tag": "nsl",
     "fields": ["0", "tcp", "http", "0", "0", "0", "0", "1", "1", "0", "0", "0"],
     "expected": "5074f3cadfe04dd49c26595b7f8aecfa"},
    {"id": "T08-19", "category": "serialized_example", "tag": "unsw",
     "fields": ["0.000000", "0", "0", "tcp", "-", "0", "0", "9", "2.0", "0.5", "0.5", "3"],
     "expected": "08204a4ee42994c9009ac01576f0fd45"},
    {"id": "T08-20", "category": "repeatability", "tag": "nsl",
     "fields": ["repeat", "check", "42"],
     "expected": "0d4474c09447fad9e0536847744855f2"},
]

T08_DISTINCT_PAIRS = [
    ("T08-06", "T08-07"),
    ("T08-14", "T08-15"),
    ("T08-16", "T08-17"),
    ("T08-12", "T08-13"),
    ("T08-03", "T08-04"),
]


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def run_t08(verbose=True):
    failures = []
    by_id = {}
    for vec in T08_VECTORS:
        got = dataset_group_id(vec["tag"], vec["fields"])
        by_id[vec["id"]] = got
        if got != vec["expected"]:
            failures.append((vec["id"], "digest_mismatch", vec["expected"], got))
        got2 = dataset_group_id(vec["tag"], vec["fields"])
        if got2 != got:
            failures.append((vec["id"], "repeatability_mismatch", got, got2))
    for a, b in T08_DISTINCT_PAIRS:
        if by_id[a] == by_id[b]:
            failures.append((a + "/" + b, "distinctness_violation", by_id[a], by_id[b]))
    categories = sorted(set(v["category"] for v in T08_VECTORS))
    if len(categories) != 10:
        failures.append(("categories", "category_count", 10, len(categories)))
    if verbose:
        for vec in T08_VECTORS:
            status = "PASS" if by_id[vec["id"]] == vec["expected"] else "FAIL"
            print("%s %s [%s] expected=%s got=%s" % (
                vec["id"], status, vec["category"], vec["expected"], by_id[vec["id"]]))
        naive_a = hashlib.blake2b("".join(["ab", "c"]).encode("utf-8"), digest_size=16).hexdigest()
        naive_b = hashlib.blake2b("".join(["a", "bc"]).encode("utf-8"), digest_size=16).hexdigest()
        print("INFO naive-concat rationale: ab|c vs a|bc collide under plain concatenation: %s"
              % (naive_a == naive_b))
    if failures:
        for item in failures:
            print("FAIL %s %s expected=%s got=%s" % item)
        print(STOP_T08)
        return failures
    print("T08 RESULT: PASS (%d/%d vectors, %d categories)"
          % (len(T08_VECTORS), len(T08_VECTORS), len(categories)))
    return []


def verify_parents():
    p1 = file_sha256(PARENT_PHASE1_SPEC)
    ok1 = p1 == PARENT_PHASE1_SPEC_SHA256
    print("PARENT_PHASE1_SPEC sha256=%s expected=%s status=%s"
          % (p1, PARENT_PHASE1_SPEC_SHA256, "OK" if ok1 else "MISMATCH"))
    g2b = file_sha256(PARENT_GATE2B_SCRIPT)
    ok2 = g2b == PARENT_GATE2B_SCRIPT_SHA256
    print("PARENT_GATE2B_SCRIPT sha256=%s expected=%s status=%s"
          % (g2b, PARENT_GATE2B_SCRIPT_SHA256, "OK" if ok2 else "MISMATCH"))
    return ok1 and ok2


# ---------------------------------------------------------------------------
# Phase 5: read-only reconciliation (plan mode).
# Expected values: frozen spec sections B/F (verified table), the Gate 2A
# read-only recount, and the approved Phase 0 label CSV (read at runtime).
# No files are written by plan mode; raw inputs are only read.
# ---------------------------------------------------------------------------

PHASE0_CSV = r"C:\IDS_task1_binary\phase0_audit_20261019_r2\phase0_label_mapping.csv"
NSL_INPUT = RAW_INPUTS[0]

NSL_TAXO = {
    "normal": 0,
    "neptune": 1, "smurf": 1, "pod": 1, "teardrop": 1, "land": 1, "back": 1,
    "apache2": 1, "udpstorm": 1, "processtable": 1, "mailbomb": 1, "worm": 1,
    "ipsweep": 2, "nmap": 2, "portsweep": 2, "satan": 2, "mscan": 2, "saint": 2,
    "buffer_overflow": 3, "ftp_write": 3, "guess_passwd": 3, "httptunnel": 3,
    "imap": 3, "loadmodule": 3, "multihop": 3, "named": 3, "perl": 3, "phf": 3,
    "ps": 3, "rootkit": 3, "sendmail": 3, "snmpgetattack": 3, "snmpguess": 3,
    "spy": 3, "sqlattack": 3, "warezclient": 3, "warezmaster": 3, "xlock": 3,
    "xsnoop": 3, "xterm": 3,
}

UNSW_CAT_TAXO = {
    "": 0, "normal": 0, "benign": 0,
    "dos": 1,
    "reconnaissance": 2, "analysis": 2,
    "exploits": 3, "shellcode": 3, "worms": 3,
    "backdoor": 4, "backdoors": 4,
    "generic": 5, "fuzzers": 5,
}

RECON = {
    "nsl_rows": 125973,
    "nsl_distinct_tuples": 125957,
    "nsl_dup_groups": 15,
    "nsl_dup_rows": 31,
    "nsl_excess": 16,
    "nsl_dup_sizes": {2: 14, 3: 1},
    "nsl_binconf_groups": 7,
    "nsl_binconf_rows": 14,
    "nsl_multionly_groups": 8,
    "nsl_multionly_rows": 17,
    "unsw_rows": 2540047,
    "unsw_shard_rows": [700001, 700001, 700001, 440044],
    "unsw_distinct_tuples": 2046657,
    "unsw_dup_groups": 85658,
    "unsw_dup_rows": 579048,
    "unsw_excess": 493390,
    "unsw_shard_tuples": [(639311, 32355, 93045), (633267, 14749, 81483),
                          (471062, 23423, 252362), (303021, 15129, 152152)],
    "unsw_shard_lines": [(640788, 33306, 92519), (636753, 15241, 78489),
                         (475158, 24034, 248877), (306719, 15627, 148952)],
    "unsw_pooled_distinct_lines": 2059414,
    "unsw_pooled_line_excess": 480633,
    "unsw_binconf_groups": 95,
    "unsw_binconf_rows": 287,
    "unsw_catconf_groups": 2346,
    "unsw_catconf_rows": 40609,
    "unsw_multionly_groups": 2251,
    "unsw_multionly_rows": 40322,
    "unsw_raw_cat_spellings": 14,
    "boundary_pairs": 3,
    "boundary_shard_pairs": {(1, 2): 1, (2, 3): 1, (3, 4): 1},
    "shared_line_pairs": {(1, 2): 1, (2, 3): 2, (3, 4): 1},
    "cross_shard_groups": 4,
    "cross_shard_rows": 25,
    # Recount 19-row group identifiers: line-identity digest = BLAKE2b-128 of
    # the shared raw line bytes (recount cross-shard line detection); the
    # frozen section F.1 group key for the same group is recorded separately.
    "cross19_line_digest": "3bb980719ec0697156d204817510e14f",
    "cross19_group_key_hex": "31f5d32c1803f85d8b6521bb005e4553",
    "cross19_rows": 19,
    "blank_col37_empty": 1348145,
    "blank_col38_empty": 1429879,
    "blank_col39_space": 1429879,
    "crosstab_both": 1325180,
    "crosstab_ct_only": 22965,
    "crosstab_ftp_only": 104699,
    "crosstab_neither_p24": 387202,
    "pooled_neither": 1087203,
    "coupling_violations": 0,
    "isftp": {0: 1066593, 1: 43389, 2: 30, 4: 156, "missing": 1429879, "other": 0},
    "ctcmd_allowed": {0, 1, 2, 3, 4, 5, 6, 8},
    "raw_pool_total": 2666020,
    "post_boundary_total": 2666017,
    "conflict_groups_total": 102,
    "conflict_rows_total": 301,
    "effective_total": 2665716,
    "effective_nsl": 125959,
    "effective_unsw": 2539757,
}


STOP_WRITE = "GATE 2D BLOCKED \u2014 PRE-WRITE GATE FAILURE"

OUTPUT_FILES = [
    "m1_train.npz", "m1_val.npz", "m1_test.npz",
    "m2_train.npz", "m2_val.npz", "m2_test.npz",
    "m3_train.npz", "m3_val.npz", "m3_test.npz",
    "group_registry.csv", "excluded_groups.csv", "stage_counts.json",
    "materialization_report.md", "manifest.json", "sha256.txt",
]

# Owner-approved read-only sources behind the frozen contracts (M3 definitions
# were extracted from these under explicit owner approvals on 2026-10-19).
# Re-verified at materialize time; any drift blocks the run (fail-closed).
APPROVED_SOURCES = [
    ("phase1_design_spec.md", PARENT_PHASE1_SPEC, PARENT_PHASE1_SPEC_SHA256),
    ("gate2b_materialize.py", PARENT_GATE2B_SCRIPT, PARENT_GATE2B_SCRIPT_SHA256),
    ("V2_SPECIFICATION.md", r"D:\AI_projects\cyber\IDS\V2_SPECIFICATION.md",
     "6c7281782223965e4b92f7340a96ad7dee0d8a5e542684a6fc606ba09a5d00d4"),
    ("V2_SOURCE_LABEL_MAPPING.md", r"D:\AI_projects\cyber\IDS\V2_SOURCE_LABEL_MAPPING.md",
     "3419562d6c369944be31a12b7b9d4f0d934ca387f374f036c5c0d164d9ed4228"),
    ("phase0_label_mapping.csv", PHASE0_CSV,
     "b8e1902425a1e733e0e04798cdd88310f0a12d7755572578e6c5fcbb271756b8"),
    ("phase0_schema_feasibility.md",
     r"C:\IDS_task1_binary\phase0_audit_20261019_r2\phase0_schema_feasibility.md",
     "3bf3f658e7216be41f2052475075588231040e5d957cc5fc6179796e6434b3ca"),
    ("phase0_report.md", r"C:\IDS_task1_binary\phase0_audit_20261019_r2\phase0_report.md",
     "6a4b6335d0e65ffa71050e61b86c39a0c4516b4662dbbfa3c8d53c0ea450100e"),
    ("STEP3_SPLIT_PREPROCESSING_REPORT.md",
     r"D:\AI_projects\cyber\IDS\STEP3_SPLIT_PREPROCESSING_REPORT.md",
     "114600e82e8da8bd759c7b309841ba8d7d41ebb233390d62264888db98f87734"),
    ("cross_dataset_pipeline.py",
     r"D:\AI_projects\cyber\IDS\cross_dataset\cross_dataset_pipeline.py",
     "c505439d484ee5377537694cf562db7ccc80c68dc8bfdaf5f51ca02864762c7d"),
    ("step3_preprocessing_config.json",
     r"D:\AI_projects\cyber\IDS\step3_preprocessing_config.json",
     "033362fe7eb70c160dbdde41a063eb13ee54d468202de06ca89ffb6eb308f3ce"),
]

# --- Phase 6 layout constants (frozen spec sections C.5, D.5, E) ---
NSL_NUM_COLS = [0] + list(range(4, 41))                    # 38 numeric, C.5
UNSW_NUM_COLS = list(range(6, 13)) + list(range(14, 47))   # 40 numeric, D.5
UNSW_MARKERS = {37: "", 38: "", 39: " "}                   # D.3 exact markers
UNSW_MARK_IDX = {37: 0, 38: 1, 39: 2}                      # indicator order
M1_PROTO_CANON, M1_SERVICE_CANON, M1_FLAG_CANON = 3, 70, 11
M1_NUM, M1_GRID, M1_SIDE = 38, 144, 12
M2_PROTO_CANON, M2_STATE_CANON, M2_SERVICE_CANON = 135, 16, 13
M2_NUM, M2_IND, M2_GRID, M2_SIDE = 40, 3, 225, 15

# --- M3 harmonization / Config C pipeline (owner-confirmed definitions) ---
M3_PROTOCODES = {"tcp": 0, "udp": 1, "icmp": 2, "ipv6-icmp": 2, "icmpv6": 2}
M3_PROTO_OTHER = 3
M3_LOG_COLS = (0, 1, 2, 4, 5, 6, 9, 10)
M3_NSL_MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1]
SERVICE_UNKNOWN_CODE = 0
SERVICE_MISSING_CODE = 1
SERVICE_KNOWN_CODE_BASE = 2
SERVICE_MISSING_TOKEN = "<missing>"
M3_FEATURE_NAMES = ["flow_duration", "src_bytes", "dst_bytes", "protocol",
                    "src_byte_rate", "dst_byte_rate", "total_bytes",
                    "src_byte_ratio", "dst_byte_ratio", "src_packets",
                    "dst_packets", "service"]

PART_TRAIN, PART_VAL, PART_TEST, PART_EXCLUDED = 0, 1, 2, 255
PART_NAMES = {0: "train", 1: "val", 2: "test", 255: "excluded"}
PART_FROM_NAME = {"train": 0, "val": 1, "test": 2, "excluded": 255}
SMALL_GROUP_ROWS = 30

M1_DEGENERATE_CANON = ["num_outbound_cmds"]


def pc(mask):
    return bin(mask).count("1")


def load_phase0_csv():
    nsl = {}
    unsw_cat = {}
    unsw_label = {}
    with open(PHASE0_CSV, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for row in reader:
            if not row:
                continue
            if len(row) < 7:
                raise AssertionError("phase0 csv short row: %r" % (row,))
            dataset, field, value, status = row[0], row[1], row[2], row[5]
            count = int(row[6])
            if dataset == "NSL-KDD" and field == "label_col41" and status == "verified_observed_train":
                nsl[value] = count
            elif dataset == "UNSW-NB15" and field == "attack_cat_col48_0based_47" and status == "verified_observed_all_shards":
                key = "" if value == "<empty>" else value
                unsw_cat[key] = count
            elif dataset == "UNSW-NB15" and field == "label_col49_0based_48" and status == "verified_observed_all_shards":
                unsw_label[value] = count
    return {"nsl": nsl, "unsw_cat": unsw_cat, "unsw_label": unsw_label}


def scan_nsl(path):
    print("[PLAN] reading NSL-KDD: %s" % path, flush=True)
    with open(path, "rb") as fh:
        data = fh.read()
    pieces = data.split(b"\n")
    if pieces and pieces[-1] == b"":
        pieces.pop()
    labels = {}
    unknown = set()
    groups = {}
    line_counts = {}
    lab_index = {}
    rows = 0
    for ridx, raw in enumerate(pieces):
        if b"\r" in raw:
            raise AssertionError("NSL row %d contains CR" % ridx)
        tokens = raw.decode("utf-8").split(",")
        if len(tokens) != 43:
            raise AssertionError("NSL row %d has %d fields" % (ridx, len(tokens)))
        rows += 1
        label = tokens[41]
        labels[label] = labels.get(label, 0) + 1
        if label not in NSL_TAXO:
            unknown.add(label)
        li = lab_index.get(label)
        if li is None:
            li = len(lab_index)
            lab_index[label] = li
        binmask = 1 if label == "normal" else 2
        key = dataset_group_key("nsl", tokens[0:41])
        g = groups.get(key)
        if g is None:
            groups[key] = [1, binmask, 1 << li]
        else:
            g[0] += 1
            g[1] |= binmask
            g[2] |= (1 << li)
        lh = hashlib.sha256(raw).digest()
        line_counts[lh] = line_counts.get(lh, 0) + 1
    dup_rows = sum(v[0] for v in groups.values() if v[0] > 1)
    dup_groups = sum(1 for v in groups.values() if v[0] > 1)
    sizes = {}
    for v in groups.values():
        if v[0] > 1:
            sizes[v[0]] = sizes.get(v[0], 0) + 1
    binconf = [v for v in groups.values() if v[1] == 3]
    multionly = [v for v in groups.values() if v[1] != 3 and pc(v[2]) >= 2]
    line_dupg = sum(1 for c in line_counts.values() if c > 1)
    line_dupr = sum(c for c in line_counts.values() if c > 1)
    print("[PLAN] nsl rows=%d distinct_tuples=%d dupg=%d dupr=%d binconf=%d/%d multionly=%d/%d line_dup=%d/%d"
          % (rows, len(groups), dup_groups, dup_rows, len(binconf),
             sum(v[0] for v in binconf), len(multionly),
             sum(v[0] for v in multionly), line_dupg, line_dupr), flush=True)
    return {"rows": rows, "labels": labels, "unknown": unknown,
            "groups": len(groups), "dup_groups": dup_groups, "dup_rows": dup_rows,
            "excess": dup_rows - dup_groups, "sizes": sizes,
            "binconf_groups": len(binconf), "binconf_rows": sum(v[0] for v in binconf),
            "multionly_groups": len(multionly), "multionly_rows": sum(v[0] for v in multionly),
            "line_dup_groups": line_dupg, "line_dup_rows": line_dupr}


def scan_unsw(inputs):
    print("[PLAN] reading UNSW-NB15 shards", flush=True)
    groupdict = {}
    pooled_lines = set()
    catnorm_codes = {}
    catraw_codes = {}
    catraw_counts = {}
    catnorm_counts = {}
    label_counts = {"0": 0, "1": 0}
    alias_rows = 0
    disagree = 0
    unknown_cat = set()
    pool = {"ct37": 0, "ct38": 0, "ct39": 0, "both": 0, "ct_only": 0,
            "ftp_only": 0, "neither": 0, "coupling": 0}
    isftp = {0: 0, 1: 0, 2: 0, 4: 0, "missing": 0, "other": 0}
    ctcmd_counts = {}
    ctcmd_other = 0
    shards = []
    for spec in inputs:
        with open(spec["path"], "rb") as fh:
            data = fh.read()
        pieces = data.split(b"\r\n")
        if pieces and pieces[-1] == b"":
            pieces.pop()
        sh = {"file_id": spec["file_id"], "rows": 0, "distinct_lines": 0,
              "line_dup_groups": 0, "line_dup_rows": 0, "tuple_distinct": 0,
              "tuple_dup_groups": 0, "tuple_dup_rows": 0, "ct37": 0, "ct38": 0,
              "ct39": 0, "both": 0, "ct_only": 0, "ftp_only": 0, "neither": 0}
        local = {}
        ldict = {}
        for ridx, raw in enumerate(pieces):
            if b"\n" in raw:
                raise AssertionError("unsw p%d row %d contains LF" % (spec["file_id"], ridx))
            tokens = raw.decode("utf-8").split(",")
            if len(tokens) != 49:
                raise AssertionError("unsw p%d row %d has %d fields"
                                     % (spec["file_id"], ridx, len(tokens)))
            sh["rows"] += 1
            key = dataset_group_key("unsw", tokens[4:47])
            lab = tokens[48]
            if lab == "0":
                lb = 1
            elif lab == "1":
                lb = 2
            else:
                raise AssertionError("unsw p%d row %d label=%r" % (spec["file_id"], ridx, lab))
            label_counts[lab] += 1
            cn = tokens[47].strip().lower()
            if cn not in UNSW_CAT_TAXO:
                unknown_cat.add(cn)
            ci = catnorm_codes.get(cn)
            if ci is None:
                ci = len(catnorm_codes)
                catnorm_codes[cn] = ci
            catnorm_counts[cn] = catnorm_counts.get(cn, 0) + 1
            rawcat = tokens[47]
            catraw_counts[rawcat] = catraw_counts.get(rawcat, 0) + 1
            ri = catraw_codes.get(rawcat)
            if ri is None:
                ri = len(catraw_codes)
                catraw_codes[rawcat] = ri
            if cn in ("normal", "benign"):
                alias_rows += 1
            if (cn == "") != (lab == "0"):
                disagree += 1
            g = groupdict.get(key)
            if g is None:
                groupdict[key] = [1, lb, 1 << ci, 1 << ri, 1 << spec["file_id"]]
            else:
                g[0] += 1
                g[1] |= lb
                g[2] |= (1 << ci)
                g[3] |= (1 << ri)
                g[4] |= (1 << spec["file_id"])
            local[key] = local.get(key, 0) + 1
            c37, c38, c39 = tokens[37], tokens[38], tokens[39]
            b37 = (c37 == "")
            b38 = (c38 == "")
            b39 = (c39 == " ")
            if b37:
                sh["ct37"] += 1
                pool["ct37"] += 1
            if b38:
                sh["ct38"] += 1
                pool["ct38"] += 1
            if b39:
                sh["ct39"] += 1
                pool["ct39"] += 1
            if b37 and b38:
                sh["both"] += 1
                pool["both"] += 1
            elif b37 and not b38:
                sh["ct_only"] += 1
                pool["ct_only"] += 1
            elif b38 and not b37:
                sh["ftp_only"] += 1
                pool["ftp_only"] += 1
            else:
                sh["neither"] += 1
                pool["neither"] += 1
            if b38 != b39:
                pool["coupling"] += 1
            if b38:
                isftp["missing"] += 1
            else:
                try:
                    v = int(c38)
                except ValueError:
                    v = -999
                if v in (0, 1, 2, 4):
                    isftp[v] += 1
                else:
                    isftp["other"] += 1
            if not b39:
                try:
                    v39 = int(c39)
                    ctcmd_counts[v39] = ctcmd_counts.get(v39, 0) + 1
                except ValueError:
                    ctcmd_other += 1
            lh = hashlib.sha256(raw).digest()
            ldict[lh] = ldict.get(lh, 0) + 1
            pooled_lines.add(lh)
        sh["distinct_lines"] = len(ldict)
        sh["line_dup_groups"] = sum(1 for c in ldict.values() if c > 1)
        sh["line_dup_rows"] = sum(c for c in ldict.values() if c > 1)
        sh["tuple_distinct"] = len(local)
        sh["tuple_dup_groups"] = sum(1 for c in local.values() if c > 1)
        sh["tuple_dup_rows"] = sum(c for c in local.values() if c > 1)
        shards.append(sh)
        print("[PLAN] unsw p%d rows=%d distinct_lines=%d line_dupg=%d line_dupr=%d tuple_distinct=%d tuple_dupg=%d tuple_dupr=%d"
              % (sh["file_id"], sh["rows"], sh["distinct_lines"], sh["line_dup_groups"],
                 sh["line_dup_rows"], sh["tuple_distinct"], sh["tuple_dup_groups"],
                 sh["tuple_dup_rows"]), flush=True)
    dup_rows_g = sum(v[0] for v in groupdict.values() if v[0] > 1)
    dup_groups_g = sum(1 for v in groupdict.values() if v[0] > 1)
    conflict_keys = [k for k, v in groupdict.items() if v[1] == 3]
    cross_keys = [k for k, v in groupdict.items() if pc(v[4]) >= 2]
    catconf_norm = [v for v in groupdict.values() if pc(v[2]) >= 2]
    catconf_raw = [v for v in groupdict.values() if pc(v[3]) >= 2]
    multionly_norm = [v for v in catconf_norm if v[1] != 3]
    multionly_raw = [v for v in catconf_raw if v[1] != 3]
    total_rows = sum(sh["rows"] for sh in shards)
    conflict_rows = sum(v[0] for v in groupdict.values() if v[1] == 3)
    pooled_excess = total_rows - len(pooled_lines)
    print("[PLAN] unsw pooled distinct_tuples=%d dupg=%d dupr=%d binconf=%d/%d cross_groups=%d pooled_lines=%d line_excess=%d"
          % (len(groupdict), dup_groups_g, dup_rows_g, len(conflict_keys),
             sum(v[0] for v in groupdict.values() if v[1] == 3),
             len(cross_keys), len(pooled_lines), pooled_excess), flush=True)
    return {"shards": shards, "rows": total_rows, "groups": len(groupdict),
            "dup_groups": dup_groups_g, "dup_rows": dup_rows_g,
            "excess": dup_rows_g - dup_groups_g,
            "conflict_keys": conflict_keys, "conflict_rows": conflict_rows,
            "cross_keys": cross_keys,
            "catconf_norm_groups": len(catconf_norm),
            "catconf_norm_rows": sum(v[0] for v in catconf_norm),
            "catconf_raw_groups": len(catconf_raw),
            "catconf_raw_rows": sum(v[0] for v in catconf_raw),
            "multionly_norm_groups": len(multionly_norm),
            "multionly_norm_rows": sum(v[0] for v in multionly_norm),
            "multionly_raw_groups": len(multionly_raw),
            "multionly_raw_rows": sum(v[0] for v in multionly_raw),
            "pooled_lines": len(pooled_lines), "pooled_excess": pooled_excess,
            "label_counts": label_counts, "catnorm_counts": catnorm_counts,
            "catraw_counts": catraw_counts, "alias_rows": alias_rows,
            "disagree": disagree, "unknown_cat": unknown_cat, "pool": pool,
            "isftp": isftp, "ctcmd_counts": ctcmd_counts, "ctcmd_other": ctcmd_other}


def collect_members(inputs, keys):
    members = {}
    for spec in inputs:
        with open(spec["path"], "rb") as fh:
            data = fh.read()
        pieces = data.split(b"\r\n")
        if pieces and pieces[-1] == b"":
            pieces.pop()
        for ridx, raw in enumerate(pieces):
            toks = raw.decode("utf-8").split(",")
            key = dataset_group_key("unsw", toks[4:47])
            if key in keys:
                members.setdefault(key, []).append(
                    (spec["file_id"], ridx, toks[48], toks[47], raw))
    return members


def run_recon_checks(nsl, su, exp, inputs):
    checks = []

    def check(name, expected, actual):
        checks.append((name, expected, actual, expected == actual))

    check("nsl_rows", RECON["nsl_rows"], nsl["rows"])
    check("nsl_label_counts", exp["nsl"], nsl["labels"])
    check("nsl_unknown_labels", set(), nsl["unknown"])
    check("nsl_label0", 67343, nsl["labels"].get("normal"))
    check("nsl_label1", 58630, nsl["rows"] - (nsl["labels"].get("normal") or 0))
    check("nsl_distinct_tuples", RECON["nsl_distinct_tuples"], nsl["groups"])
    check("nsl_dup_groups", RECON["nsl_dup_groups"], nsl["dup_groups"])
    check("nsl_dup_rows", RECON["nsl_dup_rows"], nsl["dup_rows"])
    check("nsl_excess", RECON["nsl_excess"], nsl["excess"])
    check("nsl_dup_sizes", RECON["nsl_dup_sizes"], nsl["sizes"])
    check("nsl_binconf", (RECON["nsl_binconf_groups"], RECON["nsl_binconf_rows"]),
          (nsl["binconf_groups"], nsl["binconf_rows"]))
    check("nsl_multionly", (RECON["nsl_multionly_groups"], RECON["nsl_multionly_rows"]),
          (nsl["multionly_groups"], nsl["multionly_rows"]))
    check("nsl_line_dups", (0, 0), (nsl["line_dup_groups"], nsl["line_dup_rows"]))

    check("unsw_rows", RECON["unsw_rows"], su["rows"])
    check("unsw_shard_rows", RECON["unsw_shard_rows"], [s["rows"] for s in su["shards"]])
    check("unsw_label_counts", exp["unsw_label"], su["label_counts"])
    check("unsw_catnorm_counts", exp["unsw_cat"], su["catnorm_counts"])
    check("unsw_unknown_cats", set(), su["unknown_cat"])
    check("unsw_alias_rows", 0, su["alias_rows"])
    check("unsw_cat_label_disagreements", 0, su["disagree"])
    check("unsw_distinct_tuples", RECON["unsw_distinct_tuples"], su["groups"])
    check("unsw_dup_groups", RECON["unsw_dup_groups"], su["dup_groups"])
    check("unsw_dup_rows", RECON["unsw_dup_rows"], su["dup_rows"])
    check("unsw_excess", RECON["unsw_excess"], su["excess"])
    check("unsw_shard_tuples", RECON["unsw_shard_tuples"],
          [(s["tuple_distinct"], s["tuple_dup_groups"], s["tuple_dup_rows"]) for s in su["shards"]])
    check("unsw_shard_lines", RECON["unsw_shard_lines"],
          [(s["distinct_lines"], s["line_dup_groups"], s["line_dup_rows"]) for s in su["shards"]])
    check("unsw_pooled_distinct_lines", RECON["unsw_pooled_distinct_lines"], su["pooled_lines"])
    check("unsw_pooled_line_excess", RECON["unsw_pooled_line_excess"], su["pooled_excess"])
    check("unsw_binconf", (RECON["unsw_binconf_groups"], RECON["unsw_binconf_rows"]),
          (len(su["conflict_keys"]), su["conflict_rows"]))
    check("unsw_raw_cat_spellings", RECON["unsw_raw_cat_spellings"], len(su["catraw_counts"]))

    target = (RECON["unsw_catconf_groups"], RECON["unsw_catconf_rows"],
              RECON["unsw_multionly_groups"], RECON["unsw_multionly_rows"])
    norm_stats = (su["catconf_norm_groups"], su["catconf_norm_rows"],
                  su["multionly_norm_groups"], su["multionly_norm_rows"])
    raw_stats = (su["catconf_raw_groups"], su["catconf_raw_rows"],
                 su["multionly_raw_groups"], su["multionly_raw_rows"])
    basis = None
    if norm_stats == target:
        basis = "normalized(strip+lower)"
    elif raw_stats == target:
        basis = "raw-exact"
    print("[RECON] catconf normalized=%r raw=%r target=%r basis=%s"
          % (norm_stats, raw_stats, target, basis), flush=True)
    check("unsw_catconf_basis", True, basis is not None)

    check("unsw_blank_col37_empty", RECON["blank_col37_empty"], su["pool"]["ct37"])
    check("unsw_blank_col38_empty", RECON["blank_col38_empty"], su["pool"]["ct38"])
    check("unsw_blank_col39_space", RECON["blank_col39_space"], su["pool"]["ct39"])
    check("unsw_crosstab_both", RECON["crosstab_both"], su["pool"]["both"])
    check("unsw_crosstab_ct_only", RECON["crosstab_ct_only"], su["pool"]["ct_only"])
    check("unsw_crosstab_ftp_only", RECON["crosstab_ftp_only"], su["pool"]["ftp_only"])
    check("unsw_p1_no_missingness", (0, 0, 0, RECON["unsw_shard_rows"][0]),
          (su["shards"][0]["ct37"], su["shards"][0]["ct38"], su["shards"][0]["ct39"],
           su["shards"][0]["neither"]))
    check("unsw_crosstab_neither_p24", RECON["crosstab_neither_p24"],
          su["pool"]["neither"] - su["shards"][0]["neither"])
    check("unsw_pooled_neither", RECON["pooled_neither"], su["pool"]["neither"])
    check("unsw_coupling_violations", RECON["coupling_violations"], su["pool"]["coupling"])
    check("unsw_isftp_counts", RECON["isftp"], su["isftp"])
    check("unsw_ctcmd_values", RECON["ctcmd_allowed"], set(su["ctcmd_counts"].keys()))
    check("unsw_ctcmd_other", 0, su["ctcmd_other"])

    members = collect_members(inputs, set(su["cross_keys"]) | set(su["conflict_keys"]))
    shard_rows = RECON["unsw_shard_rows"]
    last_ix = {i + 1: shard_rows[i] - 1 for i in range(4)}
    boundary = []
    nineteen = None
    others = []
    for k in su["cross_keys"]:
        mem = sorted(members.get(k, []), key=lambda m: (m[0], m[1]))
        if (len(mem) == 2 and mem[1][0] == mem[0][0] + 1
                and mem[0][1] == last_ix[mem[0][0]] and mem[1][1] == 0):
            if mem[0][4] != mem[1][4]:
                raise AssertionError("boundary pair content mismatch %s" % k.hex())
            boundary.append((k, mem))
        elif len(mem) == RECON["cross19_rows"]:
            nineteen = (k, mem)
        else:
            others.append((k, mem))
    pair_counts = {}
    for k, mem in boundary:
        sp = (mem[0][0], mem[1][0])
        pair_counts[sp] = pair_counts.get(sp, 0) + 1
    check("boundary_pairs", RECON["boundary_pairs"], len(boundary))
    check("boundary_shard_pairs", RECON["boundary_shard_pairs"], pair_counts)
    shared_pairs = {}
    for k, mem in boundary + ([nineteen] if nineteen else []):
        shard_ids = sorted(set(m[0] for m in mem))
        for i in range(len(shard_ids)):
            for j in range(i + 1, len(shard_ids)):
                sp = (shard_ids[i], shard_ids[j])
                shared_pairs[sp] = shared_pairs.get(sp, 0) + 1
    check("shared_line_pairs", RECON["shared_line_pairs"], shared_pairs)
    check("cross_shard_groups", RECON["cross_shard_groups"], len(su["cross_keys"]))
    check("cross_shard_rows", RECON["cross_shard_rows"],
          sum(len(members.get(k, [])) for k in su["cross_keys"]))
    check("cross_others", 0, len(others))
    if nineteen is None:
        check("cross19_present", True, False)
    else:
        k19, mem19 = nineteen
        shard_spread = {}
        for m in mem19:
            shard_spread[m[0]] = shard_spread.get(m[0], 0) + 1
        check("cross19_group_key_hex", RECON["cross19_group_key_hex"], k19.hex())
        check("cross19_line_digest", RECON["cross19_line_digest"],
              hashlib.blake2b(mem19[0][4], digest_size=16).hexdigest())
        check("cross19_rows", RECON["cross19_rows"], len(mem19))
        check("cross19_shard_spread", {2: 9, 3: 10}, shard_spread)
        check("cross19_labels", {"0"}, set(m[2] for m in mem19))
        check("cross19_cats", {""}, set(m[3] for m in mem19))
        check("cross19_contents_identical", 1, len(set(m[4] for m in mem19)))
    check("boundary_conflict_disjoint", True,
          not (set(k for k, _ in boundary) & set(su["conflict_keys"])))
    conflict_rows = sum(len(members.get(k, [])) for k in su["conflict_keys"])
    check("conflict_member_rows", RECON["unsw_binconf_rows"], conflict_rows)

    raw_total = nsl["rows"] + su["rows"]
    post = raw_total - RECON["boundary_pairs"]
    conflict_total = nsl["binconf_rows"] + conflict_rows
    effective = post - conflict_total
    check("raw_pool_total", RECON["raw_pool_total"], raw_total)
    check("post_boundary_total", RECON["post_boundary_total"], post)
    check("conflict_groups_total", RECON["conflict_groups_total"],
          nsl["binconf_groups"] + len(su["conflict_keys"]))
    check("conflict_rows_total", RECON["conflict_rows_total"], conflict_total)
    check("effective_total", RECON["effective_total"], effective)
    check("effective_nsl", RECON["effective_nsl"], nsl["rows"] - nsl["binconf_rows"])
    check("effective_unsw", RECON["effective_unsw"],
          su["rows"] - RECON["boundary_pairs"] - conflict_rows)

    fails = [c for c in checks if not c[3]]
    for name, e, a, good in checks:
        if not good:
            print("[RECON][FAIL] %s expected=%r actual=%r" % (name, e, a), flush=True)
    print("[RECON] checks=%d passed=%d failed=%d"
          % (len(checks), len(checks) - len(fails), len(fails)), flush=True)
    return fails


def verify_inputs():
    ok = True
    for spec in RAW_INPUTS:
        size = os.path.getsize(spec["path"])
        sha = file_sha256(spec["path"])
        good = (size == spec["size"]) and (sha == spec["sha256"])
        ok = ok and good
        print("INPUT %s p%d size=%d sha256=%s status=%s"
              % (spec["dataset"], spec["file_id"], size, sha, "OK" if good else "MISMATCH"),
              flush=True)
    return ok


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_record(path):
    return {"file": os.path.basename(path), "sha256": file_sha256(path),
            "bytes": os.path.getsize(path)}


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def ast_guard():
    with open(os.path.abspath(__file__), "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source)
    pattern = re.compile(
        r"KDDTest|IDS_cross_dataset|ids-mtran-web|v2_materialized|v2_runs|v2_tmp"
        r"|\.joblib|\.pth\b|\.pt\b")
    allowed = {
        r"KDDTest|IDS_cross_dataset|ids-mtran-web|v2_materialized|v2_runs|v2_tmp"
        r"|\.joblib|\.pth\b|\.pt\b",
        "- Sealed V2 artifacts and checkpoints: not accessed; no .pt/.pth/.joblib "
        "loaded; no training or GPU use in this stage.",
    }
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in allowed:
                continue
            if pattern.search(node.value):
                bad.append(node.value[:80])
    return (not bad), ("forbidden literals: %s" % "; ".join(bad) if bad else "none found")


# ---------------------------------------------------------------------------
# Phase 6-7: parsing, group accounting, partitioning, tensor construction.
# ---------------------------------------------------------------------------

def hash_partition_code(group_key_16):
    digest = partition_order_key(group_key_16)
    r = int.from_bytes(digest, "big") % 100
    if r < 80:
        return PART_TRAIN
    if r < 90:
        return PART_VAL
    return PART_TEST


def assign_dataset(gkeys, conflict_gi):
    pmap = {}
    for gi in range(len(gkeys)):
        if gi in conflict_gi:
            continue
        pmap[gkeys[gi]] = hash_partition_code(gkeys[gi])
    return pmap


def compute_signature(pmap_nsl, pmap_unsw):
    merged = dict(pmap_nsl)
    merged.update(pmap_unsw)
    lines = []
    for model, pm in (("m1", pmap_nsl), ("m2", pmap_unsw), ("m3", merged)):
        for code in (0, 1, 2):
            hexes = sorted(k.hex() for k, v in pm.items() if v == code)
            h = hashlib.sha256("\n".join(hexes).encode("ascii")).hexdigest()
            lines.append("%s|%s|%d|%s" % (model, PART_NAMES[code], len(hexes), h))
    return hashlib.sha256("\n".join(lines).encode("ascii")).hexdigest()


def partition_summary(gp, g_n, g_n0, g_n1):
    out = {}
    for pc in (PART_TRAIN, PART_VAL, PART_TEST, PART_EXCLUDED):
        sel = gp == pc
        out[PART_NAMES[pc]] = {
            "groups": int(sel.sum()),
            "rows": int(g_n[sel].sum()),
            "label0_rows": int(g_n0[sel].sum()),
            "label1_rows": int(g_n1[sel].sum())}
    return out


def add_share_pct(summary, effective_rows):
    for pname, rec in summary.items():
        if pname == "excluded":
            rec["share_pct"] = None
        else:
            rec["share_pct"] = round(100.0 * rec["rows"] / effective_rows, 4)
    return summary


def holdout_support(gp, g_n, g_n0, g_n1):
    out = {}
    for pc in (PART_VAL, PART_TEST):
        sel = gp == pc
        small = (g_n < SMALL_GROUP_ROWS) & sel
        out[PART_NAMES[pc]] = {
            "groups": int(sel.sum()),
            "rows": int(g_n[sel].sum()),
            "label0_rows": int(g_n0[sel].sum()),
            "label1_rows": int(g_n1[sel].sum()),
            "groups_lt30": int(small.sum()),
            "rows_in_groups_lt30": int(g_n[small].sum())}
    return out


def counts_from_rowpart(rp):
    return {"train": int((rp == PART_TRAIN).sum()), "val": int((rp == PART_VAL).sum()),
            "test": int((rp == PART_TEST).sum()), "excluded": int((rp == PART_EXCLUDED).sum())}


def label_counts(yrow, rp):
    out = {}
    for pc in (PART_TRAIN, PART_VAL, PART_TEST):
        sel = rp == pc
        out[PART_NAMES[pc]] = {"0": int((yrow[sel] == 0).sum()),
                               "1": int((yrow[sel] == 1).sum())}
    return out


def parse_nsl_store():
    spec = NSL_INPUT
    print("[MAT] parsing NSL-KDD: %s" % spec["path"], flush=True)
    t0 = time.time()
    with open(spec["path"], "rb") as fh:
        data = fh.read()
    pieces = data.split(b"\n")
    if pieces and pieces[-1] == b"":
        pieces.pop()
    n = len(pieces)
    if n != RECON["nsl_rows"]:
        raise AssertionError("NSL rows %d != expected %d" % (n, RECON["nsl_rows"]))
    num = np.empty((n, len(NSL_NUM_COLS)), np.float32)
    pids = np.empty(n, np.uint8)
    sids = np.empty(n, np.uint8)
    fids = np.empty(n, np.uint8)
    pcode = np.empty(n, np.uint8)
    yrow = np.empty(n, np.uint8)
    gid = np.empty(n, np.uint32)
    proto_t, proto_ix = [], {}
    svc_t, svc_ix = [], {}
    flag_t, flag_ix = [], {}
    gdict, gkeys = {}, []
    labels = {}
    for ridx, raw in enumerate(pieces):
        if b"\r" in raw:
            raise AssertionError("NSL row %d contains CR" % ridx)
        toks = raw.decode("utf-8").split(",")
        if len(toks) != 43:
            raise AssertionError("NSL row %d has %d fields" % (ridx, len(toks)))
        label = toks[41]
        if label not in NSL_TAXO:
            raise AssertionError("NSL row %d unmapped label %r" % (ridx, label))
        labels[label] = labels.get(label, 0) + 1
        yrow[ridx] = 0 if NSL_TAXO[label] == 0 else 1
        key = dataset_group_key("nsl", toks[0:41])
        gi = gdict.get(key)
        if gi is None:
            gi = len(gkeys)
            gdict[key] = gi
            gkeys.append(key)
        gid[ridx] = gi
        pt = toks[1]
        pi = proto_ix.get(pt)
        if pi is None:
            pi = len(proto_t)
            proto_ix[pt] = pi
            proto_t.append(pt)
        pids[ridx] = pi
        st = toks[2]
        si = svc_ix.get(st)
        if si is None:
            si = len(svc_t)
            svc_ix[st] = si
            svc_t.append(st)
        sids[ridx] = si
        ft = toks[3]
        fi = flag_ix.get(ft)
        if fi is None:
            fi = len(flag_t)
            flag_ix[ft] = fi
            flag_t.append(ft)
        fids[ridx] = fi
        pcode[ridx] = M3_PROTOCODES.get(pt.strip().lower(), M3_PROTO_OTHER)
        for j, c in enumerate(NSL_NUM_COLS):
            tok = toks[c]
            try:
                num[ridx, j] = float(tok)
            except ValueError:
                raise AssertionError("NSL row %d col %d non-numeric %r" % (ridx, c, tok))
    ng = len(gkeys)
    g_n = np.bincount(gid, minlength=ng).astype(np.uint32)
    g_n0 = np.bincount(gid[yrow == 0], minlength=ng).astype(np.uint32)
    g_n1 = np.bincount(gid[yrow == 1], minlength=ng).astype(np.uint32)
    _, first_ix = np.unique(gid, return_index=True)
    g_first_line = (first_ix + 1).astype(np.uint32)
    row_ids = np.array(["nsl_1_%07d" % (i + 1) for i in range(n)], dtype="S15")
    print("[MAT] nsl rows=%d groups=%d elapsed=%.1fs" % (n, ng, time.time() - t0), flush=True)
    return {"dataset": "nsl", "rows": n, "num": num, "pids": pids, "sids": sids,
            "fids": fids, "pcode": pcode, "yrow": yrow, "gid": gid, "gkeys": gkeys,
            "g_n": g_n, "g_n0": g_n0, "g_n1": g_n1, "g_first_line": g_first_line,
            "proto_t": proto_t, "svc_t": svc_t, "flag_t": flag_t, "labels": labels,
            "row_ids": row_ids}


def parse_unsw_store():
    print("[MAT] parsing UNSW-NB15 shards", flush=True)
    t0 = time.time()
    unsw_inputs = [x for x in RAW_INPUTS if x["dataset"] == "unsw"]
    total = (RECON["unsw_shard_rows"][0] * 3 + RECON["unsw_shard_rows"][3]
             - RECON["boundary_pairs"])
    num = np.empty((total, len(UNSW_NUM_COLS)), np.float32)
    ind = np.zeros((total, 3), np.uint8)
    pids = np.empty(total, np.uint8)
    stids = np.empty(total, np.uint8)
    scids = np.empty(total, np.uint8)
    pcode = np.empty(total, np.uint8)
    yrow = np.empty(total, np.uint8)
    gid = np.empty(total, np.uint32)
    files = np.empty(total, np.uint8)
    lines = np.empty(total, np.uint32)
    proto_t, proto_ix = [], {}
    state_t, state_ix = [], {}
    svc_t, svc_ix = [], {}
    gdict, gkeys = {}, []
    labels = {"0": 0, "1": 0}
    alias_rows = 0
    disagree = 0
    pool = {"ct37": 0, "ct38": 0, "ct39": 0, "both": 0, "ct_only": 0,
            "ftp_only": 0, "neither": 0, "coupling": 0}
    isftp = {0: 0, 1: 0, 2: 0, 4: 0, "missing": 0, "other": 0}
    ctcmd_vals = set()
    ctcmd_other = 0
    boundary_info = []
    shard_rows = []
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
                raise AssertionError("UNSW p%d contains bare LF" % spec["file_id"])
        start = 0
        if prev_last is not None:
            if pieces[0] != prev_last:
                raise AssertionError("UNSW boundary line mismatch before p%d"
                                     % spec["file_id"])
            boundary_info.append({
                "pair": [spec["file_id"] - 1, spec["file_id"]],
                "dropped_row_id": "unsw_%d_0000001" % spec["file_id"],
                "line_bytes": int(len(prev_last))})
            start = 1
        prev_last = pieces[-1]
        shard_rows.append(len(pieces))
        for ridx in range(0, len(pieces)):
            toks = pieces[ridx].decode("utf-8").split(",")
            if len(toks) != 49:
                raise AssertionError("UNSW p%d row %d has %d fields"
                                     % (spec["file_id"], ridx, len(toks)))
            lab = toks[48]
            if lab not in ("0", "1"):
                raise AssertionError("UNSW p%d row %d label=%r"
                                     % (spec["file_id"], ridx, lab))
            labels[lab] += 1
            cn = toks[47].strip().lower()
            if (cn == "") != (lab == "0"):
                disagree += 1
            if cn in ("normal", "benign"):
                alias_rows += 1
            b37 = toks[37] == ""
            b38 = toks[38] == ""
            b39 = toks[39] == " "
            if b37:
                pool["ct37"] += 1
            if b38:
                pool["ct38"] += 1
            if b39:
                pool["ct39"] += 1
            if b37 and b38:
                pool["both"] += 1
            elif b37 and not b38:
                pool["ct_only"] += 1
            elif b38 and not b37:
                pool["ftp_only"] += 1
            else:
                pool["neither"] += 1
            if b38 != b39:
                pool["coupling"] += 1
            if b38:
                isftp["missing"] += 1
            else:
                try:
                    v = int(toks[38])
                except ValueError:
                    v = -999
                if v in (0, 1, 2, 4):
                    isftp[v] += 1
                else:
                    isftp["other"] += 1
            if not b39:
                try:
                    ctcmd_vals.add(int(toks[39]))
                except ValueError:
                    ctcmd_other += 1
            if ridx == 0 and start == 1:
                continue
            yrow[w] = 0 if lab == "0" else 1
            key = dataset_group_key("unsw", toks[4:47])
            gi = gdict.get(key)
            if gi is None:
                gi = len(gkeys)
                gdict[key] = gi
                gkeys.append(key)
            gid[w] = gi
            pt = toks[4]
            pi = proto_ix.get(pt)
            if pi is None:
                pi = len(proto_t)
                proto_ix[pt] = pi
                proto_t.append(pt)
            pids[w] = pi
            stt = toks[5]
            si = state_ix.get(stt)
            if si is None:
                si = len(state_t)
                state_ix[stt] = si
                state_t.append(stt)
            stids[w] = si
            stk = toks[13]
            sci = svc_ix.get(stk)
            if sci is None:
                sci = len(svc_t)
                svc_ix[stk] = sci
                svc_t.append(stk)
            scids[w] = sci
            pcode[w] = M3_PROTOCODES.get(pt.strip().lower(), M3_PROTO_OTHER)
            for j, c in enumerate(UNSW_NUM_COLS):
                tok = toks[c]
                mi = UNSW_MARK_IDX.get(c)
                if mi is not None:
                    miss = (b37, b38, b39)[mi]
                    if miss:
                        num[w, j] = np.nan
                        ind[w, mi] = 1
                        continue
                try:
                    num[w, j] = float(tok)
                except ValueError:
                    raise AssertionError("UNSW p%d row %d col %d non-numeric %r"
                                         % (spec["file_id"], ridx, c, tok))
            files[w] = spec["file_id"]
            lines[w] = ridx + 1
            w += 1
        print("[MAT] unsw p%d raw=%d kept_so_far=%d elapsed=%.1fs"
              % (spec["file_id"], len(pieces), w, time.time() - t0), flush=True)
    if w != total:
        raise AssertionError("UNSW kept rows %d != %d" % (w, total))
    ng = len(gkeys)
    g_n = np.bincount(gid, minlength=ng).astype(np.uint32)
    g_n0 = np.bincount(gid[yrow == 0], minlength=ng).astype(np.uint32)
    g_n1 = np.bincount(gid[yrow == 1], minlength=ng).astype(np.uint32)
    _, first_ix = np.unique(gid, return_index=True)
    g_first_file = files[first_ix]
    g_first_line = lines[first_ix]
    row_ids = np.array(["unsw_%d_%07d" % (int(files[i]), int(lines[i]))
                        for i in range(w)], dtype="S15")
    print("[MAT] unsw rows=%d groups=%d elapsed=%.1fs" % (w, ng, time.time() - t0), flush=True)
    return {"dataset": "unsw", "rows": w, "raw_total": sum(shard_rows),
            "shard_rows": shard_rows, "num": num, "ind": ind, "pids": pids,
            "stids": stids, "scids": scids, "pcode": pcode, "yrow": yrow, "gid": gid,
            "gkeys": gkeys, "g_n": g_n, "g_n0": g_n0, "g_n1": g_n1,
            "g_first_file": g_first_file, "g_first_line": g_first_line,
            "proto_t": proto_t, "state_t": state_t, "svc_t": svc_t,
            "labels": labels, "alias_rows": alias_rows, "disagree": disagree,
            "pool": pool, "isftp": isftp, "ctcmd_vals": ctcmd_vals,
            "ctcmd_other": ctcmd_other, "boundary_info": boundary_info,
            "row_ids": row_ids}


def check_reconciliation(nsl, unsw):
    problems = []
    s = {}

    def eq(name, expected, actual):
        s[name] = actual
        if expected != actual:
            problems.append("%s expected=%r actual=%r" % (name, expected, actual))

    eq("nsl_rows", RECON["nsl_rows"], nsl["rows"])
    eq("nsl_groups", RECON["nsl_distinct_tuples"], len(nsl["gkeys"]))
    eq("nsl_label_table", load_phase0_csv()["nsl"], nsl["labels"])
    eq("nsl_normal", 67343, int(nsl["labels"].get("normal", 0)))
    eq("nsl_attack", 58630, nsl["rows"] - int(nsl["labels"].get("normal", 0)))
    conf = (nsl["g_n0"] > 0) & (nsl["g_n1"] > 0)
    eq("nsl_binconf_groups", RECON["nsl_binconf_groups"], int(conf.sum()))
    eq("nsl_binconf_rows", RECON["nsl_binconf_rows"], int(nsl["g_n"][conf].sum()))
    eq("unsw_shard_rows", RECON["unsw_shard_rows"], unsw["shard_rows"])
    eq("unsw_rows_raw", RECON["unsw_rows"], unsw["raw_total"])
    eq("unsw_rows_post_boundary", RECON["unsw_rows"] - RECON["boundary_pairs"], unsw["rows"])
    eq("boundary_drops", RECON["boundary_pairs"], len(unsw["boundary_info"]))
    eq("unsw_groups", RECON["unsw_distinct_tuples"], len(unsw["gkeys"]))
    eq("unsw_labels", {"0": 2218764, "1": 321283}, unsw["labels"])
    eq("unsw_alias_rows", 0, unsw["alias_rows"])
    eq("unsw_cat_label_disagreements", 0, unsw["disagree"])
    pool = unsw["pool"]
    eq("blank_col37_empty", RECON["blank_col37_empty"], pool["ct37"])
    eq("blank_col38_empty", RECON["blank_col38_empty"], pool["ct38"])
    eq("blank_col39_space", RECON["blank_col39_space"], pool["ct39"])
    eq("crosstab_both", RECON["crosstab_both"], pool["both"])
    eq("crosstab_ct_only", RECON["crosstab_ct_only"], pool["ct_only"])
    eq("crosstab_ftp_only", RECON["crosstab_ftp_only"], pool["ftp_only"])
    eq("crosstab_neither", RECON["pooled_neither"], pool["neither"])
    eq("coupling_violations", RECON["coupling_violations"], pool["coupling"])
    eq("isftp", RECON["isftp"], unsw["isftp"])
    eq("ctcmd_values", RECON["ctcmd_allowed"], set(unsw["ctcmd_vals"]))
    eq("ctcmd_other", 0, unsw["ctcmd_other"])
    conf = (unsw["g_n0"] > 0) & (unsw["g_n1"] > 0)
    eq("unsw_binconf_groups", RECON["unsw_binconf_groups"], int(conf.sum()))
    eq("unsw_binconf_rows", RECON["unsw_binconf_rows"], int(unsw["g_n"][conf].sum()))
    raw_total = nsl["rows"] + unsw["raw_total"]
    post = raw_total - len(unsw["boundary_info"])
    conflicts = s["nsl_binconf_rows"] + s["unsw_binconf_rows"]
    eq("raw_pool_total", RECON["raw_pool_total"], raw_total)
    eq("post_boundary_total", RECON["post_boundary_total"], post)
    eq("conflict_groups_total", RECON["conflict_groups_total"],
       s["nsl_binconf_groups"] + s["unsw_binconf_groups"])
    eq("conflict_rows_total", RECON["conflict_rows_total"], conflicts)
    eq("effective_total", RECON["effective_total"], post - conflicts)
    eq("effective_nsl", RECON["effective_nsl"], nsl["rows"] - s["nsl_binconf_rows"])
    eq("effective_unsw", RECON["effective_unsw"], unsw["rows"] - s["unsw_binconf_rows"])
    return problems, s


def vocab_and_pos(token_ids, tokens, train_sel):
    present = sorted(set(int(v) for v in np.unique(token_ids[train_sel])))
    vocab = sorted(tokens[i] for i in present)
    index = {t: r for r, t in enumerate(vocab)}
    pos = np.full(len(tokens), -1, np.int64)
    for i in present:
        pos[i] = index[tokens[i]]
    return vocab, pos


def fit_c43_columns(raw, train_sel, miss_map):
    params = []
    for j in range(raw.shape[1]):
        col_all = raw[:, j].astype(np.float64)
        miss = miss_map.get(j) if miss_map else None
        obs = col_all[train_sel]
        if miss is not None:
            obs = obs[~miss[train_sel]]
        if obs.size == 0:
            raise AssertionError("numeric column %d has no observed train values" % j)
        median = float(np.median(obs))
        xtr = col_all[train_sel].copy()
        if miss is not None:
            xtr[miss[train_sel]] = median
        nonneg = bool(np.all(obs >= 0.0))
        if nonneg:
            xtr = np.log1p(xtr)
        lo = float(np.quantile(xtr, 0.001))
        hi = float(np.quantile(xtr, 0.999))
        xc = np.clip(xtr, lo, hi)
        mn = float(xc.min())
        mx = float(xc.max())
        params.append({"median": median, "log1p": nonneg, "lo": lo, "hi": hi,
                       "mn": mn, "mx": mx, "degenerate": (mx == mn),
                       "span": float(mx - mn)})
    return params


def transform_c43_column(raw_col, miss, prm):
    x = raw_col.astype(np.float64, copy=True)
    if miss is not None:
        x[miss] = prm["median"]
    if prm["log1p"]:
        x = np.log1p(x)
    x = np.clip(x, prm["lo"], prm["hi"])
    if prm["degenerate"]:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - prm["mn"]) / prm["span"]).astype(np.float32)


def fit_m3_service(nsl, unsw, train_nsl, train_unsw):
    ids = set(int(x) for x in np.unique(nsl["sids"][train_nsl]))
    toks = set(nsl["svc_t"][i] for i in ids)
    ids = set(int(x) for x in np.unique(unsw["scids"][train_unsw]))
    toks.update(unsw["svc_t"][i] for i in ids)
    vals = sorted(set(t.strip() for t in toks
                      if t.strip() != SERVICE_MISSING_TOKEN))
    return vals


def service_code_column(tokens, ids, vocab):
    code = {}
    for i, t in enumerate(vocab):
        code[t] = i + SERVICE_KNOWN_CODE_BASE
    table = np.zeros(len(tokens), np.uint16)
    for i, t in enumerate(tokens):
        s = t.strip()
        if s == SERVICE_MISSING_TOKEN:
            table[i] = SERVICE_MISSING_CODE
        else:
            table[i] = code.get(s, SERVICE_UNKNOWN_CODE)
    return table[ids]


def build_m3_raw_nsl(num, pcode, svc_col):
    n = num.shape[0]
    dur = num[:, 0].astype(np.float64)
    sb = num[:, 1].astype(np.float64)
    db = num[:, 2].astype(np.float64)
    X = np.empty((n, 12), np.float64)
    X[:, 0] = dur
    X[:, 1] = sb
    X[:, 2] = db
    X[:, 3] = pcode.astype(np.float64)
    X[:, 4] = np.divide(sb, dur, out=np.zeros(n), where=dur > 0)
    X[:, 5] = np.divide(db, dur, out=np.zeros(n), where=dur > 0)
    tot = sb + db
    X[:, 6] = tot
    X[:, 7] = np.clip(np.divide(sb, tot, out=np.zeros(n), where=tot > 0), 0.0, 1.0)
    X[:, 8] = np.clip(np.divide(db, tot, out=np.zeros(n), where=tot > 0), 0.0, 1.0)
    X[:, 9] = 0.0
    X[:, 10] = 0.0
    X[:, 11] = svc_col.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(X, 0.0, None, out=X)
    return X


def build_m3_raw_unsw(num, pcode, svc_col):
    n = num.shape[0]
    dur = num[:, 0].astype(np.float64)
    sb = num[:, 1].astype(np.float64)
    db = num[:, 2].astype(np.float64)
    X = np.empty((n, 12), np.float64)
    X[:, 0] = dur
    X[:, 1] = sb
    X[:, 2] = db
    X[:, 3] = pcode.astype(np.float64)
    X[:, 4] = np.divide(sb, dur, out=np.zeros(n), where=dur > 0)
    X[:, 5] = np.divide(db, dur, out=np.zeros(n), where=dur > 0)
    tot = sb + db
    X[:, 6] = tot
    X[:, 7] = np.clip(np.divide(sb, tot, out=np.zeros(n), where=tot > 0), 0.0, 1.0)
    X[:, 8] = np.clip(np.divide(db, tot, out=np.zeros(n), where=tot > 0), 0.0, 1.0)
    X[:, 9] = num[:, 9].astype(np.float64)
    X[:, 10] = num[:, 10].astype(np.float64)
    X[:, 11] = svc_col.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(X, 0.0, None, out=X)
    return X


def fit_m3_columns(raw, train_sel, mask, svc_denom):
    params = []
    for k in range(12):
        if k == 11:
            params.append({"kind": "service_affine", "denom": float(svc_denom),
                           "lo": 0.0, "hi": float(svc_denom), "log1p": False,
                           "mn": 0.0, "mx": float(svc_denom),
                           "span": float(svc_denom)})
            continue
        sel = train_sel & (mask[:, k] == 1)
        c = raw[sel, k]
        if c.size:
            lo = float(np.quantile(c, 0.001))
            hi = float(np.quantile(c, 0.999))
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            hi = lo + 1.0
        cc = np.clip(c, lo, hi)
        if k in M3_LOG_COLS:
            cc = np.log1p(np.maximum(cc, 0.0))
        if cc.size:
            mn = float(cc.min())
            mx = float(cc.max())
        else:
            mn, mx = 0.0, 0.0
        span = mx - mn
        if span <= 1e-6:
            span = 1.0
        params.append({"lo": lo, "hi": hi, "log1p": (k in M3_LOG_COLS),
                       "mn": mn, "mx": mx, "span": span})
    return params


def transform_m3(raw, mask, params):
    n = raw.shape[0]
    X = np.empty((n, 12), np.float64)
    for k in range(12):
        c = raw[:, k].astype(np.float64, copy=True)
        if params[k].get("kind") == "service_affine":
            X[:, k] = c / params[k]["denom"]
            continue
        np.clip(c, params[k]["lo"], params[k]["hi"], out=c)
        if params[k]["log1p"]:
            c = np.log1p(np.maximum(c, 0.0))
        X[:, k] = (c - params[k]["mn"]) / params[k]["span"]
    X[mask == 0] = 0.0
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def write_npz_deterministic(path, arrays):
    import zipfile
    from numpy.lib import format as npformat
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays.keys()):
            info = zipfile.ZipInfo(name + ".npy",
                                   date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            with zf.open(info, "w") as fh:
                npformat.write_array(fh, np.ascontiguousarray(arrays[name]),
                                     allow_pickle=False)


def write_model_partition(model, part_code, X, y, row_ids, ds, mask=None):
    name = "%s_%s.npz" % (model, PART_NAMES[part_code])
    path = os.path.join(OUT_DIR, name)
    arrays = {"X": X, "y": y, "row_id": row_ids, "ds": ds}
    if mask is not None:
        arrays["M"] = mask
    write_npz_deterministic(path, arrays)
    rec = sha_record(path)
    rec["arrays"] = {k: {"dtype": str(v.dtype), "shape": [int(s) for s in v.shape]}
                     for k, v in arrays.items()}
    rec["sealed"] = (part_code == PART_TEST)
    print("[MAT] wrote %s rows=%d bytes=%d" % (name, X.shape[0], rec["bytes"]), flush=True)
    return rec


def build_m1(nsl, rowpart):
    num = nsl["num"]
    train_sel = rowpart == PART_TRAIN
    proto_vocab, proto_pos = vocab_and_pos(nsl["pids"], nsl["proto_t"], train_sel)
    svc_vocab, svc_pos = vocab_and_pos(nsl["sids"], nsl["svc_t"], train_sel)
    flag_vocab, flag_pos = vocab_and_pos(nsl["fids"], nsl["flag_t"], train_sel)
    params = fit_c43_columns(num, train_sel, None)
    off_p = 0
    off_s = len(proto_vocab)
    off_f = off_s + len(svc_vocab)
    off_n = off_f + len(flag_vocab)
    width = off_n + M1_NUM
    unseen = {}
    bad = 0
    records = []
    for pc in (0, 1, 2):
        sel = np.nonzero(rowpart == pc)[0]
        m = int(sel.size)
        T = np.zeros((m, M1_GRID), np.float32)
        blocks = (("proto", nsl["pids"], proto_pos, off_p),
                  ("service", nsl["sids"], svc_pos, off_s),
                  ("flag", nsl["fids"], flag_pos, off_f))
        for bname, ids, pos, off in blocks:
            p = pos[ids[sel]]
            ok = p >= 0
            if ok.any():
                T[np.nonzero(ok)[0], off + p[ok]] = 1.0
            unseen["%s_%s" % (bname, PART_NAMES[pc])] = int((~ok).sum())
        for j in range(M1_NUM):
            T[:, off_n + j] = transform_c43_column(num[sel, j], None, params[j])
        bad += int(np.count_nonzero((T < 0.0) | (T > 1.0)))
        bad += int(np.count_nonzero(~np.isfinite(T)))
        X = T.reshape(m, 1, M1_SIDE, M1_SIDE)
        y = nsl["yrow"][sel].astype(np.int64)
        ds = np.full(m, b"nsl", dtype="S4")
        records.append(write_model_partition("m1", pc, X, y, nsl["row_ids"][sel], ds))
    info = {"vocabs": {"protocol_type": proto_vocab, "service": svc_vocab,
                       "flag": flag_vocab},
            "offsets": {"proto": off_p, "service": off_s, "flag": off_f,
                        "numeric": off_n},
            "width": int(width), "pad": int(M1_GRID - width), "grid": M1_GRID,
            "unseen_counts": unseen, "bad_range_cells": bad,
            "numeric": [{"log1p": p["log1p"], "clip_lo": p["lo"], "clip_hi": p["hi"],
                         "min": p["mn"], "max": p["mx"],
                         "degenerate_zero_range": p["degenerate"]} for p in params]}
    return records, info


def build_m2(unsw, rowpart):
    num = unsw["num"]
    ind = unsw["ind"]
    train_sel = rowpart == PART_TRAIN
    proto_vocab, proto_pos = vocab_and_pos(unsw["pids"], unsw["proto_t"], train_sel)
    state_vocab, state_pos = vocab_and_pos(unsw["stids"], unsw["state_t"], train_sel)
    svc_vocab, svc_pos = vocab_and_pos(unsw["scids"], unsw["svc_t"], train_sel)
    miss_map = {30: ind[:, 0].astype(bool), 31: ind[:, 1].astype(bool),
                32: ind[:, 2].astype(bool)}
    params = fit_c43_columns(num, train_sel, miss_map)
    off_p = 0
    off_st = len(proto_vocab)
    off_sv = off_st + len(state_vocab)
    off_n = off_sv + len(svc_vocab)
    off_i = off_n + M2_NUM
    width = off_i + M2_IND
    unseen = {}
    bad = 0
    records = []
    for pc in (0, 1, 2):
        sel = np.nonzero(rowpart == pc)[0]
        m = int(sel.size)
        T = np.zeros((m, M2_GRID), np.float32)
        blocks = (("proto", unsw["pids"], proto_pos, off_p),
                  ("state", unsw["stids"], state_pos, off_st),
                  ("service", unsw["scids"], svc_pos, off_sv))
        for bname, ids, pos, off in blocks:
            p = pos[ids[sel]]
            ok = p >= 0
            if ok.any():
                T[np.nonzero(ok)[0], off + p[ok]] = 1.0
            unseen["%s_%s" % (bname, PART_NAMES[pc])] = int((~ok).sum())
        for j in range(M2_NUM):
            miss = miss_map.get(j)
            T[:, off_n + j] = transform_c43_column(
                num[sel, j], None if miss is None else miss[sel], params[j])
        for k in range(3):
            T[:, off_i + k] = ind[sel, k]
        bad += int(np.count_nonzero((T < 0.0) | (T > 1.0)))
        bad += int(np.count_nonzero(~np.isfinite(T)))
        X = T.reshape(m, 1, M2_SIDE, M2_SIDE)
        y = unsw["yrow"][sel].astype(np.int64)
        ds = np.full(m, b"unsw", dtype="S4")
        records.append(write_model_partition("m2", pc, X, y, unsw["row_ids"][sel], ds))
    info = {"vocabs": {"proto": proto_vocab, "state": state_vocab,
                       "service": svc_vocab},
            "offsets": {"proto": off_p, "state": off_st, "service": off_sv,
                        "numeric": off_n, "indicators": off_i},
            "width": int(width), "pad": int(M2_GRID - width), "grid": M2_GRID,
            "unseen_counts": unseen, "bad_range_cells": bad,
            "indicators": ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"],
            "numeric": [{"log1p": p["log1p"], "clip_lo": p["lo"], "clip_hi": p["hi"],
                         "min": p["mn"], "max": p["mx"],
                         "degenerate_zero_range": p["degenerate"]} for p in params]}
    return records, info


def build_m3(nsl, unsw, rowpart_nsl, rowpart_unsw):
    train_nsl = rowpart_nsl == PART_TRAIN
    train_unsw = rowpart_unsw == PART_TRAIN
    vocab = fit_m3_service(nsl, unsw, train_nsl, train_unsw)
    svc_col_nsl = service_code_column(nsl["svc_t"], nsl["sids"], vocab)
    svc_col_unsw = service_code_column(unsw["svc_t"], unsw["scids"], vocab)
    raw_nsl = build_m3_raw_nsl(nsl["num"], nsl["pcode"], svc_col_nsl)
    raw_unsw = build_m3_raw_unsw(unsw["num"], unsw["pcode"], svc_col_unsw)
    nn = raw_nsl.shape[0]
    nu = raw_unsw.shape[0]
    mask = np.empty((nn + nu, 12), np.uint8)
    mask[:nn] = np.array(M3_NSL_MASK, np.uint8)
    mask[nn:] = 1
    raw = np.concatenate([raw_nsl, raw_unsw], axis=0)
    del raw_nsl, raw_unsw
    rowpart = np.concatenate([rowpart_nsl, rowpart_unsw])
    yrow = np.concatenate([nsl["yrow"], unsw["yrow"]])
    row_ids = np.concatenate([nsl["row_ids"], unsw["row_ids"]])
    ds = np.empty(nn + nu, dtype="S4")
    ds[:nn] = b"nsl"
    ds[nn:] = b"unsw"
    train_sel = rowpart == PART_TRAIN
    svc_denom = len(vocab) + 1
    params = fit_m3_columns(raw, train_sel, mask, svc_denom)
    X = transform_m3(raw, mask, params)
    del raw
    bad_mask = int(np.count_nonzero((mask == 0) & (X != 0.0)))
    bad_range = int(np.count_nonzero((X < 0.0) | (X > 1.0)))
    bad_range += int(np.count_nonzero(~np.isfinite(X)))
    records = []
    for pc in (0, 1, 2):
        sel = np.nonzero(rowpart == pc)[0]
        records.append(write_model_partition(
            "m3", pc, X[sel], yrow[sel].astype(np.int64), row_ids[sel], ds[sel],
            mask=mask[sel]))

    def route_counts(codes, rp):
        out = {}
        tot = {"known": 0, "missing": 0, "unknown": 0}
        for pname, pc in (("train", PART_TRAIN), ("val", PART_VAL),
                          ("test", PART_TEST)):
            sel = rp == pc
            c = codes[sel]
            rec = {"known": int((c >= SERVICE_KNOWN_CODE_BASE).sum()),
                   "missing": int((c == SERVICE_MISSING_CODE).sum()),
                   "unknown": int((c == SERVICE_UNKNOWN_CODE).sum())}
            out[pname] = rec
            for key in tot:
                tot[key] += rec[key]
        out["total"] = tot
        return out

    params_out = []
    for p in params:
        if p.get("kind") == "service_affine":
            params_out.append({"kind": "service_affine", "denom": p["denom"]})
        else:
            params_out.append({"clip_lo": p["lo"], "clip_hi": p["hi"],
                               "log1p": p["log1p"], "min": p["mn"],
                               "max": p["mx"], "span": p["span"]})
    info = {"service_vocab": vocab, "service_vocab_size": len(vocab),
            "service_policy": {
                "fit_scope": "m3 train-partition rows only (NSL + UNSW)",
                "retention": "full; no cap (B1 supersedes Gate 2B cap 64)",
                "unknown_code": SERVICE_UNKNOWN_CODE,
                "missing_code": SERVICE_MISSING_CODE,
                "missing_token": SERVICE_MISSING_TOKEN,
                "known_code_base": SERVICE_KNOWN_CODE_BASE,
                "ordering": "ascending Unicode code point (sorted stripped tokens)",
                "rare_bucket": "none",
                "feature_transform": "x = code / (K + 1); fixed affine",
                "affine_denom": svc_denom},
            "service_routing": {
                "nsl": route_counts(svc_col_nsl, rowpart_nsl),
                "unsw": route_counts(svc_col_unsw, rowpart_unsw)},
            "log1p_cols": list(M3_LOG_COLS), "columns": M3_FEATURE_NAMES,
            "masks": {"nsl": list(M3_NSL_MASK), "unsw": [1] * 12},
            "bad_mask_rows": bad_mask, "bad_range_rows": bad_range,
            "params": params_out}
    return records, info


def write_registry_and_excluded(nsl, unsw, gp_nsl, gp_unsw):
    reg_path = os.path.join(OUT_DIR, "group_registry.csv")
    exc_path = os.path.join(OUT_DIR, "excluded_groups.csv")
    counts = {"registry_rows": 0, "excluded_rows": 0}
    with open(reg_path, "w", encoding="utf-8", newline="") as fh_reg, \
            open(exc_path, "w", encoding="utf-8", newline="") as fh_exc:
        wreg = csv.writer(fh_reg)
        wexc = csv.writer(fh_exc)
        wreg.writerow(["dataset", "group_key_hex", "rows", "label", "partition",
                       "small_group", "first_row_id"])
        wexc.writerow(["dataset", "group_key_hex", "rows", "label0_rows",
                       "label1_rows", "first_row_id", "reason"])
        for ds_name, store, gp in (("nsl", nsl, gp_nsl), ("unsw", unsw, gp_unsw)):
            gkeys = store["gkeys"]
            g_n = store["g_n"]
            g_n0 = store["g_n0"]
            g_n1 = store["g_n1"]
            first_line = store["g_first_line"]
            first_file = store.get("g_first_file")
            for gi in range(len(gkeys)):
                code = int(gp[gi])
                if code == PART_EXCLUDED:
                    part = "excluded"
                    label = "conflict"
                else:
                    part = PART_NAMES[code]
                    label = "0" if int(g_n1[gi]) == 0 else "1"
                small = 1 if (code != PART_EXCLUDED
                              and int(g_n[gi]) < SMALL_GROUP_ROWS) else 0
                fid = 1 if first_file is None else int(first_file[gi])
                rid = "%s_%d_%07d" % (ds_name, fid, int(first_line[gi]))
                wreg.writerow([ds_name, gkeys[gi].hex(), int(g_n[gi]), label,
                               part, small, rid])
                counts["registry_rows"] += 1
                if code == PART_EXCLUDED:
                    wexc.writerow([ds_name, gkeys[gi].hex(), int(g_n[gi]),
                                   int(g_n0[gi]), int(g_n1[gi]), rid,
                                   "binary_label_conflict"])
                    counts["excluded_rows"] += 1
    print("[MAT] wrote group_registry.csv rows=%d excluded=%d"
          % (counts["registry_rows"], counts["excluded_rows"]), flush=True)
    return counts, sha_record(reg_path), sha_record(exc_path)


def build_report_text(sc, fitting, warnings):
    L = []
    add = L.append
    add("# Gate 2D Materialization Report - Task 1 (binary IDS)")
    add("")
    add("- Date (UTC): %s" % sc["timestamp_utc"])
    add("- Gate 2D spec: `gate2d_specification.md` sha256 `%s`" % sc["spec_sha256"])
    add("- Parent Phase 1 spec sha256 `%s` (unchanged; the B1/B2/F.3-clause "
        "revisions live in this Gate 2D spec only)" % PARENT_PHASE1_SPEC_SHA256)
    add("- Parent Gate 2B materializer sha256 `%s` (immutable; not executed, "
        "not modified)" % PARENT_GATE2B_SCRIPT_SHA256)
    add("- Stage: materialize complete; all materialize-time gates passed.")
    add("- Verification: this materializer contains no verification stage; "
        "independent verification is performed by the separately authored "
        "gate2d_verify.py (must not import or invoke this script). Training is "
        "NOT authorized by this report.")
    add("")
    add("## 1. Inputs (read-only, hash-verified)")
    for item in sc["inputs"]:
        add("- %s file_id=%d `%s` sha256 `%s` (%d bytes)"
            % (item["dataset"], item["file_id"], item["path"], item["sha256"],
               item["bytes"]))
    add("")
    add("Approved read-only reference sources (re-verified at run time):")
    for name, path, sha in APPROVED_SOURCES:
        add("- `%s` sha256 `%s`" % (name, sha))
    add("")
    add("## 2. Stage accounting (single canonical pipeline)")
    b = sc["stage1_boundary"]
    add("- Raw pool rows: %d (NSL %d + UNSW %d)"
        % (b["raw_pool_rows"], sc["reconciliation"]["nsl_rows"],
           sc["reconciliation"]["unsw_rows_raw"]))
    add("- Boundary dedup dropped %d lines (first line of p2/p3/p4; byte-verified "
        "against previous shard last line):" % len(b["boundary_drops"]))
    for item in b["boundary_drops"]:
        add("  - pair %s -> dropped `%s` (%d bytes)"
            % (item["pair"], item["dropped_row_id"], item["line_bytes"]))
    c = sc["stage2_conflicts"]
    add("- Binary-conflict exclusions (Policy A, owner-approved): NSL %d groups / "
        "%d rows; UNSW %d groups / %d rows; total %d groups / %d rows"
        % (c["nsl"]["groups"], c["nsl"]["rows"], c["unsw"]["groups"], c["unsw"]["rows"],
           c["total"]["groups"], c["total"]["rows"]))
    e = sc["stage3_effective"]
    add("- Effective rows: NSL %d + UNSW %d = %d" % (e["nsl"], e["unsw"], e["total"]))
    add("- Materialize-time recount matches all Phase 5 reconciliation constants "
        "(G5 gate PASS).")
    add("")
    add("## 3. Partitions (Gate 2D B2; PARTITION_SEED=42)")
    add("- Signature sha256: `%s`" % sc["partitions"]["signature_sha256"])
    add("- Algorithm (B2; supersedes the F.3 deficit-allocation and small-group "
        "train-forcing clauses; owner-confirmed full-digest reading, spec v1.1): "
        "d = BLAKE2b-128(ASCII('42') || group_key16); "
        "r = int.from_bytes(d, 'big') % 100; r<80 -> train, 80<=r<90 -> val, "
        "r>=90 -> test. Whole groups; no minimum-size rule; excluded groups "
        "remain excluded; val and test must be non-empty with both classes.")
    for model in ("m1", "m2", "m3"):
        add("")
        add("### %s" % model)
        bpr = sc["partitions"][model]["by_partition_rows"]
        add("- rows: train=%d val=%d test=%d excluded=%d"
            % (bpr["train"], bpr["val"], bpr["test"], bpr["excluded"]))
        grp = sc["partitions"][model]["groups"]
        for pname in ("train", "val", "test", "excluded"):
            g = grp[pname]
            if pname == "excluded":
                add("- excluded: groups=%d rows=%d (label0_rows=%d, label1_rows=%d)"
                    % (g["groups"], g["rows"], g["label0_rows"], g["label1_rows"]))
            else:
                add("- %s: groups=%d rows=%d (%.4f%% of effective rows); "
                    "label0=%d label1=%d"
                    % (pname, g["groups"], g["rows"], g["share_pct"],
                       g["label0_rows"], g["label1_rows"]))
    add("")
    add("## 4. Labels per partition")
    for model in ("m1", "m2", "m3"):
        for part in ("train", "val", "test"):
            lc = sc["labels"][model][part]
            add("- %s/%s: normal=%d malicious=%d" % (model, part, lc["0"], lc["1"]))
    add("")
    add("## 5. Fitted preprocessing (train-partition only; frozen)")
    for model in ("m1", "m2"):
        info = fitting[model]
        add("")
        add("### %s (params sha256 `%s`)" % (model, info["params_sha256"]))
        add("- encoding width %d of %d cells; pad %d zero cells"
            % (info["width"], info["grid"], info["pad"]))
        add("- offsets: %s" % json.dumps(info["offsets"], sort_keys=True))
        add("- vocabulary sizes: %s"
            % json.dumps({k: len(v) for k, v in info["vocabs"].items()},
                         sort_keys=True))
        add("- unseen occurrences (block_partition): %s"
            % json.dumps(info["unseen_counts"], sort_keys=True))
        deg = [j for j, p in enumerate(info["numeric"]) if p["degenerate_zero_range"]]
        add("- degenerate numeric features (constant 0.0): %s"
            % (str(deg) if deg else "none"))
        add("- numeric order: log1p (if nonnegative in train) -> clip 0.1/99.9 "
            "percentiles -> min-max [0,1] (spec C.4/D.4).")
    info = fitting["m3"]
    add("")
    add("### m3 (params sha256 `%s`)" % info["params_sha256"])
    add("- service vocabulary size %d (full retention; B1 supersedes the "
        "Gate 2B cap 64)" % info["service_vocab_size"])
    add("- service policy: codes 0=unknown, 1=missing('%s'), 2..K+1 known values "
        "sorted ascending; feature x = code/(K+1) with K+1 = %d"
        % (info["service_policy"]["missing_token"],
           info["service_policy"]["affine_denom"]))
    add("- service routing (known/missing/unknown): %s"
        % json.dumps(info["service_routing"], sort_keys=True))
    add("- log1p columns (feature index): %s" % str(info["log1p_cols"]))
    add("- columns: %s" % ", ".join(info["columns"]))
    add("- stored per spec E.3: X (N,12) float32 + M (N,12) uint8 + y + row_id + ds; "
        "grid tensorization (9x9, two-channel for B2) is a training-time step.")
    add("- order: service column affine code/(K+1); other columns "
        "clip -> log1p -> min-max; X=0 where M=0 -> float32 (approved Config C "
        "with the B1 service exception).")
    add("")
    add("## 6. Warnings and recorded decisions")
    for w in warnings:
        add("- %s" % w)
    add("")
    add("## 7. Safeguards")
    add("- Protected web-app directory: not entered, enumerated, or read.")
    add("- External test file (KDD family test split): never accessed.")
    add("- Sealed V2 artifacts and checkpoints: not accessed; no .pt/.pth/.joblib "
        "loaded; no training or GPU use in this stage.")
    add("- Internal test partitions: created once; no stage loads their contents; "
        "the independent verifier checks file sha256 and npy headers only.")
    add("- Raw inputs: read-only; hash-verified before use.")
    add("- Parent artifacts (Phase 1 spec, Gate 2B materializer and outputs): "
        "read-only; hashes re-verified.")
    add("")
    add("## 8. Next step")
    add("- Run the independent verifier gate2d_verify.py (separately authored; "
        "no import of this materializer). No training, evaluation, checkpointing, "
        "or threshold tuning is authorized at any point in Gate 2D.")
    return "\n".join(L) + "\n"


def stage_materialize():
    t_start = time.time()
    print("=== GATE 2D MATERIALIZE (Phases 6-8) ===", flush=True)
    gate_results = []

    def gate(name, ok, detail=""):
        gate_results.append({"gate": name, "status": "PASS" if ok else "FAIL",
                             "detail": detail})
        print("[GATE] %s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
        if not ok:
            print(STOP_WRITE)
            raise SystemExit(3)

    gate("G3_input_hashes", verify_inputs(), "raw inputs verified")
    gate("G4b_parent_hashes", verify_parents(), "phase1 spec + gate2b script unchanged")
    prov = []
    for name, path, expect in APPROVED_SOURCES:
        got = file_sha256(path)
        ok = (got == expect)
        prov.append({"name": name, "path": path, "sha256": got, "expected": expect,
                     "match": ok})
        gate("G4_provenance_%s" % name, ok, got[:16])
    ok, detail = ast_guard()
    gate("G14_no_forbidden_literals", ok, detail)
    present = [f for f in OUTPUT_FILES if os.path.exists(os.path.join(OUT_DIR, f))]
    gate("G15_no_overwrite", not present, ",".join(present) if present else "none present")
    du = shutil.disk_usage(OUT_DIR)
    gate("G15b_disk_space", du.free >= 8 * 1024 ** 3, "free_bytes=%d" % du.free)

    nsl = parse_nsl_store()
    unsw = parse_unsw_store()
    problems, recon_summary = check_reconciliation(nsl, unsw)
    recon_summary = json_safe(recon_summary)
    gate("G5_reconciliation", not problems,
         "; ".join(problems) if problems else "all counts match")

    nsl_conf_gi = set(int(i) for i in np.nonzero((nsl["g_n0"] > 0) & (nsl["g_n1"] > 0))[0])
    unsw_conf_gi = set(int(i) for i in np.nonzero((unsw["g_n0"] > 0) & (unsw["g_n1"] > 0))[0])
    pmap_nsl = assign_dataset(nsl["gkeys"], nsl_conf_gi)
    pmap_unsw = assign_dataset(unsw["gkeys"], unsw_conf_gi)
    pmap_nsl2 = assign_dataset(nsl["gkeys"], nsl_conf_gi)
    pmap_unsw2 = assign_dataset(unsw["gkeys"], unsw_conf_gi)
    gate("G9_partition_second_pass",
         pmap_nsl == pmap_nsl2 and pmap_unsw == pmap_unsw2,
         "deterministic re-assignment identical")
    signature = compute_signature(pmap_nsl, pmap_unsw)
    print("[MAT] partition signature sha256=%s" % signature, flush=True)

    gp_nsl = np.full(len(nsl["gkeys"]), PART_EXCLUDED, np.uint8)
    for gi, key in enumerate(nsl["gkeys"]):
        v = pmap_nsl.get(key)
        if v is not None:
            gp_nsl[gi] = v
    gp_unsw = np.full(len(unsw["gkeys"]), PART_EXCLUDED, np.uint8)
    for gi, key in enumerate(unsw["gkeys"]):
        v = pmap_unsw.get(key)
        if v is not None:
            gp_unsw[gi] = v
    assign_ok = (len(pmap_nsl) == len(nsl["gkeys"]) - len(nsl_conf_gi)
                 and len(pmap_unsw) == len(unsw["gkeys"]) - len(unsw_conf_gi))
    excl_nsl_g = int((gp_nsl == PART_EXCLUDED).sum())
    excl_nsl_r = int(nsl["g_n"][gp_nsl == PART_EXCLUDED].sum())
    excl_unsw_g = int((gp_unsw == PART_EXCLUDED).sum())
    excl_unsw_r = int(unsw["g_n"][gp_unsw == PART_EXCLUDED].sum())
    support_nsl = holdout_support(gp_nsl, nsl["g_n"], nsl["g_n0"], nsl["g_n1"])
    support_unsw = holdout_support(gp_unsw, unsw["g_n"], unsw["g_n0"], unsw["g_n1"])
    gp_all = np.concatenate([gp_nsl, gp_unsw])
    gn_all = np.concatenate([nsl["g_n"], unsw["g_n"]])
    gn0_all = np.concatenate([nsl["g_n0"], unsw["g_n0"]])
    gn1_all = np.concatenate([nsl["g_n1"], unsw["g_n1"]])
    support_all = holdout_support(gp_all, gn_all, gn0_all, gn1_all)
    support_ok = all(
        rec["rows"] > 0 and rec["label0_rows"] > 0 and rec["label1_rows"] > 0
        for sup in (support_nsl, support_unsw, support_all)
        for rec in sup.values())
    gate("G6_G7_partition_invariants",
         assign_ok and excl_nsl_g == RECON["nsl_binconf_groups"]
         and excl_nsl_r == RECON["nsl_binconf_rows"]
         and excl_unsw_g == RECON["unsw_binconf_groups"]
         and excl_unsw_r == RECON["unsw_binconf_rows"]
         and support_ok,
         "assigned=%s excluded(nsl)=%d/%d excluded(unsw)=%d/%d b2_support=%s"
         % (assign_ok, excl_nsl_g, excl_nsl_r, excl_unsw_g, excl_unsw_r,
            "ok" if support_ok else "FAIL"))

    rowpart_nsl = gp_nsl[nsl["gid"]]
    rowpart_unsw = gp_unsw[unsw["gid"]]
    counts_m1 = counts_from_rowpart(rowpart_nsl)
    counts_m2 = counts_from_rowpart(rowpart_unsw)

    m3_records, m3_info = build_m3(nsl, unsw, rowpart_nsl, rowpart_unsw)
    m1_records, m1_info = build_m1(nsl, rowpart_nsl)
    m2_records, m2_info = build_m2(unsw, rowpart_unsw)
    routing_ok = all(
        m3_info["service_routing"][src][p]["known"]
        + m3_info["service_routing"][src][p]["missing"]
        + m3_info["service_routing"][src][p]["unknown"]
        == (counts_m1 if src == "nsl" else counts_m2)[p]
        for src in ("nsl", "unsw") for p in ("train", "val", "test"))
    gate("G13a_in_memory_invariants",
         m3_info["bad_mask_rows"] == 0 and m3_info["bad_range_rows"] == 0
         and m1_info["bad_range_cells"] == 0 and m2_info["bad_range_cells"] == 0
         and routing_ok,
         "range/mask violations zero; service routing reconciles=%s" % routing_ok)

    reg_counts, rec_reg, rec_exc = write_registry_and_excluded(nsl, unsw, gp_nsl, gp_unsw)
    gate("G10_registry_counts",
         reg_counts["registry_rows"] == (RECON["nsl_distinct_tuples"]
                                         + RECON["unsw_distinct_tuples"])
         and reg_counts["excluded_rows"] == RECON["conflict_groups_total"],
         "registry_rows=%d excluded_rows=%d"
         % (reg_counts["registry_rows"], reg_counts["excluded_rows"]))

    rowpart_all = np.concatenate([rowpart_nsl, rowpart_unsw])
    y_all = np.concatenate([nsl["yrow"], unsw["yrow"]])
    part_counts = {"m1": counts_from_rowpart(rowpart_nsl),
                   "m2": counts_from_rowpart(rowpart_unsw),
                   "m3": counts_from_rowpart(rowpart_all)}
    label_tables = {"m1": label_counts(nsl["yrow"], rowpart_nsl),
                    "m2": label_counts(unsw["yrow"], rowpart_unsw),
                    "m3": label_counts(y_all, rowpart_all)}
    summary = {
        "m1": add_share_pct(partition_summary(
            gp_nsl, nsl["g_n"], nsl["g_n0"], nsl["g_n1"]), RECON["effective_nsl"]),
        "m2": add_share_pct(partition_summary(
            gp_unsw, unsw["g_n"], unsw["g_n0"], unsw["g_n1"]), RECON["effective_unsw"]),
        "m3": add_share_pct(partition_summary(
            gp_all, gn_all, gn0_all, gn1_all), RECON["effective_total"])}
    effective_nsl = int((rowpart_nsl != PART_EXCLUDED).sum())
    effective_unsw = int((rowpart_unsw != PART_EXCLUDED).sum())
    gate("G11_effective_rows",
         effective_nsl == RECON["effective_nsl"]
         and effective_unsw == RECON["effective_unsw"]
         and effective_nsl + effective_unsw == RECON["effective_total"],
         "nsl=%d unsw=%d total=%d"
         % (effective_nsl, effective_unsw, effective_nsl + effective_unsw))

    warnings = []
    for model in ("m1", "m2", "m3"):
        for pname in ("train", "val", "test"):
            pct = summary[model][pname]["share_pct"]
            target = 80.0 if pname == "train" else 10.0
            if abs(pct - target) > 2.0:
                warnings.append(
                    "SHARE-DEVIATION: %s/%s actual=%.4f%% target=%.1f%% "
                    "(group-disjoint hash; reported, not adjusted)"
                    % (model, pname, pct, target))
    for src, sup in (("nsl", support_nsl), ("unsw", support_unsw)):
        warnings.append(
            "B2-HOLDOUT: %s val groups=%d rows=%d (groups<30: %d / %d rows); "
            "test groups=%d rows=%d (groups<30: %d / %d rows); small groups are "
            "no longer forced to train (F.3 clause superseded)."
            % (src, sup["val"]["groups"], sup["val"]["rows"],
               sup["val"]["groups_lt30"], sup["val"]["rows_in_groups_lt30"],
               sup["test"]["groups"], sup["test"]["rows"],
               sup["test"]["groups_lt30"], sup["test"]["rows_in_groups_lt30"]))
    warnings.append("B2-POLICY: group-disjoint hash-modulo (owner-confirmed "
                    "full-digest reading, spec v1.1); r=int.from_bytes("
                    "BLAKE2b-128(ASCII('42')||key16),'big')%100; r<80 train, "
                    "80<=r<90 val, r>=90 test; whole groups; no minimum-size "
                    "rule; measured shares recorded in stage_counts.")
    total_small_g = int((gn_all < SMALL_GROUP_ROWS).sum())
    total_small_r = int(gn_all[gn_all < SMALL_GROUP_ROWS].sum())
    warnings.append("SMALL-GROUPS (informational): %d groups / %d eligible rows "
                    "have <30 rows; no forcing; composition measured."
                    % (total_small_g, total_small_r))
    for model, info in (("m1", m1_info), ("m2", m2_info)):
        for j, p in enumerate(info["numeric"]):
            if p["degenerate_zero_range"]:
                if model == "m1":
                    col = 0 if j == 0 else j + 3
                else:
                    col = 6 + j if j <= 6 else j + 7
                warnings.append("DEGENERATE: %s numeric index %d (raw col %d) has zero "
                                "train range; mapped to constant 0.0 and flagged."
                                % (model, j, col))
    unseen_total = sum(m1_info["unseen_counts"].values()) + \
        sum(m2_info["unseen_counts"].values())
    if unseen_total:
        warnings.append("UNSEEN-CATEGORIES: %d occurrences mapped to all-zero blocks "
                        "(counters recorded in manifest)." % unseen_total)
    warnings.append("B1-M3-SERVICE: full-retention vocabulary K=%d (cap removed); "
                    "codes 0=unknown, 1=missing('%s'), 2..K+1 known; feature = "
                    "code/(K+1); routing counts recorded (no silent fallback)."
                    % (m3_info["service_vocab_size"], SERVICE_MISSING_TOKEN))
    warnings.append("DOC-VARIANCE (non-blocking): STEP3 report / pipeline source use "
                    "V1-style label taxonomy placements; approved "
                    "V2_SOURCE_LABEL_MAPPING.md governs; binary target insensitive.")
    warnings.append("ORDER-VARIANCE (recorded): M1/M2 numeric order "
                    "log1p->clip->minmax (spec C.4/D.4); M3 order "
                    "clip->log1p->minmax (approved Config C); each implemented as "
                    "specified for its model.")
    warnings.append("M2 DECISION (recorded): clip percentiles and min-max statistics "
                    "computed on median-imputed training columns (frozen train-fit).")
    warnings.append("SEALED: internal test partitions created once; no stage loads "
                    "their contents; verify checks sha256 and npy headers only.")

    ts = utc_now()
    script_path = os.path.abspath(__file__)
    script_name = os.path.basename(script_path)
    script_rec = sha_record(script_path)
    spec_rec = sha_record(SPEC_PATH)

    def params_hash(obj):
        blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    fitting = {
        "m1": dict(m1_info, params_sha256=params_hash(m1_info)),
        "m2": dict(m2_info, params_sha256=params_hash(m2_info)),
        "m3": dict(m3_info, params_sha256=params_hash(m3_info)),
    }

    stage_counts = {
        "gate": "2D",
        "stage": "materialize",
        "timestamp_utc": ts,
        "spec_sha256": spec_rec["sha256"],
        "spec_bytes": spec_rec["bytes"],
        "parents": {
            "phase1_design_spec.md": PARENT_PHASE1_SPEC_SHA256,
            "gate2b_materialize.py": PARENT_GATE2B_SCRIPT_SHA256},
        "inputs": [{"dataset": s["dataset"], "file_id": s["file_id"], "path": s["path"],
                    "sha256": s["sha256"], "bytes": s["size"]} for s in RAW_INPUTS],
        "stage1_boundary": {
            "raw_pool_rows": recon_summary["raw_pool_total"],
            "boundary_drops": unsw["boundary_info"],
            "post_boundary_rows": recon_summary["post_boundary_total"]},
        "stage2_conflicts": {
            "nsl": {"groups": excl_nsl_g, "rows": excl_nsl_r},
            "unsw": {"groups": excl_unsw_g, "rows": excl_unsw_r},
            "total": {"groups": excl_nsl_g + excl_unsw_g,
                      "rows": excl_nsl_r + excl_unsw_r}},
        "stage3_effective": {"nsl": effective_nsl, "unsw": effective_unsw,
                             "total": effective_nsl + effective_unsw},
        "reconciliation": recon_summary,
        "partitions": {
            "signature_sha256": signature,
            "seed": PARTITION_SEED,
            "algorithm": "B2 group-disjoint hash-modulo (owner-confirmed full-"
                         "digest reading, spec v1.1): BLAKE2b-128(ASCII('42')"
                         "||key16); r=int.from_bytes(digest,'big')%100 (full "
                         "16-byte digest); r<80 train, 80<=r<90 val, r>=90 "
                         "test; whole groups; no minimum-size rule",
            "m1": {"by_partition_rows": part_counts["m1"],
                   "groups": summary["m1"], "holdout_support": support_nsl},
            "m2": {"by_partition_rows": part_counts["m2"],
                   "groups": summary["m2"], "holdout_support": support_unsw},
            "m3": {"by_partition_rows": part_counts["m3"],
                   "groups": summary["m3"], "holdout_support": support_all}},
        "labels": label_tables,
        "fitting": fitting,
        "registry": dict(reg_counts, sha256=rec_reg["sha256"]),
        "excluded_groups_sha256": rec_exc["sha256"],
        "outputs": [script_rec, spec_rec] + m1_records + m2_records + m3_records
                   + [rec_reg, rec_exc],
        "warnings": warnings,
    }
    sc_path = os.path.join(OUT_DIR, "stage_counts.json")
    with open(sc_path, "w", encoding="utf-8") as fh:
        json.dump(stage_counts, fh, indent=2, sort_keys=True, ensure_ascii=True)
        fh.write("\n")
    rec_sc = sha_record(sc_path)

    report_path = os.path.join(OUT_DIR, "materialization_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(build_report_text(stage_counts, fitting, warnings))
    rec_rep = sha_record(report_path)

    manifest = {
        "gate": "2D",
        "stage": "materialize",
        "timestamp_utc": ts,
        "spec": {"path": SPEC_PATH, "sha256": spec_rec["sha256"],
                 "bytes": spec_rec["bytes"],
                 "parents": {
                     "phase1_design_spec.md": {
                         "path": PARENT_PHASE1_SPEC,
                         "sha256": PARENT_PHASE1_SPEC_SHA256},
                     "gate2b_materialize.py": {
                         "path": PARENT_GATE2B_SCRIPT,
                         "sha256": PARENT_GATE2B_SCRIPT_SHA256}}},
        "script": {"file": script_name, "sha256": script_rec["sha256"],
                   "bytes": script_rec["bytes"]},
        "inputs": stage_counts["inputs"],
        "approved_sources": prov,
        "reconciliation": recon_summary,
        "stage_summary": {
            "raw_pool_rows": stage_counts["stage1_boundary"]["raw_pool_rows"],
            "boundary_drops": len(unsw["boundary_info"]),
            "post_boundary_rows": stage_counts["stage1_boundary"]["post_boundary_rows"],
            "conflicts": stage_counts["stage2_conflicts"],
            "effective": stage_counts["stage3_effective"]},
        "partition": {
            "seed": PARTITION_SEED,
            "algorithm": "Gate2D B2 group-disjoint hash-modulo (supersedes F.3 "
                         "deficit allocation and small-group forcing; owner-"
                         "confirmed full-digest reading, spec v1.1); "
                         "BLAKE2b-128(data=ASCII('42')||group_key_16B); "
                         "r=int.from_bytes(digest,'big')%100 (full 16-byte "
                         "digest); r<80 train, 80<=r<90 val, r>=90 test; "
                         "whole groups; Policy A exclusions unchanged",
            "order_key": "BLAKE2b-128(data=ASCII('42') || group_key_16B)",
            "signature_sha256": signature,
            "m1_summary": summary["m1"],
            "m2_summary": summary["m2"],
            "m3_summary": summary["m3"],
            "holdout_support": {"m1": support_nsl, "m2": support_unsw,
                                "m3": support_all}},
        "fitting": fitting,
        "outputs": [script_rec, spec_rec] + m1_records + m2_records + m3_records
                   + [rec_reg, rec_exc, rec_sc, rec_rep],
        "warnings": warnings,
        "safeguards": {
            "protected_paths_accessed": False,
            "sealed_test_created_not_loaded": True,
            "training_or_gpu_used": False,
            "raw_inputs_modified": False,
            "external_test_file_accessed": False,
            "outputs_no_overwrite": True},
        "gate_results": gate_results,
    }
    man_path = os.path.join(OUT_DIR, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, ensure_ascii=True)
        fh.write("\n")
    rec_man = sha_record(man_path)

    sha_files = ([script_rec, spec_rec] + m1_records + m2_records + m3_records
                 + [rec_reg, rec_exc, rec_sc, rec_rep, rec_man])
    sha_lines = ["%s  %s" % (r["sha256"], r["file"])
                 for r in sorted(sha_files, key=lambda r: r["file"])]
    with open(os.path.join(OUT_DIR, "sha256.txt"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("\n".join(sha_lines) + "\n")

    missing = [f for f in OUTPUT_FILES if not os.path.exists(os.path.join(OUT_DIR, f))]
    gate("G13b_outputs_written", not missing,
         "missing=%s" % missing if missing else "all 15 output files present")
    print("[MAT] elapsed=%.1fs" % (time.time() - t_start), flush=True)
    print("MATERIALIZE OK \u2014 ALL GATES PASSED; 15 OUTPUT FILES WRITTEN; "
          "INDEPENDENT VERIFICATION REQUIRED; TRAINING NOT AUTHORIZED", flush=True)
    raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser(description="Gate 2D materializer (fail-closed)")
    parser.add_argument("command", choices=["t08", "materialize"])
    args = parser.parse_args()
    if args.command == "t08":
        failures = run_t08()
        sys.exit(1 if failures else 0)
    failures = run_t08(verbose=False)
    if failures:
        sys.exit(1)
    if not verify_parents():
        print(STOP_PARENT)
        sys.exit(1)
    stage_materialize()


if __name__ == "__main__":
    main()
