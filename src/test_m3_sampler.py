"""CPU unit test of the M3 equal25 quota sampler (synthetic indices only)."""
import copy, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train_m3 import QuotaSampler, STRATA, seed64  # noqa: E402

strata = {"nsl0": np.arange(0, 37), "nsl1": np.arange(100, 130), "unsw0": np.arange(1000, 1500), "unsw1": np.arange(5000, 5090)}
B = 16  # 4 per stratum

# 1. Composition: every batch has exactly B/4 rows from each stratum.
s = QuotaSampler(strata, B, "equal25", epoch_index=0)
batches = [s.next_batch() for _ in range(40)]
for b in batches:
    assert len(b) == B
    for k in STRATA:
        assert np.isin(b, strata[k]).sum() == B // 4, "quota violated"
print("composition: OK (4 per stratum in all 40 batches)")

# 2. Without replacement within a permutation; wrap-reshuffle on exhaustion.
nsl1 = np.concatenate([b[np.isin(b, strata["nsl1"])] for b in batches])  # 160 draws from 30 rows
first = nsl1[:30]
assert len(set(first.tolist())) == 30, "duplicate inside first permutation"
assert s.state["nsl1"]["counter"] == 160 // 30, f"counter {s.state['nsl1']['counter']}"
assert any(e["stratum"] == "nsl1" for e in s.events)
print(f"wrap-reshuffle: OK (nsl1 counter={s.state['nsl1']['counter']}, events={len(s.events)})")

# 3. Determinism: same epoch -> same sequence; different epoch -> different sequence.
a = QuotaSampler(strata, B, "equal25", 0); c = QuotaSampler(strata, B, "equal25", 1)
seq_a = [a.next_batch() for _ in range(40)]
assert all(np.array_equal(x, y) for x, y in zip(seq_a, batches)), "not deterministic"
assert not all(np.array_equal(x, y) for x, y in zip([c.next_batch() for _ in range(40)], batches))
print("determinism: OK (same epoch identical, next epoch different)")

# 4. Resume: rebuilding from saved state continues the exact same sequence (including across a reshuffle).
r = QuotaSampler(strata, B, "equal25", 0)
for _ in range(17):
    r.next_batch()
saved = copy.deepcopy(r.state)
resumed = QuotaSampler(strata, B, "equal25", 0, state=saved)
assert all(np.array_equal(r.next_batch(), resumed.next_batch()) for _ in range(23)), "resume diverged"
print("resume continuity: OK (23 batches identical after restoring state at batch 17)")

# 5. Seed derivation is stable and field-sensitive.
assert seed64("nsl0", 0, 0, "equal25") == seed64("nsl0", 0, 0, "equal25")
assert len({seed64(t, e, k, "equal25") for t in STRATA for e in range(3) for k in range(3)}) == 36
print(f"seed64: OK (example nsl0/0/0 = {seed64('nsl0', 0, 0, 'equal25')})")
print("ALL SAMPLER TESTS PASSED")
