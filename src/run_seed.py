"""
Runs a frozen v2 training runner with a different random seed, without editing the frozen (hash-pinned) runner.

  python run_seed.py task1 --seed 43 --model M1 --run-name clip_cosine_lr5e4_seed43
  python run_seed.py task2 --seed 43 --model M1 --run-name clip_cosine_lr5e4_seed43

The runners read the module constant SEED at run time (initial weights, per-epoch shuffle default_rng(SEED + epoch),
and the run identity), so setting it before main() changes exactly those and nothing else. The seed is recorded in
the run's identity, which also stops a resume with a different seed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
task = sys.argv.pop(1)
i = sys.argv.index("--seed")
seed = int(sys.argv[i + 1])
del sys.argv[i:i + 2]

import ids_v2_train as t1  # noqa: E402
t1.SEED = seed
if task == "task1":
    t1.main()
elif task == "task2":
    import ids_v2_train_mc as mc  # noqa: E402
    mc.SEED = seed
    mc.main()
else:
    raise SystemExit("first argument must be task1 or task2")
