"""Time the fast engine on the training loop, with the phases split.

    python -m recursive.tools.bench [--ckpt best.pkl] [--batches 12] [--seed 0]

Replays recursive.fast.train's inner loop (loop counts ~ U[n_sup_min, n_sup_max],
cold first loop, prune schedule, optimiser step, y carried) on fixed un-augmented
training batches, after warmup and one untimed batch. Phases are timed with CUDA
events around the engine's library calls on its stream; "wall" is host time with a
sync per batch. Reports ms per loop (mean over all loops) per phase and by loop kind,
and s/epoch = wall ms/loop x (ep_size // bs) x mean loop count. --ckpt omitted = the
seed-0 initial weights (untrained). Run on an idle GPU; REC_FAST_FP32_MASTER=0
selects the FP16/BF16 storage variant.
"""
import argparse
import collections
import pickle
import time

import jax
import numpy as np
import torch

from sudoku import data as D
from recursive import fast as FE, model as M, pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=None)
ap.add_argument("--batches", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

cfg = P.merge_cfg(dict(P.DEFAULTS))
M.configure(cfg)
if args.ckpt:
    with open(args.ckpt, "rb") as f:
        params = pickle.load(f)["params"]
else:
    params = M.project_spectral(M.init_params(jax.random.PRNGKey(0), cfg), cap=cfg["cap"], n_iter=8)
params = jax.tree_util.tree_map(lambda a: np.asarray(a, np.float32), params)
BS = int(cfg["bs"])
spe = int(cfg["ep_size"]) // BS
total_steps = int(round(cfg["epochs"] * spe * (cfg["n_sup_min"] + cfg["n_sup_max"]) / 2.0))
eng = FE.RecursiveFastEngine(cfg, params, total_steps)
eng.warmup()

PHASES = {"rec_prep_weights_and_embed": "embed", "rec_free_phase": "free",
          "rec_prune_select": "prune", "rec_nudged_and_grads": "nudged+grads",
          "rec_adam_proj_ema": "adam"}
pending = []


class TimedLib:
    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        fn = getattr(self._lib, name)
        if name not in PHASES:
            return fn

        def wrapped(*a):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(eng.stream)
            r = fn(*a)
            e1.record(eng.stream)
            pending.append((PHASES[name], e0, e1))
            return r
        return wrapped


eng.lib = TimedLib(eng.lib)
puz, sol = D.load_split("train", None)
sched = P.parse_prune_sched(cfg["prune_sched"])
rng = np.random.default_rng(args.seed)
perm_rng = np.random.default_rng(args.seed + 1)

tot = collections.defaultdict(float)
by_kind = collections.defaultdict(lambda: collections.defaultdict(float))
n_kind = collections.Counter()
n_loops_all, wall = 0, 0.0
for bi in range(args.batches + 1):
    px = puz[bi * BS:(bi + 1) * BS].astype(np.uint8)
    py = (sol[bi * BS:(bi + 1) * BS] - 1).astype(np.uint8)
    n_loops = P.draw_n_loops(cfg, rng)
    torch.cuda.synchronize()
    pending.clear()
    t0 = time.perf_counter()
    with torch.cuda.stream(eng.stream):
        eng._px_dev.copy_(torch.from_numpy(px))
        eng._py_dev.copy_(torch.from_numpy(py))
        eng._y_carry.zero_()
    kinds = []
    for n in range(n_loops):
        prune_k = P.prune_rows_for_loop(sched, n, BS)
        pos_t = None
        if 0 < prune_k < BS:
            with torch.cuda.stream(eng.stream):
                eng._pos_perm_dev.copy_(torch.from_numpy(perm_rng.permutation(BS).astype(np.int32)))
            pos_t = eng._pos_perm_dev
        kinds.append("cold" if n == 0 else ("warm_pruned" if pos_t is not None else "warm_full"))
        mark = len(pending)
        eng._run_stage_grads(eng.params, eng.grads_buf, eng._px_dev, eng._py_dev, eng._y_carry,
                             eng._zf[3], cold=(n == 0), prune_k=prune_k, pos_perm_i32=pos_t)
        eng._optimizer_step(eng.step_count, inplace=True)
        eng.step_count += 1
        eng.ema_steps += 1
        with torch.cuda.stream(eng.stream):
            eng._y_carry, eng._y_new = eng._y_new, eng._y_carry
        pending.append(("_loop_end", mark, kinds[-1]))
    eng.stream.synchronize()
    dt = time.perf_counter() - t0
    if bi == 0:
        continue                                   # untimed: first batch after warmup
    wall += dt
    n_loops_all += n_loops
    cur = collections.defaultdict(float)
    for item in pending:
        if item[0] == "_loop_end":
            kind = item[2]
            n_kind[kind] += 1
            for k, v in cur.items():
                by_kind[kind][k] += v
            cur.clear()
            continue
        name, e0, e1 = item
        ms = e0.elapsed_time(e1)
        tot[name] += ms
        cur[name] += ms

mean_loops = (cfg["n_sup_min"] + cfg["n_sup_max"]) / 2.0
ms_loop = 1000.0 * wall / n_loops_all
print(f"[{args.ckpt or 'init'}] fp32_master={int(eng.fp32_master)} batches={args.batches} loops={n_loops_all}")
print(f"wall {ms_loop:.2f} ms/loop -> {ms_loop * spe * mean_loops / 1000.0:.1f} s/epoch "
      f"({spe} batches x {mean_loops:g} loops)")
print("per phase (ms/loop, all loops): " + ", ".join(f"{k} {v / n_loops_all:.2f}" for k, v in tot.items()))
for kind in ("cold", "warm_full", "warm_pruned"):
    if n_kind[kind]:
        print(f"  {kind:11s} n={n_kind[kind]:3d}: " +
              ", ".join(f"{k} {v / n_kind[kind]:.2f}" for k, v in by_kind[kind].items()))
