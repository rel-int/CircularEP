"""Time a training epoch of vision.train with either engine.

    python -m vision.tools.bench_fast --dataset cifar10|cifar100|imagenet32
                                      [--engine fast|jax] [--steps 300] [--ckpt X_best.pkl]

Runs the inner loop of vision.train.run (same batches, key splits and per-step work,
spectral projection included) for --steps steps after an untimed warmup of 20 steps, and
the per-epoch evaluation once. Prints ms/step and s/epoch = steps per epoch x ms/step +
evaluation. Run from the repository root on an idle GPU.
"""
import argparse
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from core import train as T
from vision import data as D, model as M, train as VT

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=tuple(VT.PRESETS))
ap.add_argument("--engine", default="fast", choices=("fast", "jax"))
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--ckpt", default=None)
args = ap.parse_args()

params, cfg = VT.build_preset(args.dataset, 0)
if args.ckpt:
    with open(args.ckpt, "rb") as fh:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(fh)["params"])
c = {**VT.DEFAULTS, **cfg}
bs = c["bs"]
if args.dataset == "imagenet32":
    (Xtr, Ytr, Xte, Yte), get_batch = VT.load_imagenet32()
else:
    Xtr, Ytr, Xte, Yte = (D.get_cifar100 if args.dataset == "cifar100" else D.get_cifar10)(D.DEFAULT_ROOT)
    get_batch = jax.jit(lambda key, idx: (D.augment(key, Xtr[idx]), Ytr[idx]))
NTR = Xtr.shape[0]
spe = NTR // bs
sched = T.make_schedule(c["lr"], c["lr_cycles"], c["epochs"] * spe, c["lr_floor_frac"])
perm = np.asarray(jax.random.permutation(jax.random.PRNGKey(1), NTR))
W, N = 20, args.steps

if args.engine == "fast":
    from vision.fast import Engine
    eng = Engine(params, c, sched)
    key = eng.train_epoch(jax.random.PRNGKey(2), perm, W, get_batch)[0]
    t0 = time.perf_counter()
    eng.train_epoch(key, perm[W * bs:], N, get_batch)
    dt = time.perf_counter() - t0
    params = eng.params()
else:
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.add_decayed_weights(c["wd"]),
                      optax.adam(sched))
    st = opt.init(params)
    step = VT.make_train_step(M, c, opt)
    proj = jax.jit(lambda p: M.project_spectral(p, cap=c["cap"]))
    key = jax.random.PRNGKey(2)
    for i in range(W + N):
        if i == W:
            jax.block_until_ready(params)
            t0 = time.perf_counter()
        key, ka, ks = jax.random.split(key, 3)
        x, y = get_batch(ka, perm[i * bs:(i + 1) * bs])
        params, st, logs = step(params, st, x, y, ks)
        params = proj(params)
    jax.block_until_ready(params)
    dt = time.perf_counter() - t0

ev = [T.make_eval_fn(M, c["eval_free_aa"]), T.make_eval_fn(M, c["eval_free"])]
for f in ev:
    T.evaluate(f, params, Xte[:1000], Yte[:1000])
t1 = time.perf_counter()
accs = [T.evaluate(f, params, Xte, Yte) for f in ev]
t_eval = time.perf_counter() - t1
ms = 1000 * dt / N
print(f"[{args.dataset} {args.engine} {args.ckpt or 'init'}] {ms:.2f} ms/step, steps {ms * spe / 1000:.1f} s/epoch "
      f"+ eval {t_eval:.1f} s = {ms * spe / 1000 + t_eval:.1f} s/epoch  (acc aa/plain {accs[0]:.4f}/{accs[1]:.4f})")
