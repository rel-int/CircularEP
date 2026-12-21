"""Compare the fast engine (vision.fast) with the JAX training step.

References are the JAX path at matmul precision "highest" (true FP32) and
"tensorfloat32" (the precision it trains with, i.e. the noise floor). On one real
training batch (unaugmented, the first B images) it prints
  * free state (u, s): relative error to highest, and the one-sweep relative residual
    of each free state under the exact map (median / max over samples), i.e. the
    Anderson convergence after the training free-phase iterations;
  * gradient of every leaf (EP weight gradient + variance penalty, readout
    gradient): cosine / relative error to highest;
  * a 2-step rollout (Adam at constant lr + spectral projection): relative error of
    the parameter change of every leaf to highest.

    python -m vision.tools.cmp_fast --dataset cifar10|cifar100|imagenet32 [--ckpt X_best.pkl]
                                    [--sign 1|-1]

--ckpt omitted = the seed-0 initial weights. Run from the repository root.
"""
import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

from core import ep as E
from vision import data as D, fast as FE, model as M, train as VT
from vision.imagenet32 import data as ID

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=tuple(VT.PRESETS))
ap.add_argument("--ckpt", default=None)
ap.add_argument("--sign", type=float, default=1.0)
args = ap.parse_args()

params, cfg = VT.build_preset(args.dataset, 0)
if args.ckpt:
    with open(args.ckpt, "rb") as fh:
        params = pickle.load(fh)["params"]
params = jax.tree_util.tree_map(lambda a: jnp.asarray(np.asarray(a, np.float32)), params)
c = {**VT.DEFAULTS, **cfg}
B = c["bs"]
if args.dataset == "imagenet32":
    xtr, ytr, _, _, mean, std = ID.get_imagenet32(device=False)
    X = ID.normalize(jnp.asarray(np.asarray(xtr[:2 * B])), mean, std)
    Y = jnp.asarray(ytr[:2 * B])
else:
    X, Y = (D.get_cifar100 if args.dataset == "cifar100" else D.get_cifar10)(D.DEFAULT_ROOT)[:2]
    X, Y = X[:2 * B], Y[:2 * B]
batches = [(X[i * B:(i + 1) * B], Y[i * B:(i + 1) * B].astype(jnp.int32)) for i in range(2)]
keys = [jax.random.PRNGKey(7), jax.random.PRNGKey(8)]
signs = [float(jnp.where(jax.random.bernoulli(k, 0.5), 1.0, -1.0)) for k in keys]
key0 = next(k for k in (jax.random.PRNGKey(i) for i in range(100))
            if float(jnp.where(jax.random.bernoulli(k, 0.5), 1.0, -1.0)) == args.sign)
grab = optax.GradientTransformation(lambda p: p, lambda u, s, p=None: (jax.tree_util.tree_map(jnp.zeros_like, u), u))
lr = c["lr"]
chain = optax.chain(optax.clip_by_global_norm(1.0), optax.add_decayed_weights(c["wd"]), optax.adam(lr))


def residual(z):
    """One-sweep relative residual of a free state under the exact (highest) map."""
    with jax.default_matmul_precision("highest"):
        th = params["theta"]
        h3 = VT.stem_forward(th, batches[0][0])[-1]
        return np.asarray(E.free_phase_mask(M, th, tuple(map(jnp.asarray, z)), h3, 0.0)[1])


def jax_side(prec):
    with jax.default_matmul_precision(prec):
        th = params["theta"]
        x, y = batches[0]
        z = E.free_phase(M, th, VT.stem_forward(th, x)[-1], c["free"])
        z = jax.tree_util.tree_map(np.asarray, z)
        _, g, _ = VT.make_train_step(M, c, grab)(params, grab.init(params), x, y, key0)
        step = VT.make_train_step(M, c, chain)
        proj = jax.jit(lambda p: M.project_spectral(p, cap=c["cap"]))
        p, st = params, chain.init(params)
        for (xb, yb), k in zip(batches, keys):
            p, st, _ = step(p, st, xb, yb, k)
            p = proj(p)
    return z, residual(z), jax.tree_util.tree_map(np.asarray, g), jax.tree_util.tree_map(np.asarray, p)


def fast_side():
    eng = FE.Engine(params, c, lambda k: lr)
    t = lambda a: torch.from_dlpack(jnp.asarray(a))
    x, y = batches[0]
    eng.x.copy_(t(x)), eng.y.copy_(t(y))
    eng.beta.fill_(args.sign * c["beta"])
    eng._forward_grads()
    z = tuple(a.detach().cpu().numpy() for a in eng.z_free)
    r = residual(z)
    g = jax.tree_util.tree_map(lambda a: a.detach().cpu().numpy().copy(), eng.g)
    for (xb, yb), k, sg in zip(batches, keys, signs):
        k1 = eng.count + 1
        eng.x.copy_(t(xb)), eng.y.copy_(t(yb))
        eng.beta.fill_(sg * c["beta"])
        eng.hyp.copy_(torch.tensor([lr, 1 - 0.9 ** k1, 1 - 0.999 ** k1]))
        eng._step()
        eng.count += 1
    return z, r, g, jax.tree_util.tree_map(np.asarray, eng.params())


def cmp(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    nb = np.linalg.norm(b)
    return a @ b / (np.linalg.norm(a) * nb + 1e-30), np.linalg.norm(a - b) / (nb + 1e-30)


ref = jax_side("highest")
cols = {"tf32": jax_side("tensorfloat32"), "fast": fast_side()}
names = ["/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)
         for path, _ in jax.tree_util.tree_flatten_with_path(params)[0]]
p0 = jax.tree_util.tree_leaves(params)

print(f"[{args.dataset} {args.ckpt or 'init'} B={B} sign={args.sign:+g}]")
print("free state rel err vs highest: " + ", ".join(
    f"{n} u {cmp(v[0][0], ref[0][0])[1]:.2e} s {cmp(v[0][1], ref[0][1])[1]:.2e}" for n, v in cols.items()))
print("free one-sweep residual (median / max): " + ", ".join(
    f"{n} {np.median(v[1]):.2e} / {v[1].max():.2e}" for n, v in [("highest", ref)] + list(cols.items())))
print(f"{'leaf':16s} {'grad tf32':>17s} {'grad fast':>17s}   {'2-step tf32':>11s} {'2-step fast':>11s}  {'|g_hi|':>9s}")
gl = {n: jax.tree_util.tree_leaves(v[2]) for n, v in cols.items()}
pl = {n: jax.tree_util.tree_leaves(v[3]) for n, v in cols.items()}
gref, pref = jax.tree_util.tree_leaves(ref[2]), jax.tree_util.tree_leaves(ref[3])
for i, nm in enumerate(names):
    gc = [cmp(gl[n][i], gref[i]) for n in cols]
    pc = [cmp(pl[n][i] - p0[i], pref[i] - p0[i])[1] for n in cols]
    print(f"{nm:16s} " + " ".join(f"{a:8.5f}/{b:8.2e}" for a, b in gc)
          + "   " + " ".join(f"{e:11.2e}" for e in pc) + f"  {np.linalg.norm(gref[i]):9.2e}")
