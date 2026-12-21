"""Compare sudoku.fast against the original JAX training step of sudoku.train.

    python -m sudoku.tools.cmp_step [--params ckpt.pkl|ckpt.npz] [-B 256] [--steps 2]

--params omitted = the seed-0 initial weights; a .pkl is a sudoku.train checkpoint, a
.npz has "theta/<leaf>" / "psi/<leaf>" arrays. On the first B training boards (no
augmentation), against JAX at "highest" (true FP32) and at TF32 (the precision
sudoku.train runs at), it reports:
  * the free phase: for the final iterate s of each solver, the one-sweep relative
    residual r of every sample evaluated in FP32 (the conv_tol = 1e-3 gate), the gate
    count, the gate flips against JAX highest and the energy of z_free;
  * rho(J) (core.diagnostics.spectral_radius on the first 256 validation boards);
  * the cosine / relative error of every gradient leaf for three engine settings:
    "eng" as it trains, "eng|w" with the gate of JAX highest forced, and "eng|s,w" with
    the free state and gate of JAX highest forced (the nudged phase and the gradient
    arithmetic alone). The JAX gradients come from sudoku.train.make_train_step itself,
    run with an optimiser that stores the gradient in its state; "tf32|s,w" is JAX TF32
    given the same forced free state and gate, the noise floor of the last setting;
  * an N-step rollout (step -> lr_blend -> proj): relative parameter error per step.
"""
import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

from core import diagnostics as Dg
from core import ep as E
from core import solvers as S
from sudoku import data as Dat, fast, model as M, train as T

ap = argparse.ArgumentParser()
ap.add_argument("--params", default=None)
ap.add_argument("-B", type=int, default=256)
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--skip_tol", type=float, default=None, help="engine free-phase early exit")
args = ap.parse_args()

c = dict(T.RECIPE)
M.configure(c)
if args.params is None:
    params = T.init_params(0, c)
elif args.params.endswith(".npz"):
    d = np.load(args.params)
    params = {g: {k: d[f"{g}/{k}"] for k in sub} for g, sub in T.init_params(0, c).items()}
else:
    with open(args.params, "rb") as fh:
        params = pickle.load(fh)["params"]
params = jax.tree_util.tree_map(lambda a: jnp.asarray(np.asarray(a, np.float32)), params)
theta = params["theta"]
puz, sol, vpuz, _ = Dat.get_sudoku_rrn(split_test="valid", n_test=0)
B = args.B
px, py = jnp.asarray(puz[:B]), jnp.asarray(sol[:B] - 1)
sched = T.make_schedule(c, c["ep_size"] // c["bs"])
tt = lambda a: torch.from_dlpack(jnp.asarray(a)).contiguous()


def cmp(a, b):
    a, b = np.ravel(np.asarray(a, np.float64)), np.ravel(np.asarray(b, np.float64))
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30), \
        np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)


# ------------------------------------------------------------ JAX references
def jax_free_iterate(prec):
    """The final Anderson iterate s of the original free phase (core.ep._free_phase_reduced
    with fast=True), before its closing block sweep."""
    with jax.default_matmul_precision(prec):
        x_inj = M.embed(theta, px)
        z0 = M.init_state(theta, x_inj)
        phi = lambda v: M.block_sweep(theta, z0[:-1] + (v.reshape(z0[-1].shape),), x_inj)[-1].reshape(v.shape)
        _, s = S.anderson(phi, z0[-1].reshape(B, -1), m=c["m_free"], max_iter=c["T_free"],
                          fast=True, return_x=True)
        return s.reshape(z0[-1].shape)


def free_stats(s):
    """In FP32: z = sweep(lift(s)), the per-sample gate residual r, the gate and E(z)/B."""
    with jax.default_matmul_precision("highest"):
        x_inj = M.embed(theta, px)
        z0 = M.init_state(theta, x_inj)
        z = M.block_sweep(theta, z0[:-1] + (jnp.asarray(s),), x_inj)
        w, r = E.free_phase_mask(M, theta, z, x_inj, c["conv_tol"])
        return z, np.asarray(w), np.asarray(r), float(M.energy_internal(theta, z, x_inj)) / B


grab = optax.GradientTransformation(
    init=lambda p: jax.tree_util.tree_map(jnp.zeros_like, p),
    update=lambda g, s, p=None: (jax.tree_util.tree_map(jnp.zeros_like, g), g))


def jax_grads(prec, z=None, w=None):
    """The gradient of the original step; with (z, w) its free phase and gate are
    replaced by z and w (core.ep is patched while the step traces)."""
    fp, fm = E.free_phase, E.free_phase_mask
    if z is not None:
        E.free_phase = lambda *a, **k: z
        E.free_phase_mask = lambda *a, **k: (jnp.asarray(w), None)
    try:
        with jax.default_matmul_precision(prec):
            _, g, _ = T.make_train_step(c, grab)(params, grab.init(params), px, py)
    finally:
        E.free_phase, E.free_phase_mask = fp, fm
    return jax.tree_util.tree_map(np.asarray, g)


s_hi, s_tf = jax_free_iterate("highest"), jax_free_iterate("tensorfloat32")
z_hi, w_hi, r_hi, e_hi = free_stats(s_hi)
grads = {"hi": jax_grads("highest"), "tf32": jax_grads("tensorfloat32"),
         "tf32|s,w": jax_grads("tensorfloat32", z_hi, w_hi)}

# ------------------------------------------------------------ engine
eng = fast.Engine(c, params, np.asarray(jax.vmap(sched)(jnp.arange(args.steps + 1))))
if args.skip_tol is not None:
    eng.skip_tol = args.skip_tol
px_t, py_t = tt(px).to(torch.uint8), tt(py).to(torch.uint8)


def eng_grads(**kw):
    eng._forward_and_grads(px_t, py_t, **kw)
    torch.cuda.synchronize()
    return {g: {k: v.cpu().numpy() for k, v in sub.items()} for g, sub in eng.grads.items()}


grads["eng"] = eng_grads()
s_eng, gate_eng = eng._s_final[:B].cpu().numpy(), eng._w_mask[:B].cpu().numpy()
w_hi_t = torch.tensor(w_hi, dtype=torch.float32, device="cuda")
grads["eng|w"] = eng_grads(w_override=w_hi_t)
grads["eng|s,w"] = eng_grads(s_override=tt(s_hi).float(), w_override=w_hi_t)
rho = {"eng": eng.rho(theta, jnp.asarray(vpuz[:256]))}
for prec in ("highest", "tensorfloat32"):
    with jax.default_matmul_precision(prec):
        rho[prec] = Dg.spectral_radius(M, theta, jnp.asarray(vpuz[:256]), {"solver": "sweep", "T": 80})

# ------------------------------------------------------------ report
print(f"[{args.params or 'init'} B={B}]  rho(J): eng {rho['eng']:.4f}  hi {rho['highest']:.4f}  "
      f"tf32 {rho['tensorfloat32']:.4f}")
print("free phase (residual r of the final iterate, in FP32; gate = r < conv_tol):")
print(f"  {'solver':8s} {'gate':>5s} {'flips':>5s} {'med r':>9s} {'p90 r':>9s} {'max r(w=1)':>10s} "
      f"{'E/B':>10s} {'s cos~hi (w=1)':>15s}")
for name, s in (("jax hi", s_hi), ("jax tf32", s_tf), ("eng", s_eng)):
    _, w, r, e = free_stats(s)
    on = w_hi > 0
    print(f"  {name:8s} {int(w.sum()):5d} {int((w != w_hi).sum()):5d} {np.median(r):9.2e} "
          f"{np.percentile(r, 90):9.2e} {r[w > 0].max() if w.any() else 0:10.2e} {e:10.4e} "
          f"{cmp(np.asarray(s)[on], s_hi[on])[0]:15.6f}")
print(f"  engine's own gate (FP16 residual): {int(gate_eng.sum())}, flips vs its FP32 residual "
      f"{int((gate_eng != free_stats(s_eng)[1]).sum())}, vs jax hi {int((gate_eng != w_hi).sum())}")
cols = ("eng", "eng|w", "eng|s,w", "tf32", "tf32|s,w")
print("gradients, cos / rel vs JAX highest:")
print(f"{'leaf':10s} " + " ".join(f"{n:>16s}" for n in cols) + "   |g_hi|")
for grp in ("theta", "psi"):
    for k in grads["hi"][grp]:
        ref = grads["hi"][grp][k]
        print(f"{grp[:2]}.{k:7s} " + " ".join("%8.5f/%7.4f" % cmp(grads[n][grp][k], ref) for n in cols)
              + f"   {np.linalg.norm(ref):.3e}")

# ------------------------------------------------------------ N-step rollout
opt = T.make_opt(c, sched)
blend, proj = T.make_lr_blend(c), jax.jit(lambda p, cap: M.project_spectral(p, cap=cap))
roll = {}
for prec in ("highest", "tensorfloat32"):
    with jax.default_matmul_precision(prec):
        step, st, p, roll[prec] = T.make_train_step(c, opt), opt.init(params), params, []
        for _ in range(args.steps):
            new, st, _ = step(p, st, px, py)
            p = proj(blend(new, p), c["cap"])
            roll[prec].append(p)
eng = fast.Engine(c, params, np.asarray(jax.vmap(sched)(jnp.arange(args.steps + 1))))
p, roll["eng"] = params, []
for _ in range(args.steps):
    p = eng.update(p, px, py, c["cap"])[0]
    roll["eng"].append(p)
flat = lambda p: np.concatenate([np.ravel(np.asarray(p[g][k])) for g in ("theta", "psi") for k in p[g]])
p0 = flat(params)
for i in range(args.steps):
    hi = flat(roll["highest"][i])
    d = np.linalg.norm(hi - p0)
    print(f"step {i + 1}: |p_hi - p0| = {d:.3e};  |p - p_hi| / |p_hi - p0|: eng "
          f"{np.linalg.norm(flat(roll['eng'][i]) - hi) / d:.4f}, tf32 "
          f"{np.linalg.norm(flat(roll['tensorfloat32'][i]) - hi) / d:.4f}")
