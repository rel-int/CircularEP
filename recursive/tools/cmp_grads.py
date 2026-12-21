"""Per-leaf comparison of the fast engine's EP gradients against the JAX reference.

Both sides start the nudged phase from the SAME free state (the engine's), so the
comparison isolates the nudged phase + contrast. References (all JAX, same z_free):
"highest" (true FP32 matmuls), "tensorfloat32" (the JAX noise floor), optionally
float64 (--x64), and optionally "highest" with the engine's storage formats emulated
(--emulate: BF16 momentum, FP16*128 hidden deltas dh_t/dh_c, and both).

    python -m recursive.tools.cmp_grads [--ckpt best.pkl] [--mode cold|warm] [-B 128]
                                        [--x64] [--emulate]

--ckpt omitted = the seed-0 initial weights. --mode warm first runs one cold JAX free
stage and starts the compared stage warm from it (y_carry = its s). Prints cosine /
relative error per theta leaf (psi grads are exact in both and printed once). Run from
the repository root on an otherwise idle GPU; REC_FAST_FP32_MASTER=0 selects the
engine's FP16/BF16 storage variant.
"""
import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=None)
ap.add_argument("--mode", default="cold", choices=("cold", "warm"))
ap.add_argument("-B", type=int, default=128)
ap.add_argument("--x64", action="store_true")
ap.add_argument("--emulate", action="store_true")
args = ap.parse_args()
if args.x64:
    jax.config.update("jax_enable_x64", True)

from core.solvers import flatten_state, unflatten_state  # noqa: E402
from sudoku import data as D  # noqa: E402
from recursive import ep as EP, fast as FE, model as M, pipeline as P, solvers as S  # noqa: E402

B = args.B
cfg = P.merge_cfg(dict(P.DEFAULTS))
M.configure(cfg)
if args.ckpt:
    with open(args.ckpt, "rb") as f:
        params = pickle.load(f)["params"]
else:
    params = M.project_spectral(M.init_params(jax.random.PRNGKey(0), cfg), cap=cfg["cap"], n_iter=8)
params = jax.tree_util.tree_map(lambda a: np.asarray(a, np.float32), params)
pj = jax.tree_util.tree_map(jnp.asarray, params)

puz, sol = D.load_split("train", None)
px, py = puz[:B], sol[:B] - 1
zeros = lambda *s: np.zeros((B,) + s, np.float32)
if args.mode == "warm":
    with jax.default_matmul_precision("highest"):
        xi = M.embed(pj["theta"], jnp.asarray(px), jnp.asarray(zeros(81, 120)))
        z0 = S.relax_free(pj["theta"], xi, M.init_state(pj["theta"], xi), cold=True, cfg=cfg)
    y_carry, z_warm = np.asarray(z0[-1]), [np.asarray(a) for a in z0]
else:
    y_carry = zeros(81, 120)
    z_warm = [zeros(120, 162), zeros(81, 120), zeros(81, 240), zeros(81, 120)]

eng = FE.RecursiveFastEngine(cfg, params, total_steps=100000)
out = eng.single_step_debug(params, px.astype(np.uint8), py.astype(np.uint8), y_carry, z_warm,
                            cold=(args.mode == "cold"), prune_k=0)
zf = tuple(jnp.asarray(a) for a in out["z_free"])


def relax_pm_emulated(theta, psi, x_inj, z_free, y_lab, bf16_mom, fp16_hidden):
    """solvers.relax_nudged_pm with the engine's storage rounding: momentum rounded to
    BF16 and/or the hidden deltas (z - z_free) of h_t, h_c held as FP16 * 128 after
    every step. lax.reduce_precision (XLA may elide an astype round trip)."""
    beta, T, lr_h, mom = cfg["beta"], cfg["T_nudg"], cfg["lr_h"], cfg["mom"]
    Bx = x_inj.shape[0]
    tile2 = lambda a: jnp.concatenate([a, a], axis=0)
    bvec = jnp.concatenate([jnp.full((Bx,), beta, x_inj.dtype), jnp.full((Bx,), -beta, x_inj.dtype)])
    x2, y2 = tile2(x_inj), tile2(y_lab)
    gradE = jax.grad(lambda zz: M.energy_internal(theta, zz, x2))
    gradC = jax.grad(lambda zz: M.cost_sum(psi, zz, y2))
    v0, shapes = flatten_state(jax.tree_util.tree_map(tile2, z_free))
    o = np.cumsum([0] + [int(np.prod(a.shape[1:])) for a in z_free])
    hid = np.zeros(o[-1], bool)
    hid[o[0]:o[1]] = hid[o[2]:o[3]] = True
    hid = jnp.asarray(hid)[None, :]

    def g(v):
        zz = unflatten_state(v, shapes)
        return flatten_state(gradE(zz))[0] + bvec[:, None] * flatten_state(gradC(zz))[0]

    def body(_, c):
        v, mo = c
        mo = mom * mo - lr_h * g(v)
        if bf16_mom:
            mo = jax.lax.reduce_precision(mo, exponent_bits=8, mantissa_bits=7)
        v = v + mo
        if fp16_hidden:
            d16 = jax.lax.reduce_precision((v - v0) * 128.0, exponent_bits=5, mantissa_bits=10) / 128.0
            v = jnp.where(hid, v0 + d16, v)
        return v, mo

    v, _ = jax.lax.fori_loop(0, T, body, (v0, jnp.zeros_like(v0)))
    zn = unflatten_state(v, shapes)
    return tuple(a[:Bx] for a in zn), tuple(a[Bx:] for a in zn)


def jax_grads(prec, pp=pj, z_free=zf, emul=None):
    with jax.default_matmul_precision(prec):
        th, ps = pp["theta"], pp["psi"]
        x, yl, yc = jnp.asarray(px), jnp.asarray(py), jnp.asarray(y_carry, th["Ws"].dtype)
        xi = M.embed(th, x, yc)
        if emul is None:
            zp, zm = S.relax_nudged_pm(th, ps, xi, z_free, yl, cfg)
        else:
            zp, zm = relax_pm_emulated(th, ps, xi, z_free, yl, *emul)
        g = EP.contrastive_theta_grad(th, (x, yc), z_free, zp, zm, cfg["beta"])
        pen, psg = EP.local_grads(pp, z_free, xi, yl, cfg)
        g = jax.tree_util.tree_map(lambda a, b: a + b, g, pen)
        res = S.free_residual(th, xi, z_free)
        return jax.tree_util.tree_map(np.asarray, g), jax.tree_util.tree_map(np.asarray, psg), np.asarray(res)


def cmp(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    nb = np.linalg.norm(b)
    if nb == 0.0 and np.linalg.norm(a) == 0.0:
        return 1.0, 0.0
    return a @ b / (np.linalg.norm(a) * nb + 1e-30), np.linalg.norm(a - b) / (nb + 1e-30)


gh, psh, res = jax_grads("highest")
cols = {"eng": out["theta_grad"], "tf32": jax_grads("tensorfloat32")[0]}
ref_name, ref = "hi", gh
if args.x64:
    p64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), pj)
    ref_name, ref = "f64", jax_grads("highest", p64, tuple(jnp.asarray(a, jnp.float64) for a in zf))[0]
    cols["hi"] = gh
if args.emulate:
    for name, em in (("bf16mom", (True, False)), ("fp16h", (False, True)), ("both", (True, True))):
        cols[name] = jax_grads("highest", emul=em)[0]

print(f"[{args.ckpt or 'init'} {args.mode} B={B}] engine z_free one-sweep residual: "
      f"median {np.median(res):.2e} max {res.max():.2e}")
print(f"cos / rel vs {ref_name}")
print(f"{'leaf':6s} " + " ".join(f"{n:>16s}" for n in cols) + f" {'|g_ref|':>10s}")
for k in ref:
    cells = [cmp(cols[n][k], ref[k]) for n in cols]
    print(f"{k:6s} " + " ".join(f"{c:8.4f}/{e:7.4f}" for c, e in cells) + f" {np.linalg.norm(ref[k]):10.3e}")
worst = min(cmp(out["psi_grad"][k], psh[k])[0] for k in psh)
print(f"psi grads: min cosine engine vs hi = {worst:.6f}")
