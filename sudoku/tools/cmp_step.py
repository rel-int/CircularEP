"""Compare sudoku.fast against the original JAX training step of sudoku.train.

    python -m sudoku.tools.cmp_step [--params ckpt.pkl|ckpt.npz] [-B 256] [--steps 2]

--params omitted = the seed-0 initial weights; a .pkl is a sudoku.train checkpoint, a
.npz has "theta/<leaf>" / "psi/<leaf>" arrays. On the first B training boards (no
augmentation) it reports, against JAX at "highest" (true FP32) and at TF32 (the precision
sudoku.train runs at):
  * the free state s and the free-phase gate fraction;
  * the cosine / relative error of every weight-gradient leaf. The JAX gradients come
    from sudoku.train.make_train_step itself, run with an optimiser that stores the
    gradient in its state;
  * rho(J) (core.diagnostics.spectral_radius on the first 256 validation boards);
  * an N-step rollout (step -> lr_blend -> proj): relative parameter error after each step.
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
from sudoku import data as Dat, fast, model as M, train as T

ap = argparse.ArgumentParser()
ap.add_argument("--params", default=None)
ap.add_argument("-B", type=int, default=256)
ap.add_argument("--steps", type=int, default=2)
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
puz, sol, vpuz, _ = Dat.get_sudoku_rrn(split_test="valid", n_test=0)
px, py = jnp.asarray(puz[:args.B]), jnp.asarray(sol[:args.B] - 1)
spe = c["ep_size"] // c["bs"]
sched = T.make_schedule(c, spe)

grab = optax.GradientTransformation(
    init=lambda p: jax.tree_util.tree_map(jnp.zeros_like, p),
    update=lambda g, s, p=None: (jax.tree_util.tree_map(jnp.zeros_like, g), g))


def cmp(a, b):
    a, b = np.ravel(np.asarray(a, np.float64)), np.ravel(np.asarray(b, np.float64))
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30), \
        np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)


def jax_ref(prec):
    with jax.default_matmul_precision(prec):
        step = T.make_train_step(c, grab)
        _, g, logs = step(params, grab.init(params), px, py)
        x_inj = M.embed(params["theta"], px)
        free_cfg = {"solver": "anderson", "reduced": True, "fast": True, "m": c["m_free"], "T": c["T_free"]}
        s = E.free_phase(M, params["theta"], x_inj, free_cfg)[-1]
        rho = Dg.spectral_radius(M, params["theta"], jnp.asarray(vpuz[:256]), {"solver": "sweep", "T": 80})
        return jax.tree_util.tree_map(np.asarray, g), np.asarray(s), float(logs["gate_frac"]), rho


def rollout(update, p, n):
    out = []
    for _ in range(n):
        p = update(p)
        out.append(jax.tree_util.tree_map(np.asarray, p))
    return out


ref = {prec: jax_ref(prec) for prec in ("highest", "tensorfloat32")}
eng = fast.Engine(c, params, np.asarray(jax.vmap(sched)(jnp.arange(args.steps + 1))))
eng._forward_and_grads(torch.from_dlpack(px).to(torch.uint8).contiguous(),
                       torch.from_dlpack(py).to(torch.uint8).contiguous())
torch.cuda.synchronize()
g_eng = {grp: {k: v.cpu().numpy() for k, v in sub.items()} for grp, sub in eng.grads.items()}
s_eng, gate_eng = eng._zf[3].cpu().numpy(), float(eng._w_mask[:args.B].mean())
rho_eng = eng.rho(params["theta"], jnp.asarray(vpuz[:256]))

print(f"[{args.params or 'init'} B={args.B}] gate: eng {gate_eng:.4f}  hi {ref['highest'][2]:.4f}  "
      f"tf32 {ref['tensorfloat32'][2]:.4f}")
print(f"rho(J): eng {rho_eng:.4f}  hi {ref['highest'][3]:.4f}  tf32 {ref['tensorfloat32'][3]:.4f}")
for name, s in (("eng", s_eng), ("tf32", ref["tensorfloat32"][1])):
    co, re = cmp(s, ref["highest"][1])
    print(f"free s {name:4s} vs hi: cos {co:.6f} rel {re:.4f}")
gh = ref["highest"][0]
print(f"{'leaf':10s} {'eng~hi':>16s} {'tf32~hi':>16s} {'eng~tf32':>16s}   |g_hi|")
for grp in ("theta", "psi"):
    for k in gh[grp]:
        cells = [cmp(g_eng[grp][k], gh[grp][k]), cmp(ref["tensorfloat32"][0][grp][k], gh[grp][k]),
                 cmp(g_eng[grp][k], ref["tensorfloat32"][0][grp][k])]
        print(f"{grp[:2]}.{k:7s} " + " ".join(f"{a:8.5f}/{b:7.4f}" for a, b in cells)
              + f"   {np.linalg.norm(gh[grp][k]):.3e}")

# N-step rollout from the same params on the same batch, cap_eff = cap
opt = T.make_opt(c, sched)
blend, proj = T.make_lr_blend(c), jax.jit(lambda p, cap: M.project_spectral(p, cap=cap))
for prec in ("highest", "tensorfloat32"):
    with jax.default_matmul_precision(prec):
        step, st = T.make_train_step(c, opt), [opt.init(params)]

        def upd(p):
            new, st[0], _ = step(p, st[0], px, py)
            return proj(blend(new, p), c["cap"])
        ref[prec] = rollout(upd, params, args.steps)
eng = fast.Engine(c, params, np.asarray(jax.vmap(sched)(jnp.arange(args.steps + 1))))
r_eng = rollout(lambda p: eng.update(p, px, py, c["cap"])[0], params, args.steps)
flat = lambda p: np.concatenate([np.ravel(p[g][k]) for g in ("theta", "psi") for k in p[g]])
p0 = flat(jax.tree_util.tree_map(np.asarray, params))
for i in range(args.steps):
    hi, tf, en = flat(ref["highest"][i]), flat(ref["tensorfloat32"][i]), flat(r_eng[i])
    d = np.linalg.norm(hi - p0)
    print(f"step {i + 1}: |p_hi - p0| = {d:.3e};  |p_eng - p_hi| / |p_hi - p0| = "
          f"{np.linalg.norm(en - hi) / d:.4f};  tf32: {np.linalg.norm(tf - hi) / d:.4f}")
