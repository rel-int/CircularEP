"""Fast training engine for vision.train (--engine fast): PyTorch with cuDNN FP16
convolutions, Triton kernels and one CUDA graph per training step.

It runs the training step of vision.train.make_train_step with the same algorithm,
recipe and data stream; only the numerics differ.
  * Free phase (Anderson on s, the recipe's m and iteration count) in delta
    coordinates: at a few refresh iterates x_ref the two convolutions of the sweep are
    computed in FP32 (TF32, like the reference); every other sweep adds FP16
    convolutions of the deltas (x - x_ref, u - u_ref) to the stored outputs, so FP16
    rounding scales with the delta and the fixed point keeps TF32 accuracy. The history
    holds the images as FP16 deltas to x_ref (rebased at a refresh) and the residuals
    in BF16; the Gram matrix is updated one row per iteration and the mixing weights
    are solved in FP64. The encoder that sets the injection runs in FP32 (TF32).
  * Nudged phase: FP16 convolutions with FP32 accumulation; value nodes and errors in
    FP32, the error path scaled by ES before every FP16 cast. Hand-written VJPs: one
    Triton program per (sample, GroupNorm group) fuses the statistics, normalisation,
    readout and backward of each step between the cuDNN calls. The first encoder
    prediction is loop invariant, and plain sweeps reuse conv1(s') in the next sweep.
  * EP weight gradient, variance penalty and readout gradient by autograd in FP32 (TF32
    convolutions); clip + decayed weights + Adam with optax semantics and the spectral
    projection (10 power iterations from the PRNGKey(0) start vectors of
    model.project_spectral) on one flat parameter buffer.
Data order, augmentation and beta signs come from the same JAX key stream and batch
function as the JAX path; vision.train evaluates the engine's parameters with the
unchanged JAX evaluation.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from vision import model as M

G = M.GROUPS
ES = 1024.0     # scale of the error path before its FP16 casts
H16 = torch.float16
LAM = 1e-2      # Anderson ridge (core.solvers.anderson)
MP = 16         # Anderson depth padded to a power of two
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True     # dots in TF32, as jax_default_matmul_precision


# ------------------------------- torch maps (NHWC) -------------------------------
def act(p, t):
    """silu(t p) / t."""
    return p * torch.sigmoid(t * p)


def gn(h, floor=None, eps=1e-5):
    """Non-affine GroupNorm of NHWC h (vision.model.groupnorm)."""
    B, H, W, C = h.shape
    hg = h.reshape(B, H * W, G, C // G)
    mu = hg.mean((1, 3), keepdim=True)
    var = (hg - mu).square().mean((1, 3), keepdim=True)
    if floor is not None:
        var = torch.clamp(var, min=floor)
    return ((hg - mu) * torch.rsqrt(var + eps)).reshape(B, H, W, C)


def conv(x, w, stride=1, pad=1):
    return F.conv2d(x.permute(0, 3, 1, 2), w, None, stride, pad).permute(0, 2, 3, 1)


def conv_t(g, w, stride=1, pad=1, opad=0):
    """Adjoint of conv (w OIHW) applied to the NHWC cotangent g."""
    return F.conv_transpose2d(g.permute(0, 3, 1, 2), w, None, stride, pad, opad).permute(0, 2, 3, 1)


def w_oihw(w_hwio, dtype=None):
    """HWIO (JAX) -> OIHW channels-last, optionally cast."""
    w = w_hwio.permute(3, 2, 0, 1)
    return w.to(dtype=dtype or w.dtype, memory_format=torch.channels_last)


# --------------------------- Triton: one GroupNorm group ---------------------------
# Every kernel below runs one program per (sample b, group g) on the [HW, CG] tile of
# an NHWC tensor; st holds per-group statistics, 8 floats per program.
@triton.jit
def _tile(HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr):
    pid = tl.program_id(0)
    b, g = pid // NG, pid % NG
    ch = g * CG + tl.arange(0, CG)[None, :]
    return pid, b, ch, b.to(tl.int64) * HW * C + tl.arange(0, HW)[:, None] * C + ch


@triton.jit
def _act(p, t):
    return p * tl.sigmoid(t * p)


@triton.jit
def _dact(p, t):
    sg = tl.sigmoid(t * p)
    return sg * (1.0 + t * p * (1.0 - sg))


@triton.jit
def _gstats(a, floor, N: tl.constexpr):
    """Mean, 1/sqrt(max(var, floor) + eps) and 1[var > floor] of a tile."""
    mu = tl.sum(tl.sum(a, 1), 0) / N
    d = a - mu
    var = tl.sum(tl.sum(d * d, 1), 0) / N
    return mu, 1.0 / tl.sqrt_rn(tl.maximum(var, floor) + 1e-5), (var > floor).to(tl.float32)


@triton.jit
def _gn_bwd(g, xh, r, cf, N: tl.constexpr):
    """VJP of the GroupNorm at (xhat, rstd, c) applied to g."""
    mg = tl.sum(tl.sum(g, 1), 0) / N
    mgx = tl.sum(tl.sum(g * xh, 1), 0) / N
    return r * (g - mg - cf * xh * mgx)


@triton.jit
def _blend(new, old_ptr, off, damp, DAMP: tl.constexpr):
    if DAMP:
        old = tl.load(old_ptr + off)
        new = old + damp * (new - old)
    return new


@triton.jit
def _k_free_s(c2rb, dc2, xr, dx, Fh, Gh, part, D16, s_out, sl, t, floor,
              HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr,
              m: tl.constexpr, PUSH: tl.constexpr, OUT_S: tl.constexpr):
    """Free sweep, second half: s = GN(act(c2_ref + b2 + h + dconv2)); D16 = fp16(s - x_ref).
    PUSH: history slot sl <- (D16, bf16(D - dx)) and the group's Gram partials."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    a = _act(tl.load(c2rb + off) + tl.load(dc2 + off).to(tl.float32), t)
    mu, r, _ = _gstats(a, floor, HW * CG)
    s = (a - mu) * r
    d = s - tl.load(xr + off)
    d16 = d.to(tl.float16)
    tl.store(D16 + off, d16)
    if OUT_S:
        tl.store(s_out + off, s)
    if PUSH:
        D = HW * C
        loc = off - b.to(tl.int64) * D
        g16 = (d - tl.load(dx + off).to(tl.float32)).to(tl.bfloat16)
        gf = g16.to(tl.float32)
        for j in tl.static_range(m):
            Gj = tl.where(sl == j, g16, tl.load(Gh + (b.to(tl.int64) * m + j) * D + loc))
            tl.store(part + pid * 16 + j, tl.sum(tl.sum(Gj.to(tl.float32) * gf, 1), 0))
        tl.store(Fh + (b.to(tl.int64) * m + sl) * D + loc, d16)
        tl.store(Gh + (b.to(tl.int64) * m + sl) * D + loc, g16)


@triton.jit
def _k_solve(part, gram, alpha, sl, lam, NB: tl.constexpr, m: tl.constexpr, SOLVE: tl.constexpr):
    """Gram row/column sl from the partials; with SOLVE the mixing weights of
    core.solvers.mixing_weights in FP64: alpha = A^-1 1 / 1'A^-1 1 (the KKT solution)
    by elimination of the SPD ridge-regularised Gram A. One program per sample."""
    b = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 16)
    row = tl.sum(tl.load(part + (b * NB + tl.arange(0, NB)[:, None]) * 16 + i[None, :]), axis=0)
    tl.store(gram + (b * m + sl) * m + i, row, mask=i < m)
    tl.store(gram + (b * m + i) * m + sl, row, mask=i < m)
    if SOLVE:
        msk = (i[:, None] < m) & (i[None, :] < m)
        A = tl.load(gram + b * m * m + i[:, None] * m + i[None, :], mask=msk, other=0.0)
        A = tl.where(i[:, None] == sl, row[None, :], tl.where(i[None, :] == sl, row[:, None], A))
        A = tl.where(msk, A, 0.0).to(tl.float64)
        eye = i[:, None] == i[None, :]
        scale = tl.sum(tl.sum(tl.where(eye, A, 0.0), axis=1), axis=0) / m
        A = A + tl.where(eye, tl.where(i[:, None] < m, lam * (scale + 1e-12), 1.0), 0.0)
        z = tl.where(i < m, 1.0, 0.0).to(tl.float64)
        for k in tl.static_range(m):
            rk = tl.sum(tl.where(i[:, None] == k, A, 0.0), axis=0)
            ck = tl.sum(tl.where(i[None, :] == k, A, 0.0), axis=1)
            akk = tl.sum(tl.where(i == k, rk, 0.0), axis=0)
            zk = tl.sum(tl.where(i == k, z, 0.0), axis=0)
            fac = tl.where(i > k, ck / akk, 0.0)
            A = A - fac[:, None] * rk[None, :]
            z = z - fac * zk
        sol = tl.zeros([16], dtype=tl.float64)
        for kk in tl.static_range(m):
            k = m - 1 - kk
            rk = tl.sum(tl.where(i[:, None] == k, A, 0.0), axis=0)
            akk = tl.sum(tl.where(i == k, rk, 0.0), axis=0)
            zk = tl.sum(tl.where(i == k, z, 0.0), axis=0)
            sol = tl.where(i == k, (zk - tl.sum(rk * sol, axis=0)) / akk, sol)
        tl.store(alpha + b * 16 + i, (sol / tl.sum(sol, axis=0)).to(tl.float32))


@triton.jit
def _k_mix(Fh, alpha, dx16, D, m: tl.constexpr, BLOCK: tl.constexpr, REBASE: tl.constexpr):
    """dx = sum_j alpha_j D_j (the mixed iterate as a delta to x_ref), one block of D.
    REBASE: x_ref moves to the mixed iterate, so every D_j -= dx."""
    b = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(m):
        x += tl.load(alpha + b * 16 + j) * tl.load(Fh + (b * m + j) * D + o).to(tl.float32)
    x16 = x.to(tl.float16)
    tl.store(dx16 + b * D + o, x16)
    if REBASE:
        for j in tl.static_range(m):
            p = Fh + (b * m + j) * D + o
            tl.store(p, (tl.load(p).to(tl.float32) - x16.to(tl.float32)).to(tl.float16))


@triton.jit
def _k_mid_fwd(q, bias, gam, bet, e, h16, st, escale,
               HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr):
    """Encoder layer (not last): h = GN_affine(relu(q + b)) + e -> fp16; saves mu, rstd.
    The error e is stored as e * escale (FP16 ES-scaled in plain sweeps)."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    a = tl.maximum(tl.load(q + off).to(tl.float32) + tl.load(bias + ch), 0.0)
    mu, r, _ = _gstats(a, -1.0, HW * CG)
    h = (a - mu) * r * tl.load(gam + ch) + tl.load(bet + ch) + tl.load(e + off).to(tl.float32) / escale
    tl.store(h16 + off, h.to(tl.float16))
    tl.store(st + pid * 8, mu)
    tl.store(st + pid * 8 + 1, r)


@triton.jit
def _k_mid_bwd(tq, q, bias, gam, st, e_old, e_out, q16, damp,
               HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr,
               DAMP: tl.constexpr):
    """e = tq / ES (the error of this layer); q16 = ES * VJP of relu + affine GN at e.
    Damped sweeps store the blended e; plain sweeps keep tq itself as the error."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    e = tl.load(tq + off).to(tl.float32) / 1024.0
    pre = tl.load(q + off).to(tl.float32) + tl.load(bias + ch)
    mu, r = tl.load(st + pid * 8), tl.load(st + pid * 8 + 1)
    xh = (tl.maximum(pre, 0.0) - mu) * r
    d = _gn_bwd(e * tl.load(gam + ch), xh, r, 1.0, HW * CG) * (pre > 0).to(tl.float32)
    tl.store(q16 + off, (d * 1024.0).to(tl.float16))
    if DAMP:
        tl.store(e_out + off, _blend(e, e_old, off, damp, DAMP))


@triton.jit
def _k_s(c2, q2, b2, b3, e2, u, es, s_old, gh, bh, s_new, s16, so, so16, g16, pre_o, st, pooled,
         t, floor, damp, HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr,
         DAMP: tl.constexpr):
    """s' = GN(act(conv2(u) + b2 + h_L)) + e_s with h_L = q_L + b_L + e_L; g16 = ES * VJP_pre
    of s_hat at e_s (for e_u); readout GN statistics and pooled head((u + s') / 2)."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    N: tl.constexpr = HW * CG
    pre = (tl.load(c2 + off).to(tl.float32) + tl.load(b2 + ch) + tl.load(q2 + off).to(tl.float32)
           + tl.load(b3 + ch) + tl.load(e2 + off))
    a = _act(pre, t)
    mu, r, cf = _gstats(a, floor, N)
    xh = (a - mu) * r
    esv = tl.load(es + off)
    sn = xh + esv
    tl.store(s_new + off, sn)
    tl.store(s16 + off, sn.to(tl.float16))
    tl.store(pre_o + off, pre)
    g = _gn_bwd(esv, xh, r, cf, N) * _dact(pre, t)
    tl.store(g16 + off, (g * 1024.0).to(tl.float16))
    hh = 0.5 * (tl.load(u + off) + sn)
    mo, ro, _ = _gstats(hh, -1.0, N)
    pool = tl.sum((hh - mo) * ro, 0) / HW
    tl.store(pooled + b * C + ch, (pool[None, :] * tl.load(gh + ch) + tl.load(bh + ch)))
    tl.store(st + pid * 8, mu)
    tl.store(st + pid * 8 + 1, r)
    tl.store(st + pid * 8 + 2, cf)
    tl.store(st + pid * 8 + 3, mo)
    tl.store(st + pid * 8 + 4, ro)
    if DAMP:
        sb = _blend(sn, s_old, off, damp, DAMP)
        tl.store(so + off, sb)
        tl.store(so16 + off, sb.to(tl.float16))


@triton.jit
def _k_eu(tu, dxo, u, s_new, st, c1n, b1, beta, eu_old, eu_out, bgc, q16, t, damp,
          HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr,
          DAMP: tl.constexpr):
    """beta dC/du (readout GN backward of the pooled gradient dxo) and
    e_u = VJP_u s_hat(e_s) - beta dC/du; q16 = ES * e_u * act'(conv1(s') + b1)."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    N: tl.constexpr = HW * CG
    mo, ro = tl.load(st + pid * 8 + 3), tl.load(st + pid * 8 + 4)
    xo = (0.5 * (tl.load(u + off) + tl.load(s_new + off)) - mo) * ro
    d = tl.load(dxo + b * C + ch) + 0.0 * xo
    bg = 0.5 * tl.load(beta) * _gn_bwd(d, xo, ro, 1.0, N)
    eu = tl.load(tu + off).to(tl.float32) / 1024.0 - bg
    pre1 = tl.load(c1n + off).to(tl.float32) + tl.load(b1 + ch)
    tl.store(q16 + off, (eu * _dact(pre1, t) * 1024.0).to(tl.float16))
    tl.store(bgc + off, bg)
    tl.store(eu_out + off, _blend(eu, eu_old, off, damp, DAMP))


@triton.jit
def _k_es(ts, bgc, pre_i, st, c1n, b1, eu, es_old, e2_old, es_out, e2_out, q16, u_o, u16, t, damp,
          HW: tl.constexpr, C: tl.constexpr, CG: tl.constexpr, NG: tl.constexpr,
          DAMP: tl.constexpr):
    """e_s = VJP_s' u_hat(e_u) - beta dC/ds'; e_L = VJP_h s_hat(e_s); q16 = ES * VJP_pre.
    Plain sweeps also build the next u = act(conv1(s') + b1) + e_u."""
    pid, b, ch, off = _tile(HW, C, CG, NG)
    es = tl.load(ts + off).to(tl.float32) / 1024.0 - tl.load(bgc + off)
    pre = tl.load(pre_i + off)
    mu, r, cf = tl.load(st + pid * 8), tl.load(st + pid * 8 + 1), tl.load(st + pid * 8 + 2)
    q = _gn_bwd(es, (_act(pre, t) - mu) * r, r, cf, HW * CG) * _dact(pre, t)
    tl.store(q16 + off, (q * 1024.0).to(tl.float16))
    tl.store(e2_out + off, _blend(q, e2_old, off, damp, DAMP))
    tl.store(es_out + off, _blend(es, es_old, off, damp, DAMP))
    if not DAMP:
        un = _act(tl.load(c1n + off).to(tl.float32) + tl.load(b1 + ch), t) + tl.load(eu + off)
        tl.store(u_o + off, un)
        tl.store(u16 + off, un.to(tl.float16))


class Engine:
    """Training state (flat FP32 parameters, Adam moments) and the CUDA-graphed step.

    Engine(params, cfg, sched, opt_state=None): params the JAX pytree of vision.train,
    cfg the merged training configuration, sched the optax learning-rate schedule.
    train_epoch(key, perm, nsteps, get_batch) replays the JAX loop's key splits and
    batches and returns (key, logs, sums) like the JAX loop; params() and opt_state()
    export the state for evaluation and checkpoints. refresh: the free-phase
    iterations recomputed in FP32 (default every 8th from the first Anderson step)."""

    def __init__(self, params, cfg, sched, opt_state=None, refresh=None):
        assert cfg["mode"] == "random" and cfg.get("form", "coupled") == "coupled"
        assert cfg.get("stem_prec", 1.0) == 1.0 and cfg.get("conv_tol", 0.0) == 0.0
        fc = cfg["free"]
        assert fc["solver"] == "anderson" and fc.get("reduced") and fc.get("aa_beta", 1.0) == 1.0
        assert not fc.get("fast", False), "the vision recipes use the default Anderson"
        assert M.IN_LOOP_NORM == "gn" and M.ACT.startswith("silu@"), (M.IN_LOOP_NORM, M.ACT)
        self.dev = torch.device("cuda")
        self.c, self.lr_fn = cfg, jax.jit(jax.vmap(sched))
        self.t, self.floor = t, fl = float(M.ACT.split("@")[1]), float(M.GN_VAR_FLOOR or -1.0)
        self.m = m = int(fc.get("m", 6))
        self.T_free = max(int(fc["T"]), m + 1)
        self.refresh = set(refresh if refresh is not None else range(m, self.T_free - 1, 8))
        self.T_n, self.damp = int(cfg["nudge"]["T"]), float(cfg["nudge"].get("damp", 1.0))
        self.B = B = int(cfg["bs"])

        # flat parameter buffer; leaves are views in the JAX layout
        leaves, self.treedef = jax.tree_util.tree_flatten(params)
        shapes = [tuple(np.shape(a)) for a in leaves]
        sizes = [int(np.prod(s)) for s in shapes]
        self.P = torch.tensor(np.concatenate([np.ravel(np.asarray(a, np.float32)) for a in leaves]),
                              device=self.dev)
        self.Gr, self.Mo, self.Ve = (torch.zeros_like(self.P) for _ in range(3))
        self.count = 0
        if opt_state is not None:
            self.Mo.copy_(torch.from_numpy(opt_state["mu"]))
            self.Ve.copy_(torch.from_numpy(opt_state["nu"]))
            self.count = int(opt_state["count"])
        offs = np.cumsum([0] + sizes)
        tree = lambda buf: jax.tree_util.tree_unflatten(
            self.treedef, [buf[o:o + n].view(s) for o, n, s in zip(offs, sizes, shapes)])
        self.p, self.g = tree(self.P), tree(self.Gr)
        th = self.p["theta"]
        self.L = L = len(th["stem"])
        self.strides, self.pads = strides, pads = M.STEM_STRIDES, M.stem_pads(L)
        self.n_cls = self.p["psi"]["V"].shape[1]
        hw = [32]
        for l in range(L):
            hw.append((hw[-1] + 2 * pads[l] - th["stem"][l]["w"].shape[0]) // strides[l] + 1)
        self.hw = hw
        self.opad = [hw[l] - ((hw[l + 1] - 1) * strides[l] - 2 * pads[l] + th["stem"][l]["w"].shape[0])
                     for l in range(L)]
        self.C = C = th["conv1"].shape[2]
        self.D = 64 * C
        assert hw[-1] == 8 and th["conv1"].shape[3] == C, (hw, th["conv1"].shape)

        # the fixed start vectors of model.project_spectral
        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        self.v0 = [torch.tensor(np.asarray(jax.random.normal(k, (1, 8, 8, C))), device=self.dev)
                   for k in (k1, k2)]

        # Anderson history: FP16 deltas of the images to x_ref, BF16 residuals
        self.Fh = torch.zeros((B, m, self.D), dtype=H16, device=self.dev)
        self.Gh = torch.zeros((B, m, self.D), dtype=torch.bfloat16, device=self.dev)
        self.gram = torch.zeros((B, m, m), device=self.dev)
        self.part = torch.zeros((B * G, MP), device=self.dev)
        self.alpha = torch.zeros((B, MP), device=self.dev)
        self.zero16 = torch.zeros((B, self.D), dtype=H16, device=self.dev)

        comp = lambda f: torch.compile(f, fullgraph=True, dynamic=False)
        damp, B_, cfg_ = self.damp, B, cfg

        def stem_fwd(x, th):
            """Feedforward encoder value nodes in FP32 (TF32 convolutions): the free
            phase's injection h_L sets its fixed point."""
            hs, h = [], x
            for l, lay in enumerate(th["stem"]):
                h = conv(h, w_oihw(lay["w"]), strides[l], pads[l]) + lay["b"]
                if l < L - 1:
                    h = gn(torch.relu(h)) * lay["g"] + lay["bn"]
                hs.append(h)
            return hs

        def refresh_refs(xr, w1, w2, b1, b2, h):
            """FP32 sweep at x_ref: conv1 + b1, u_ref, conv2(u_ref) + b2 + h."""
            c1rb = conv(xr, w_oihw(w1)) + b1
            ur = act(c1rb, t)
            return c1rb, ur, conv(ur, w_oihw(w2)) + b2 + h

        def free_u(c1rb, dc1, ur):
            return (act(c1rb + dc1.float(), t) - ur).to(H16)

        def free_u_last(c1rb, dc1, ur):
            u = act(c1rb + dc1.float(), t)
            return u, (u - ur).to(H16)

        def new_u(c1, b, e):
            u = act(c1.float() + b, t) + e
            return u, u.to(H16)

        def readout(pooled, V, cb, y1h, gh):
            """d cost_sum / d xhat_head (constant over pixels) from the pooled head."""
            dl = torch.softmax(pooled @ V + cb, -1) - y1h
            return (dl @ V.T) * gh / 64.0

        def first_err(t0, p016, e_old):
            """h_0 = p_0 + e_0 in FP16 for the next sweep; the error state is t0 itself
            (e_0 = t0 / ES) in plain sweeps, the blended FP32 e_0 in damped ones."""
            e = t0.float() / ES
            if damp != 1.0:
                e = e_old + damp * (e - e_old)
                return e, (p016.float() + e).to(H16)
            return t0, (p016.float() + e).to(H16)

        def recon(e, p0, ws, th):
            hs = [p0 + e[0]]
            for l in range(1, L):
                lay = th["stem"][l]
                q = conv(hs[-1].to(H16), ws[l], strides[l], pads[l]).float() + lay["b"]
                if l < L - 1:
                    q = gn(torch.relu(q)) * lay["g"] + lay["bn"]
                hs.append(q + e[l])
            return hs

        def ep_loss(p, x, hs, u, s, e, u_free, s_free, x_inj, y1h, y, beta):
            """Scalar whose theta gradient is theta_grad (+ the variance penalty) of
            vision.train and whose psi gradient is that of the free-phase CE."""
            th = p["theta"]
            w = 1.0 / (beta * B_)
            tot = 0.0
            for l, (lay, h_in) in enumerate(zip(th["stem"], [x] + hs[:-1])):
                q = conv(h_in, w_oihw(lay["w"]), strides[l], pads[l]) + lay["b"]
                if l < L - 1:
                    q = gn(torch.relu(q)) * lay["g"] + lay["bn"]
                tot = tot - (q * e[l]).sum() * w
            uh = act(conv(s, w_oihw(th["conv1"])) + th["b1"], t)
            sh = gn(act(conv(u, w_oihw(th["conv2"])) + th["b2"] + hs[-1], t), M.GN_VAR_FLOOR)
            tot = tot - ((uh * e[L]).sum() + (sh * e[L + 1]).sum()) * w
            if cfg_.get("var_pen", 0.0) > 0.0:
                hv = act(conv(u_free, w_oihw(th["conv2"])) + th["b2"] + x_inj, t)
                Bq, H, W, Ch = hv.shape
                var = hv.reshape(Bq, H * W, G, Ch // G).var((1, 3), unbiased=False)
                tot = tot + cfg_["var_pen"] * torch.relu(cfg_["var_target"] - var).square().mean()
            ps = p["psi"]
            logits = (gn(0.5 * (u_free + s_free)) * ps["g_head"] + ps["bn_head"]).mean((1, 2)) @ ps["V"] + ps["c"]
            loss = -(torch.log_softmax(logits, -1) * y1h).sum(-1).mean()
            return tot + loss, loss, (logits.argmax(-1) == y).float().mean()

        def proj_scale(w, v):
            """min(1, cap / sigma) of one loop convolution (model.project_spectral)."""
            w = w_oihw(w)
            v = v / (v.norm() + 1e-12)
            for _ in range(10):
                v = conv_t(conv(v, w), w)
                v = v / (v.norm() + 1e-12)
            return torch.clamp(cfg_["cap"] / (conv(v, w).norm() + 1e-8), max=1.0)

        def rel_change(a, b):
            return torch.stack([(x - y).norm() / (x.norm() + 1e-30) for x, y in zip(a, b)])

        self.k_stem, self.k_refresh, self.k_free_u = comp(stem_fwd), comp(refresh_refs), comp(free_u)
        self.k_free_u_last = comp(free_u_last)
        self.k_new_u, self.k_readout, self.k_first = comp(new_u), comp(readout), comp(first_err)
        self.k_recon, self.k_loss, self.k_proj = comp(recon), comp(ep_loss), comp(proj_scale)
        self.k_rel = comp(rel_change)

        # static step inputs / outputs
        self.x = torch.zeros((B, 32, 32, 3), device=self.dev)
        self.y = torch.zeros((B,), dtype=torch.int64, device=self.dev)
        self.beta = torch.zeros((1,), device=self.dev)          # signed beta
        self.hyp = torch.zeros((3,), device=self.dev)           # lr, 1 - b1^k, 1 - b2^k
        self.sums = torch.zeros((2 + L + 2,), device=self.dev)  # loss, acc, dE per node
        self.last = torch.zeros((2,), device=self.dev)          # loss, e_free
        self.side = torch.cuda.Stream()
        self.graph = None

    # ----------------------------------- phases -----------------------------------
    def _gk(self, kern, hw, C, *args, **kw):
        """Launch a per-(sample, group) kernel on an hw x hw x C activation."""
        n = hw * hw * C // G
        kern[(self.B * G,)](*args, HW=hw * hw, C=C, CG=C // G, NG=G, num_warps=4 if n <= 2048 else 8, **kw)

    def _free(self, W1, W2, h):
        """core.ep free phase (Anderson on s) from the injection h -> (u, s) and
        conv1(s) + b1, in delta coordinates (see the module docstring)."""
        th = self.p["theta"]
        B, D, m, C, shp = self.B, self.D, self.m, self.C, h.shape
        xr = torch.zeros((B, D), device=self.dev)
        c1rb, ur, c2rb = th["b1"].expand(shp).contiguous(), torch.zeros_like(h), h + th["b2"]

        def s_half(dc2, dx, sl, push, solve, s_out=None):
            d16 = torch.empty((B, D), dtype=H16, device=self.dev)
            self._gk(_k_free_s, 8, C, c2rb, dc2, xr, dx, self.Fh, self.Gh, self.part, d16,
                     d16 if s_out is None else s_out, sl, self.t, self.floor, m=m, PUSH=push,
                     OUT_S=s_out is not None)
            if push:
                _k_solve[(B,)](self.part, self.gram, self.alpha, sl, LAM, NB=G, m=m, SOLVE=solve,
                               num_warps=1)
            return d16

        def dconv2(dx16):
            return conv(self.k_free_u(c1rb, conv(dx16.view(shp), W1), ur), W2)

        d16 = s_half(dconv2(self.zero16), self.zero16, 0, True, m == 1)
        for i in range(1, m):
            d16 = s_half(dconv2(d16), d16, i, True, i == m - 1)
        dx16 = torch.empty((B, D), dtype=H16, device=self.dev)
        for k in range(m, self.T_free):
            _k_mix[(B, D // 1024)](self.Fh, self.alpha, dx16, D, m=m, BLOCK=1024,
                                   REBASE=k in self.refresh)
            if k in self.refresh:
                xr = xr + dx16.float()
                c1rb, ur, c2rb = self.k_refresh(xr.view(shp), th["conv1"], th["conv2"],
                                                th["b1"], th["b2"], h)
                d16 = s_half(self.zero16.view(shp), self.zero16, k % m, True, True)
            else:
                d16 = s_half(dconv2(dx16), dx16, k % m, True, True)
        # z_free = block_sweep(lift(f))
        u, du16 = self.k_free_u_last(c1rb, conv(d16.view(shp), W1), ur)
        s = torch.empty_like(h)
        ds16 = s_half(conv(du16, W2), self.zero16, 0, False, False, s)
        return u, s, c1rb + conv(ds16.view(shp), W1).float()

    def _sweep(self, s, e, u, u16, h016, p016, ws, W1, W2, y1h):
        """One coupled Gauss-Seidel step (vision.train.gs_step), optionally damped.
        Returns the next (s, e, u, u16, fp16(h_0)) with u = u_hat(s) + e_u."""
        th, ps, L, B, C = self.p["theta"], self.p["psi"], self.L, self.B, self.C
        damp, DAMP, t = self.damp, self.damp != 1.0, self.t
        st_mid, q_mid, h16 = [None] * L, [None] * L, h016
        for l in range(1, L - 1):
            lay = th["stem"][l]
            q = conv(h16, ws[l], self.strides[l], self.pads[l])
            st_mid[l], q_mid[l] = torch.empty((B * G * 8,), device=self.dev), q
            h16 = torch.empty_like(q)
            self._gk(_k_mid_fwd, self.hw[l + 1], q.shape[3], q, lay["b"], lay["g"], lay["bn"], e[l],
                     h16, st_mid[l], 1.0 if DAMP else ES)
        qL = conv(h16, ws[L - 1], self.strides[L - 1], self.pads[L - 1])
        c2 = conv(u16, W2)
        f32 = lambda: torch.empty_like(s)
        s_new, s16, g16, pre, pooled = f32(), torch.empty_like(c2), torch.empty_like(c2), f32(), \
            torch.empty((B, C), device=self.dev)
        so, so16, st = f32(), torch.empty_like(c2), torch.empty((B * G * 8,), device=self.dev)
        self._gk(_k_s, 8, C, c2, qL, th["b2"], th["stem"][L - 1]["b"], e[L - 1], u, e[L + 1], s,
                 ps["g_head"], ps["bn_head"], s_new, s16, so, so16, g16, pre, st, pooled,
                 t, self.floor, damp, DAMP=DAMP)
        dxo = self.k_readout(pooled, ps["V"], ps["c"], y1h, ps["g_head"])
        c1n = conv(s16, W1)
        eu, bgc, q16 = f32(), f32(), torch.empty_like(c2)
        self._gk(_k_eu, 8, C, conv_t(g16, W2), dxo, u, s_new, st, c1n, th["b1"], self.beta, e[L],
                 eu, bgc, q16, t, damp, DAMP=DAMP)
        es, eL, q, un, un16 = f32(), f32(), torch.empty_like(c2), f32(), torch.empty_like(c2)
        self._gk(_k_es, 8, C, conv_t(q16, W1), bgc, pre, st, c1n, th["b1"], eu, e[L + 1], e[L - 1],
                 es, eL, q, un, un16, t, damp, DAMP=DAMP)
        en = [None] * (L - 1) + [eL, eu, es]
        for l in range(L - 2, 0, -1):
            lay = th["stem"][l]
            tq = conv_t(q, ws[l + 1], self.strides[l + 1], self.pads[l + 1], self.opad[l + 1])
            en[l] = torch.empty(tq.shape, device=self.dev) if DAMP else tq
            q = torch.empty_like(tq)
            self._gk(_k_mid_bwd, self.hw[l + 1], tq.shape[3], tq, q_mid[l], lay["b"], lay["g"],
                     st_mid[l], e[l], en[l], q, damp, DAMP=DAMP)
        en[0], h016 = self.k_first(conv_t(q, ws[1], self.strides[1], self.pads[1], self.opad[1]),
                                   p016, e[0])
        # the encoder errors below e_L are FP16 ES-scaled (the conv_t outputs) in plain sweeps
        if DAMP:
            un, un16 = self.k_new_u(conv(so16, W1), th["b1"], eu)
            s_new = so
        return s_new, en, un, un16, h016

    def _grads(self, hs, u, s, e, u_free, s_free, x_inj, y1h):
        """EP weight gradient (+ variance penalty) and readout gradient by autograd
        (FP32, TF32 convolutions) into Gr; returns (loss, acc) of the free state."""
        req = [a.detach().requires_grad_() for a in jax.tree_util.tree_leaves(self.p)]
        p = jax.tree_util.tree_unflatten(self.treedef, req)
        tot, loss, acc = self.k_loss(p, self.x, hs, u, s, e, u_free, s_free, x_inj, y1h,
                                     self.y, self.beta)
        torch._foreach_copy_(jax.tree_util.tree_leaves(self.g), torch.autograd.grad(tot, req))
        return loss.detach(), acc

    def _adam_project(self):
        """optax chain(clip_by_global_norm(1), add_decayed_weights(wd), adam(lr)), then
        model.project_spectral."""
        gnorm = self.Gr.norm()
        g = torch.where(gnorm < 1.0, self.Gr, self.Gr / gnorm) + self.c["wd"] * self.P
        self.Mo.mul_(0.9).add_(0.1 * g)
        self.Ve.mul_(0.999).add_(0.001 * g.square())
        self.P.sub_(self.hyp[0] * (self.Mo / self.hyp[1]) / ((self.Ve / self.hyp[2]).sqrt() + 1e-8))
        if self.c.get("cap", 0.0) > 0.0:                      # conv1 / conv2 on two streams
            th, cur = self.p["theta"], torch.cuda.current_stream()
            self.side.wait_stream(cur)
            with torch.cuda.stream(self.side):
                sc2 = self.k_proj(th["conv2"], self.v0[1])
            sc1 = self.k_proj(th["conv1"], self.v0[0])
            cur.wait_stream(self.side)
            th["conv1"].mul_(sc1)
            th["conv2"].mul_(sc2)

    def _forward_grads(self):
        """Free phase, nudged phase and gradients into Gr; accumulates the logs."""
        th, L = self.p["theta"], self.L
        ws = [w_oihw(lay["w"], H16) for lay in th["stem"]]
        W1, W2 = w_oihw(th["conv1"], H16), w_oihw(th["conv2"], H16)
        y1h = torch.zeros((self.B, self.n_cls), device=self.dev).scatter_(1, self.y[:, None], 1.0)
        hs_free = self.k_stem(self.x, th)
        u_free, s_free, c1fb = self._free(W1, W2, hs_free[-1])
        self.z_free = (u_free, s_free)
        # nudged phase from (s_free, e = 0)
        s, p0 = s_free, hs_free[0]
        e = [torch.zeros_like(h) for h in hs_free] + [torch.zeros_like(u_free), torch.zeros_like(s)]
        u, u16 = self.k_new_u(c1fb, torch.zeros_like(th["b1"]), e[L])
        h016 = h016_free = p0.to(H16)        # the first prediction p_0, loop invariant
        e = [a.to(H16) for a in e[:L - 1]] + e[L - 1:] if self.damp == 1.0 else e
        for _ in range(self.T_n):
            e_prev = e
            s, e, u, u16, h016 = self._sweep(s, e, u, u16, h016, h016_free, ws, W1, W2, y1h)
        if self.damp == 1.0:                                   # FP16 ES-scaled -> FP32
            e, e_prev = ([a.float() / ES for a in x[:L - 1]] + x[L - 1:] for x in (e, e_prev))
        hs = self.k_recon(e, p0, ws, th)
        loss, acc = self._grads(hs, u, s, e, u_free, s_free, hs_free[-1], y1h)
        e_free = 0.5 * (u_free - act(c1fb, self.t)).square().sum() / self.B
        self.sums.add_(torch.cat([torch.stack([loss, acc]), self.k_rel(e, e_prev)]))
        self.last.copy_(torch.stack([loss, e_free]))

    def _step(self):
        self._forward_grads()
        self._adam_project()

    # --------------------------------- driver ---------------------------------
    def _capture(self):
        """Warm up (compile, autotuning) on a side stream, restore the state, and
        capture one step."""
        bufs = (self.P, self.Mo, self.Ve, self.sums, self.last)
        state = [a.clone() for a in bufs]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        for a, b in zip(bufs, state):
            a.copy_(b)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()
        torch.cuda.synchronize()

    def run_step(self, x, y, sign, hyp):
        """One training step from device tensors: x (B,32,32,3) f32, y (B,), the beta
        sign and hyp = (lr, 1 - 0.9^k, 1 - 0.999^k)."""
        self.x.copy_(x)
        self.y.copy_(y)
        self.beta.copy_(sign * self.c["beta"])
        self.hyp.copy_(hyp)
        if self.graph is None:
            self._capture()
        self.graph.replay()
        self.count += 1

    def _hyp_table(self, n):
        k = np.arange(self.count, self.count + n)
        lr = np.asarray(self.lr_fn(jnp.asarray(k)), np.float64)
        tab = np.stack([lr, 1.0 - 0.9 ** (k + 1), 1.0 - 0.999 ** (k + 1)], 1)
        return torch.tensor(tab, dtype=torch.float32, device=self.dev)

    def train_epoch(self, key, perm, nsteps, get_batch, chunk=100):
        """The JAX loop of vision.train.run for one epoch: the same key splits, batches
        (get_batch) and beta signs, the steps run by the engine. Returns (key, logs,
        sums) with sums = (loss sum, acc sum, per-node dE sum)."""
        bs = self.B
        key, kas, kss = _split_keys(key, nsteps)
        kas = np.asarray(kas)
        signs = torch.from_dlpack(_signs(kss))
        hyp = self._hyp_table(nsteps)
        perm = np.asarray(perm)
        self.sums.zero_()
        keep = []
        for c0 in range(0, nsteps, chunk):
            n = min(chunk, nsteps - c0)
            xs, ys = zip(*(get_batch(kas[c0 + i], perm[(c0 + i) * bs:(c0 + i + 1) * bs])
                           for i in range(n)))
            X, Y = jnp.stack(xs), jnp.stack(ys).astype(jnp.int32)
            Xt, Yt = torch.from_dlpack(X), torch.from_dlpack(Y)
            for i in range(n):
                self.run_step(Xt[i], Yt[i], signs[c0 + i], hyp[c0 + i])
            ev = torch.cuda.Event()
            ev.record()
            keep.append((X, Y, ev))           # JAX buffers stay alive until read
            if len(keep) > 2:
                keep.pop(0)[2].synchronize()
        torch.cuda.synchronize()
        sm, last = self.sums.cpu().numpy(), self.last.cpu().numpy()
        return key, {"loss": last[0], "e_free": last[1]}, (sm[0], sm[1], sm[2:])

    def params(self):
        return jax.tree_util.tree_map(lambda a: jnp.asarray(a.cpu().numpy()), self.p)

    def opt_state(self):
        return {"mu": self.Mo.cpu().numpy(), "nu": self.Ve.cpu().numpy(), "count": self.count}


@jax.jit
def _signs(kss):
    return jax.vmap(lambda k: jnp.where(jax.random.bernoulli(k, 0.5), 1.0, -1.0))(kss)


@functools.partial(jax.jit, static_argnums=1)
def _split_keys(key, n):
    """The per-step `key, ka, ks = jax.random.split(key, 3)` of vision.train.run."""
    def body(k, _):
        k, ka, ks = jax.random.split(k, 3)
        return k, (ka, ks)
    key, (kas, kss) = jax.lax.scan(body, key, None, length=n)
    return key, kas, kss
