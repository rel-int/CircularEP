"""CUDA C++ (sm_90a) + cuBLASLt engine for the standard Sudoku recipe
(`python -m sudoku.train --engine fast`).

Written by Gemini 4 Neon as the CircularEP-speedrun Track 3 engine. It computes the
same training step as sudoku.train (RECIPE, make_train_step -> make_lr_blend ->
project_spectral(cap_eff)) and the same spectral-radius probe as
core.diagnostics.spectral_radius; sudoku.train keeps its loop, data stream, rho
controller, validation and checkpoints. Only the arithmetic differs:
- Free phase: Anderson (m=13, T=150) on the main node with an FP16 / INT8-compressed
  history and a warp FP64 mixing solve, FP16 Tensor Core GEMMs with FP32 accumulation,
  and early exit of samples whose relative residual is below 5.5e-4 (checked every 4
  iterations; the conv_tol = 1e-3 gate is unchanged).
- Nudged phase: the +beta and -beta phases batched as one 2B-row Anderson (m=2, T=5)
  coupled Gauss-Seidel solve with BF16 history.
- Weight gradient (the "ec" estimator), variance penalty and readout CE gradient in
  closed form; clip -> weight decay -> Adam -> LR-scale blend -> spectral projection
  fused into three kernels.
- rho(J) probe: 80 plain sweeps then 60 power iterations of FP16 linearised sweeps.
"""
import ctypes
import os

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F

import fast as _build
from . import model as M

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast.cu")
_LIB = None
_ORDER = [("theta", k) for k in ("Ws", "bs", "Wt1", "bt1", "Wt2", "bt2",
                                  "Wc1", "bc1", "Wc2", "bc2")] + \
         [("psi", k) for k in ("g_head", "b_head", "V", "c")]
P_PAD, DT_PAD = 96, 176


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = _build.load(_SRC)
        _LIB.cep_init()
    return _LIB


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p(0)


def _to_torch(a):
    """A JAX (or numpy) array as a torch tensor on the GPU, sharing memory when it can."""
    if isinstance(a, jax.Array):
        return torch.from_dlpack(a.block_until_ready())
    return torch.as_tensor(np.asarray(a), device="cuda")


class Engine:
    """Holds the parameters, the Adam moments and the workspaces on the GPU.

    update(params, px, py, cap_eff) -> (params, logs) is the original
    step_fn -> lr_blend -> proj(cap_eff) sequence; rho(theta, puz) is
    core.diagnostics.spectral_radius with the recipe's 80-sweep free phase. params go
    in and out as JAX pytrees (copied through DLPack); an input that is the pytree the
    previous update returned is not copied back in."""

    def __init__(self, c, params, lr_table):
        if (M.P, M.D_T, M.D_C, int(c["C"]), int(c["m_free"]), int(c["nudge_m"])) != \
                (81, 162, 1024, 512, 13, 2):
            raise ValueError("sudoku.fast is specialised for the standard recipe "
                             "(9x9, C=512, D_T=162, D_C=1024, m_free=13, nudge_m=2)")
        base, t = c["act_spec"].split("@")
        assert base == "gelu", c["act_spec"]
        self.c = c
        self.lib = _lib()
        self.dev = torch.device("cuda")
        self.act_temp = float(t)
        self.inv_temp = 1.0 / self.act_temp
        self.lr = np.asarray(lr_table, np.float64)
        self.skip_tol = 5.5e-4          # free-phase early exit (relative residual)
        self.step_count = 0
        self.pos_oh = _to_torch(M._POS_OH).to(self.dev, torch.float32).contiguous()

        ks = jax.random.split(jax.random.PRNGKey(0), len(M.MIX_MATS))   # = project_spectral
        self.proj_v0 = {}
        for name, k in zip(M.MIX_MATS, ks):
            v = jax.random.normal(k, (params["theta"][name].shape[1],))
            self.proj_v0[name] = torch.tensor(np.asarray(v / (jnp.linalg.norm(v) + 1e-12)),
                                              dtype=torch.float32, device=self.dev)
        self._proj_v0_ptrs = (ctypes.c_void_p * 4)(*[self.proj_v0[k].data_ptr() for k in M.MIX_MATS])
        self._rho_v0 = {}

        self.params = {g: {k: torch.empty(tuple(v.shape), dtype=torch.float32, device=self.dev)
                           for k, v in sub.items()} for g, sub in params.items()}
        self._load(params)
        zeros = lambda: {g: {k: torch.zeros_like(v) for k, v in sub.items()}
                         for g, sub in self.params.items()}
        self.adam_m, self.adam_v, self.grads = zeros(), zeros(), zeros()
        scales = [float(c["tok_lr_scale"]) if g == "theta" and k in M.TOK_LEAVES else
                  float(c["chan_lr_scale"]) if g == "theta" and k in M.CHAN_LEAVES else 1.0
                  for g, k in _ORDER]
        self._lr_scales = (ctypes.c_float * 14)(*scales)
        self._n_elems = (ctypes.c_int * 14)(*[self.params[g][k].numel() for g, k in _ORDER])
        ptrs = lambda d: (ctypes.c_void_p * 14)(*[d[g][k].data_ptr() for g, k in _ORDER])
        self._p_ptrs, self._g_ptrs = ptrs(self.params), ptrs(self.grads)
        self._m_ptrs, self._v_ptrs = ptrs(self.adam_m), ptrs(self.adam_v)
        self._d_gnorm_sq = torch.zeros((1,), dtype=torch.float32, device=self.dev)
        self._out = None
        self._alloc(int(c["bs"]))
        self._warmup(int(c["bs"]))

    # ------------------------------------------------------------ params in / out
    def _load(self, params):
        for g, k in _ORDER:
            self.params[g][k].copy_(_to_torch(params[g][k]))

    def _export(self):
        out = {g: {k: v.clone() for k, v in sub.items()} for g, sub in self.params.items()}
        torch.cuda.current_stream().synchronize()
        return {g: {k: jax.dlpack.from_dlpack(v) for k, v in sub.items()} for g, sub in out.items()}

    # ------------------------------------------------------------ workspaces
    def _alloc(self, B):
        dev, B2 = self.dev, 2 * B
        P, C, DT, DC, m = M.P, 512, M.D_T, M.D_C, 13
        f32, f16, bf16 = torch.float32, torch.float16, torch.bfloat16
        z = lambda *s, dt=f32: torch.zeros(s, dtype=dt, device=dev)
        state = lambda b: (z(b, C, DT), z(b, P, C), z(b, P, DC), z(b, P, C))
        self._ws_B = B
        # free phase: two FP16 anchors + the INT8 history in one byte buffer
        self._F_h = z(B * P * C * (4 + m), dt=torch.uint8)
        self._G_hat, self._G_scale = z(B, P, m, C, dt=torch.int8), z(B, P, 2 * m)
        self._gram, self._a_act, self._r_accum = z(B, m, m), z(B, m), z(B, m)
        self._d_gn2, self._d_x2 = z(B), z(B)
        (self._x_act, self._u_act, self._f_act, self._f_tmp,
         self._x_inj_act) = (z(B, P, C, dt=f16) for _ in range(5))
        self._s_final = z(B, P, C)
        (self._active_idx, self._active_tmp, self._conv_flag, self._keep_src,
         self._done_dst, self._done_src) = (z(B, dt=torch.int32) for _ in range(6))
        self._d_counts = z(2, dt=torch.int32)
        # shared 2B FP16 scratch
        self._u_T_pad, self._h_t_pad = z(B2, C, P_PAD, dt=f16), z(B2, C, DT_PAD, dt=f16)
        self._t_T_pad, self._t_norm = z(B2, C, P_PAD, dt=f16), z(B2, P, C, dt=f16)
        self._h_c_pad, self._s_h16 = z(B2, P, DC, dt=f16), z(B2, P, C, dt=f16)
        self._zf, self._z1 = state(B), state(B)
        # nudged phase (2B rows, BF16 Anderson history)
        self._x_inj2, self._y2 = z(B2, P, C), z(B2, P, dt=torch.uint8)
        self._z2b, self._ea, self._eb = state(B2), state(B2), state(B2)
        (self._Fh_s0, self._Fh_s1, self._Fh_e0, self._Fh_e1,
         self._Gh_s0, self._Gh_s1, self._Gh_e0, self._Gh_e1) = (z(B2, P, C, dt=bf16) for _ in range(8))
        self._xb_s, self._xb_es = z(B2, P, C), z(B2, P, C)
        self._sc2, self._w_mask, self._Bw_buf, self._c2b = z(B2), z(B), z(1), z(B2)
        self._ng00, self._ng01, self._ng11 = (z(B2, dt=torch.float64) for _ in range(3))
        self._ln_y, self._ln_inv, self._gC_s = z(B2, P, C), z(B2, P), z(B2, P, C)
        self._ew3_p_sum, self._d_logs = z(P, C), z(2)
        # rho probe
        self._ht_deriv_h16, self._hc_deriv_h16 = z(B, C, DT_PAD, dt=f16), z(B, P, DC, dt=f16)
        self._rho_t_ln, self._rho_t_inv = z(B, P, C), z(B, P)
        self._rho_f32_tmp, self._rho_lam = z(B, P, C), z(B)
        # padded FP16 / BF16 token-mix weights
        self._Wt1_pad, self._bt1_pad = z(P_PAD, DT_PAD, dt=f16), z(DT_PAD, dt=f16)
        self._Wt2_pad, self._bt2_pad = z(DT_PAD, P_PAD, dt=f16), z(P_PAD, dt=f16)
        self._Wt1_unsc_pad, self._Wt2_unsc_pad = z(P_PAD, DT_PAD, dt=f16), z(DT_PAD, P_PAD, dt=f16)
        self._Wt1_bf_pad, self._Wt2_bf_pad = z(P_PAD, DT_PAD, dt=bf16), z(DT_PAD, P_PAD, dt=bf16)

    def _prep_weights(self, theta):
        t, inv_t, P, DT = self.act_temp, self.inv_temp, M.P, M.D_T
        self._Wt1_pad[:P, :DT].copy_(theta["Wt1"] * t)
        self._bt1_pad[:DT].copy_(theta["bt1"] * t)
        self._Wt2_pad[:DT, :P].copy_(theta["Wt2"] * inv_t)
        self._bt2_pad[:P].copy_(theta["bt2"])
        self._Wt1_unsc_pad[:P, :DT].copy_(theta["Wt1"])
        self._Wt2_unsc_pad[:DT, :P].copy_(theta["Wt2"])
        self._Wt1_bf_pad[:P, :DT].copy_(theta["Wt1"])
        self._Wt2_bf_pad[:DT, :P].copy_(theta["Wt2"])
        return ((theta["Wc1"] * t).half(), (theta["bc1"] * t).half(), (theta["Wc2"] * inv_t).half(),
                theta["bc2"].half(), theta["Wc1"].half(), theta["Wc2"].half(),
                theta["Wc1"].bfloat16(), theta["Wc2"].bfloat16())

    def _embed(self, theta, px):
        Ws = theta["Ws"]
        return (Ws[:10][px.long()] + (self.pos_oh @ Ws[10:] + theta["bs"]).unsqueeze(0)).contiguous()

    def _s0_bias(self, theta):
        hc0 = F.gelu(theta["bc1"] * self.act_temp, approximate="tanh") * self.inv_temp
        return hc0 @ theta["Wc2"] + theta["bc2"]

    # ------------------------------------------------------------ kernels
    def _forward_and_grads(self, px, py, s_override=None, w_override=None):
        """The free phase, gate, nudged phases and all gradients on (px, py) (torch uint8).
        Debug only: s_override (B, 81, 512) float32 replaces the free phase's final
        iterate (z_free is rebuilt from it by one sweep), w_override (B,) the gate."""
        theta, psi, c = self.params["theta"], self.params["psi"], self.c
        B = px.shape[0]
        Wc1_s, bc1_s, Wc2_s, bc2, _, Wc2_unsc, Wc1_bf, Wc2_bf = self._prep_weights(theta)
        x_inj = self._embed(theta, px)
        x_inj_h16 = x_inj.half().contiguous()
        s0_bias_h16 = self._s0_bias(theta).half().contiguous()
        g_th, g_ps = self.grads["theta"], self.grads["psi"]
        self.lib.cep_full_forward_and_grads(
            ctypes.c_int(B), ctypes.c_int(int(c["T_free"])), ctypes.c_int(int(c["nudge_T"])),
            ctypes.c_float(float(c["norm_eps"])), ctypes.c_float(self.inv_temp), ctypes.c_float(1e-2),
            ctypes.c_float(float(c["beta"])), ctypes.c_float(float(c["conv_tol"])),
            ctypes.c_float(float(c["var_pen"])), ctypes.c_float(float(c["var_target"])),
            ctypes.c_float(self.skip_tol), ctypes.c_int(4), ctypes.c_int(1),
            _ptr(self._Wt1_pad), _ptr(self._bt1_pad), _ptr(self._Wt2_pad), _ptr(self._bt2_pad),
            _ptr(self._Wt2_unsc_pad),
            _ptr(Wc1_s), _ptr(bc1_s), _ptr(Wc2_s), _ptr(bc2), _ptr(Wc2_unsc),
            _ptr(self._Wt1_bf_pad), _ptr(self._Wt2_bf_pad), _ptr(Wc1_bf), _ptr(Wc2_bf),
            _ptr(self.pos_oh),
            _ptr(psi["g_head"]), _ptr(psi["b_head"]), _ptr(psi["V"]), _ptr(psi["c"]),
            _ptr(px), _ptr(py),
            _ptr(x_inj), _ptr(x_inj_h16), _ptr(s0_bias_h16),
            _ptr(self._F_h), _ptr(self._G_hat), _ptr(self._G_scale), _ptr(self._gram), _ptr(self._a_act),
            _ptr(self._r_accum), _ptr(self._d_gn2), _ptr(self._d_x2),
            _ptr(self._x_act), _ptr(self._u_act), _ptr(self._f_act), _ptr(self._f_tmp), _ptr(self._x_inj_act),
            _ptr(self._u_T_pad), _ptr(self._h_t_pad), _ptr(self._t_T_pad), _ptr(self._t_norm),
            _ptr(self._h_c_pad), _ptr(self._s_h16),
            _ptr(self._active_idx), _ptr(self._active_tmp), _ptr(self._conv_flag), _ptr(self._keep_src),
            _ptr(self._done_dst), _ptr(self._done_src), _ptr(self._d_counts),
            _ptr(self._s_final),
            *(_ptr(a) for a in self._zf), *(_ptr(a) for a in self._z1),
            _ptr(self._x_inj2), _ptr(self._y2),
            *(_ptr(a) for a in self._z2b), *(_ptr(a) for a in self._ea), *(_ptr(a) for a in self._eb),
            _ptr(self._Fh_s0), _ptr(self._Fh_s1), _ptr(self._Fh_e0), _ptr(self._Fh_e1),
            _ptr(self._Gh_s0), _ptr(self._Gh_s1), _ptr(self._Gh_e0), _ptr(self._Gh_e1),
            _ptr(self._xb_s), _ptr(self._xb_es), _ptr(self._sc2), _ptr(self._w_mask),
            _ptr(self._Bw_buf), _ptr(self._c2b),
            _ptr(self._ng00), _ptr(self._ng01), _ptr(self._ng11),
            _ptr(self._ln_y), _ptr(self._ln_inv), _ptr(self._gC_s), _ptr(self._ew3_p_sum),
            *(_ptr(g_th[k]) for k in ("Ws", "bs", "Wt1", "bt1", "Wt2", "bt2", "Wc1", "bc1", "Wc2", "bc2")),
            *(_ptr(g_ps[k]) for k in ("g_head", "b_head", "V", "c")),
            _ptr(self._d_logs), _ptr(s_override), _ptr(w_override),
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        )

    def _adam_blend_proj(self, step, cap_eff):
        c = self.c
        b1, b2 = float(c["adam_b1"]), 0.999                   # optax.adam defaults b2, eps
        self.lib.cep_adam_blend_proj(
            self._p_ptrs, self._g_ptrs, self._m_ptrs, self._v_ptrs, self._p_ptrs,
            self._lr_scales, self._n_elems, self._proj_v0_ptrs, _ptr(self._d_gnorm_sq),
            ctypes.c_float(float(c["clip"])), ctypes.c_float(float(c["wd"])),
            ctypes.c_float(b1), ctypes.c_float(b2), ctypes.c_float(1e-8),
            ctypes.c_float(float(self.lr[step])),
            ctypes.c_float(1.0 / (1.0 - b1 ** (step + 1))), ctypes.c_float(1.0 / (1.0 - b2 ** (step + 1))),
            ctypes.c_float(float(cap_eff)), ctypes.c_int(1),
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        )

    def _warmup(self, B):
        Wc1_s, bc1_s, Wc2_s, bc2, _, Wc2_unsc, Wc1_bf, Wc2_bf = self._prep_weights(self.params["theta"])
        self.lib.cep_autotune_gemms(
            ctypes.c_int(B),
            _ptr(self._Wt1_pad), _ptr(self._bt1_pad), _ptr(self._Wt2_pad), _ptr(self._bt2_pad),
            _ptr(self._Wt2_unsc_pad),
            _ptr(Wc1_s), _ptr(bc1_s), _ptr(Wc2_s), _ptr(bc2), _ptr(Wc2_unsc),
            _ptr(self._Wt1_bf_pad), _ptr(self._Wt2_bf_pad), _ptr(Wc1_bf), _ptr(Wc2_bf),
            _ptr(self._u_T_pad), _ptr(self._h_t_pad), _ptr(self._t_T_pad),
            _ptr(self._t_norm), _ptr(self._h_c_pad), _ptr(self._s_h16),
            _ptr(self._x_inj_act), _ptr(self._f_act), _ptr(self._eb[2]),
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        )
        torch.cuda.synchronize()

    # ------------------------------------------------------------ public
    @torch.no_grad()
    def update(self, params, px, py, cap_eff):
        """One training step on the batch (px, py) (JAX int arrays (B, 81), py = sol-1):
        the original step_fn, lr_blend and proj(cap_eff). Returns (params, logs) with
        logs e_free, loss, gate_frac (torch scalars on the GPU)."""
        if params is not self._out:
            self._load(params)
        px_t = _to_torch(px).to(torch.uint8).contiguous()
        py_t = _to_torch(py).to(torch.uint8).contiguous()
        B = px_t.shape[0]
        self._forward_and_grads(px_t, py_t)
        logs = dict(e_free=0.5 * self._d_logs[0] / B, loss=self._d_logs[1].clone(),
                    gate_frac=self._w_mask[:B].mean())
        self._adam_blend_proj(self.step_count, cap_eff)
        self.step_count += 1
        self._out = self._export()
        return self._out, logs

    @torch.no_grad()
    def rho(self, theta, puz):
        """rho(J) of theta on the puzzles `puz` (JAX int (B, 81)); theta as a JAX pytree."""
        th = {k: _to_torch(v).to(self.dev, torch.float32).contiguous() for k, v in theta.items()}
        px = _to_torch(puz).to(torch.uint8).contiguous()
        B = px.shape[0]
        if B not in self._rho_v0:
            v = jax.random.normal(jax.random.PRNGKey(1), (B, M.P, 512))
            v = v / (jnp.linalg.norm(v.reshape(B, -1), axis=1).reshape(B, 1, 1) + 1e-20)
            self._rho_v0[B] = torch.tensor(np.asarray(v), dtype=torch.float32, device=self.dev)
        Wc1_s, bc1_s, Wc2_s, bc2, Wc1_unsc, Wc2_unsc, _, _ = self._prep_weights(th)
        x_inj = self._embed(th, px)
        x_inj16 = x_inj.half().contiguous()
        self._f_act[:B].copy_((x_inj + self._s0_bias(th).view(1, 1, -1)).half())
        v_buf = self._rho_v0[B].clone()
        self.lib.cep_rho_probe(
            ctypes.c_int(B), ctypes.c_int(80), ctypes.c_int(60),
            ctypes.c_float(float(self.c["norm_eps"])), ctypes.c_float(self.inv_temp),
            _ptr(self._Wt1_pad), _ptr(self._bt1_pad), _ptr(self._Wt2_pad), _ptr(self._bt2_pad),
            _ptr(Wc1_s), _ptr(bc1_s), _ptr(Wc2_s), _ptr(bc2),
            _ptr(self._Wt1_unsc_pad), _ptr(self._Wt2_unsc_pad), _ptr(Wc1_unsc), _ptr(Wc2_unsc),
            _ptr(x_inj16), _ptr(v_buf),
            _ptr(self._f_act), _ptr(self._f_tmp), _ptr(self._u_act),
            _ptr(self._u_T_pad), _ptr(self._h_t_pad), _ptr(self._t_T_pad),
            _ptr(self._t_norm), _ptr(self._h_c_pad),
            _ptr(self._ht_deriv_h16), _ptr(self._hc_deriv_h16),
            _ptr(self._ln_y), _ptr(self._ln_inv), _ptr(self._rho_t_ln), _ptr(self._rho_t_inv),
            _ptr(self._s_final), _ptr(self._rho_f32_tmp),
            _ptr(self._d_gn2), _ptr(self._d_x2), _ptr(self._rho_lam),
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        )
        return float(self._rho_lam[:B].mean().item())
