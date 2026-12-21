"""CUDA C++ (sm_90a) + cuBLASLt engine for the recursive circular model
(`python -m recursive.train --engine fast`).

Keeps the recipe, hyperparameters, deep-supervision schedule, pruning rule, data
stream, centred +/-beta EP update, delta-rule readout and evaluation of
recursive.pipeline unchanged; only the arithmetic differs:
- Free phase: FP32 (CUBLAS_COMPUTE_32F) Anderson acceleration (m=13) on the main node s
  only, zero-transpose strided batched token-MLP GEMMs, incremental Gram updates, warp
  FP64 Cholesky, early exit of converged samples (checked every 8 iterations) and one
  FP32 polish sweep.
- Nudged phase (T_nudg=500 heavy-ball steps): delta coordinates z = z_free + dz, so the
  8 GEMMs per step act on O(beta) perturbations and run on FP16 Tensor Cores (scaled by
  128), with 50-step CUDA graphs.
  State storage (environment variable REC_FAST_FP32_MASTER, read at compile time):
  1 (default): FP32 dt/ds, FP32 master dh_t/dh_c and FP32 momentums; the FP16 (x128)
     hidden deltas are only GEMM inputs. Gradients match the FP32 JAX reference.
  0: dh_t/dh_c held only as FP16 (x128) and BF16 momentums. About 20% faster; its
     rounding visibly perturbs the small-gradient leaves (bt2, bt1) on trained weights
     (recursive/tools/cmp_grads.py --emulate reproduces it).
- Contrastive EP gradient, variance penalty, readout CE, Adam with per-leaf LR scale,
  spectral projection and EMA in FP32 CUDA C++ + cuBLASLt.
"""
import ctypes
import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F

import fast as _build
from recursive import model as M
from recursive import pipeline as P
from sudoku.data import positional_ids

_CUDA_SRC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast.cu")

_LIB_CACHE = None

_PARAM_ORDER = [
    ("theta", "Ws"), ("theta", "bs"),
    ("theta", "Wt1"), ("theta", "bt1"),
    ("theta", "Wt2"), ("theta", "bt2"),
    ("theta", "Wc1"), ("theta", "bc1"),
    ("theta", "Wc2"), ("theta", "bc2"),
    ("theta", "Wy"),
    ("psi", "g_head"), ("psi", "b_head"),
    ("psi", "V"), ("psi", "c"),
]

P_DIM = 81
P_PAD = 96
C_DIM = 120
DT_DIM = 162
DT_PAD = 176
DC_DIM = 240
M_FREE = 13


def _get_cuda_lib():
    global _LIB_CACHE
    if _LIB_CACHE is None:
        fp32_master = os.environ.get("REC_FAST_FP32_MASTER", "1") == "1"
        _LIB_CACHE = _build.load(_CUDA_SRC_PATH, defines={"REC_FP32_MASTER": int(fp32_master)})
        _LIB_CACHE.rec_init()
    return _LIB_CACHE


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p(0)


def _parse_act_temp(act_spec: str) -> float:
    if act_spec == "gelu":
        return 1.0
    if act_spec.startswith("gelu@"):
        return float(act_spec.split("@", 1)[1])
    raise ValueError(f"recursive.fast supports gelu / gelu@t only, got act_spec={act_spec!r}")


def _make_jax_v0_dict():
    ks = jax.random.split(jax.random.PRNGKey(0), len(M.MIX_MATS))
    cols = {"Wt1": DT_DIM, "Wt2": P_DIM, "Wc1": DC_DIM, "Wc2": C_DIM}
    out = {}
    for name, k in zip(M.MIX_MATS, ks):
        v = jax.random.normal(k, (cols[name],))
        v = v / (jnp.linalg.norm(v) + 1e-12)
        out[name] = np.asarray(v, dtype=np.float32)
    return out


def _pos_oh_np():
    row_id, col_id, box_id = positional_ids(9)
    oh = lambda a: np.eye(9, dtype=np.float32)[a]
    return np.ascontiguousarray(np.concatenate([oh(row_id), oh(col_id), oh(box_id)], axis=1))


def _lr_at(step: int, lr: float, lr_min: float, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return lr * (step / max(warmup, 1))
    decay_steps = max(total_steps - warmup, 1)
    c = min(step - warmup, decay_steps)
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * c / decay_steps))
    return (lr - lr_min) * cos_decay + lr_min


class RecursiveFastEngine:
    """End-to-end CUDA C++ + cuBLASLt engine for the recursive circular model."""

    def __init__(self, cfg, init_params_np, total_steps: int, *,
                 skip_tol: float = 1e-4, check_every: int = 8, n_polish: int = 1,
                 aa_beta: float = 1.0, use_graph: bool = True):
        c = P.merge_cfg(cfg)
        if int(c["N"]) != 9 or int(c["C"]) != C_DIM or int(round(c["r_t"] * P_DIM)) != DT_DIM \
                or int(round(c["r_c"] * C_DIM)) != DC_DIM or int(c["m"]) != M_FREE:
            raise ValueError(
                f"recursive.fast is specialized for N=9, C=120, D_T=162, D_C=240, m=13; got {c}"
            )
        self.cfg = c
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream(device=self.device)
        self.lib = _get_cuda_lib()
        self.fp32_master = bool(self.lib.rec_fp32_master())

        self.act_temp = _parse_act_temp(c["act_spec"])
        self.inv_temp = 1.0 / self.act_temp
        self.norm_eps = float(c["norm_eps"])
        self.beta = float(c["beta"])
        self.lr_h = float(c["lr_h"])
        self.mom = float(c["mom"])
        self.T_free = int(c["T_free"])
        self.T_free_warm = int(c["T_free_warm"])
        self.T_nudg = int(c["T_nudg"])
        self.var_pen = float(c["var_pen"])
        self.var_target = float(c["var_target"])
        self.y_rate = float(c["y_rate"])
        self.cap = float(c["cap"])
        self.wd = float(c["wd"])
        self.ema_decay = float(c["ema"])
        self.skip_tol = float(skip_tol)
        self.check_every = int(check_every)
        self.n_polish = int(n_polish)
        self.aa_beta = float(aa_beta)
        self.use_graph = bool(use_graph)

        self.total_steps = int(total_steps)
        self.warmup_steps = min(
            int(c["warmup"]) or min(200, max(1, self.total_steps // 10)),
            max(1, self.total_steps // 2),
        )
        self.lr_peak = float(c["lr"])
        self.lr_min = float(c["lr_min"])
        self.step_count = 0
        self.ema_steps = 0

        self.pos_oh = torch.tensor(_pos_oh_np(), dtype=torch.float32, device=self.device).contiguous()
        v0_np = _make_jax_v0_dict()
        self.proj_v0 = {k: torch.tensor(v, dtype=torch.float32, device=self.device).contiguous() for k, v in v0_np.items()}
        self._proj_v0_ptrs = (ctypes.c_void_p * 4)(*[self.proj_v0[k].data_ptr() for k in M.MIX_MATS])

        self.params = self._np_to_torch(init_params_np)
        self.adam_m = {g: {k: torch.zeros_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
        self.adam_v = {g: {k: torch.zeros_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
        self.grads_buf = {g: {k: torch.empty_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
        self.ema_params = (
            {g: {k: torch.zeros_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
            if self.ema_decay > 0.0 else None
        )

        scales, n_elems = [], []
        for g, k in _PARAM_ORDER:
            if g == "theta" and k in M.TOK_LEAVES:
                scales.append(float(c["tok_lr_scale"]))
            elif g == "theta" and k in M.CHAN_LEAVES:
                scales.append(float(c["chan_lr_scale"]))
            else:
                scales.append(1.0)
            n_elems.append(int(self.params[g][k].numel()))
        self._lr_scales_c = (ctypes.c_float * 15)(*scales)
        self._n_elems_c = (ctypes.c_int * 15)(*n_elems)
        self._p_ptrs = (ctypes.c_void_p * 15)(*[self.params[g][k].data_ptr() for g, k in _PARAM_ORDER])
        self._g_ptrs = (ctypes.c_void_p * 15)(*[self.grads_buf[g][k].data_ptr() for g, k in _PARAM_ORDER])
        self._m_ptrs = (ctypes.c_void_p * 15)(*[self.adam_m[g][k].data_ptr() for g, k in _PARAM_ORDER])
        self._v_ptrs = (ctypes.c_void_p * 15)(*[self.adam_v[g][k].data_ptr() for g, k in _PARAM_ORDER])
        self._ema_ptrs = (
            (ctypes.c_void_p * 15)(*[self.ema_params[g][k].data_ptr() for g, k in _PARAM_ORDER])
            if self.ema_params is not None else None
        )
        self._d_gnorm_sq = torch.zeros((2,), dtype=torch.float32, device=self.device)
        self._d_logs = torch.zeros((3,), dtype=torch.float32, device=self.device)

        self._alloc_workspaces(int(c["bs"]))

    def _np_to_torch(self, p_np):
        return {
            g: {k: torch.tensor(np.asarray(p_np[g][k]), dtype=torch.float32, device=self.device).contiguous()
                for k in p_np[g]}
            for g in ("theta", "psi")
        }

    def _torch_to_np(self, p_t):
        return {
            g: {k: p_t[g][k].detach().cpu().numpy().astype(np.float32, copy=False) for k in p_t[g]}
            for g in ("theta", "psi")
        }

    def _alloc_workspaces(self, B: int):
        dev = self.device
        B2 = 2 * B
        self._ws_B = B

        # Prepared FP16 weights for nudged delta GEMMs
        self._Wt1_u_pad = torch.zeros((P_PAD, DT_PAD), dtype=torch.float16, device=dev)
        self._Wt2_u_pad = torch.zeros((DT_PAD, P_PAD), dtype=torch.float16, device=dev)
        self._Wc1_u     = torch.zeros((C_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._Wc2_u     = torch.zeros((DC_DIM, C_DIM), dtype=torch.float16, device=dev)

        # Embed scratch
        self._pos_emb     = torch.empty((P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ln_y        = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._y_wy        = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._x_inj_f32   = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._s0_bias_f32 = torch.empty((C_DIM,), dtype=torch.float32, device=dev)

        # Free phase exact FP32 Anderson scratch (zero-transpose!)
        self._F_f32     = torch.zeros((B, P_DIM, M_FREE, C_DIM), dtype=torch.float32, device=dev)
        self._G_f32     = torch.zeros((B, P_DIM, M_FREE, C_DIM), dtype=torch.float32, device=dev)
        self._gram      = torch.zeros((B, M_FREE, M_FREE), dtype=torch.float32, device=dev)
        self._a_board   = torch.zeros((B, M_FREE), dtype=torch.float32, device=dev)
        self._r_accum   = torch.zeros((B, M_FREE), dtype=torch.float32, device=dev)
        self._d_gn2     = torch.zeros((B,), dtype=torch.float32, device=dev)
        self._d_x2      = torch.zeros((B,), dtype=torch.float32, device=dev)
        self._x_act     = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._u_act     = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._f_act     = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._f_tmp     = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._x_inj_act = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._h_t_act   = torch.zeros((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._t_act     = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._h_c_act   = torch.zeros((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._active_idx   = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._active_tmp   = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._conv_flag    = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._keep_src_pos = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._done_dst     = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._done_src     = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._d_counts     = torch.zeros((2,), dtype=torch.int32, device=dev)
        self._s_final      = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)

        # z_free (B), carry y_carry/y_new (B)
        self._zf = (
            torch.zeros((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev),
            torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev),
            torch.zeros((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev),
            torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev),
        )
        self._y_carry = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._y_new   = torch.zeros((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._px_dev  = torch.zeros((B, P_DIM), dtype=torch.uint8, device=dev)
        self._py_dev  = torch.zeros((B, P_DIM), dtype=torch.uint8, device=dev)
        self._pos_perm_dev = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._solved_buf   = torch.zeros((B,), dtype=torch.int32, device=dev)
        self._rows_buf     = torch.zeros((B,), dtype=torch.int32, device=dev)

        # Full-B FP32 scratch
        self._full_t_pred = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._full_s_pred = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._full_tmp_u  = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._full_tmp_uT = torch.empty((B, C_DIM, P_DIM), dtype=torch.float32, device=dev)
        self._full_tmp_tT = torch.empty((B, C_DIM, P_DIM), dtype=torch.float32, device=dev)

        # Base Bn buffers (allocated up to B)
        self._pxr     = torch.empty((B, P_DIM), dtype=torch.uint8, device=dev)
        self._yr      = torch.empty((B, P_DIM), dtype=torch.uint8, device=dev)
        self._ycr     = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._xir     = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ht0     = torch.empty((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._t0      = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._hc0     = torch.empty((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._s0      = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._us0     = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ut0     = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._pre_ht0 = torch.empty((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._act_ht0 = torch.empty((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._r1_0    = torch.empty((B, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._r2_0    = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._pre_hc0 = torch.empty((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._act_hc0 = torch.empty((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._r3_0    = torch.empty((B, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._r4_0    = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._pre_z_ht0_pad = torch.empty((B, C_DIM, DT_PAD, 2), dtype=torch.float16, device=dev)
        self._pre_z_hc0     = torch.empty((B, P_DIM, DC_DIM, 2), dtype=torch.float16, device=dev)

        # Nudged 2*B state + FP16 scratch. Default: dh_t/dh_c only as FP16*128 (the *_h16
        # buffers below), dt/ds FP32, momentums BF16. REC_FAST_FP32_MASTER=1: FP32 master
        # dh_t/dh_c (x128, padded like the FP16 copies) and FP32 momentums.
        self._dh_t  = torch.zeros((B2, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._dt    = torch.zeros((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._dh_c  = torch.zeros((B2, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._ds    = torch.zeros((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        mo_dt = torch.float32 if self.fp32_master else torch.bfloat16
        self._mo_ht = torch.zeros((B2, C_DIM, DT_PAD), dtype=mo_dt, device=dev)
        self._mo_t  = torch.zeros((B2, P_DIM, C_DIM), dtype=mo_dt, device=dev)
        self._mo_hc = torch.zeros((B2, P_DIM, DC_DIM), dtype=mo_dt, device=dev)
        self._mo_s  = torch.zeros((B2, P_DIM, C_DIM), dtype=mo_dt, device=dev)
        self._dhm_ht = (torch.zeros((B2, C_DIM, DT_PAD), dtype=torch.float32, device=dev)
                        if self.fp32_master else None)
        self._dhm_hc = (torch.zeros((B2, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
                        if self.fp32_master else None)

        self._du_s_T_h16       = torch.zeros((B2, C_DIM, P_PAD), dtype=torch.float16, device=dev)
        self._dh_t_pad_h16     = torch.zeros((B2, C_DIM, DT_PAD), dtype=torch.float16, device=dev)
        self._du_t_h16         = torch.zeros((B2, P_DIM, C_DIM), dtype=torch.float16, device=dev)
        self._dh_c_h16         = torch.zeros((B2, P_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._dpre_ht_pad_h16  = torch.empty((B2, C_DIM, DT_PAD), dtype=torch.float16, device=dev)
        self._dt_hat_T_pad_h16 = torch.empty((B2, C_DIM, P_PAD), dtype=torch.float16, device=dev)
        self._dpre_hc_h16      = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._ds_hat_h16       = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float16, device=dev)
        self._r1_h16           = torch.empty((B2, C_DIM, DT_PAD), dtype=torch.float16, device=dev)
        self._r1_act_pad_h16   = torch.empty((B2, C_DIM, DT_PAD), dtype=torch.float16, device=dev)
        self._r2_h16           = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float16, device=dev)
        self._r2_T_pad_h16     = torch.empty((B2, C_DIM, P_PAD), dtype=torch.float16, device=dev)
        self._r3_h16           = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._r3_act_h16       = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._r4_h16           = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float16, device=dev)
        self._bwd_ht_pad_h16   = torch.empty((B2, C_DIM, DT_PAD), dtype=torch.float16, device=dev)
        self._bwd_hc_h16       = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float16, device=dev)
        self._d_us_T_pad_h16   = torch.empty((B2, C_DIM, P_PAD), dtype=torch.float16, device=dev)
        self._d_ut_h16         = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float16, device=dev)

        # Contrastive FP32 scratch (2*B)
        self._ep_us_pm_T  = torch.empty((B2, C_DIM, P_DIM), dtype=torch.float32, device=dev)
        self._ep_dus_pm_T = torch.empty((B2, C_DIM, P_DIM), dtype=torch.float32, device=dev)
        self._ep_ut_pm    = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ep_dut_pm   = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ep_dpre_ht  = torch.empty((B2, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._ep_ht_pm    = torch.empty((B2, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._ep_e1_s     = torch.empty((B2, C_DIM, DT_DIM), dtype=torch.float32, device=dev)
        self._ep_dt_hat_T = torch.empty((B2, C_DIM, P_DIM), dtype=torch.float32, device=dev)
        self._ep_r2_s_T   = torch.empty((B2, C_DIM, P_DIM), dtype=torch.float32, device=dev)
        self._ep_dpre_hc  = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._ep_hc_pm    = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._ep_e3_s     = torch.empty((B2, P_DIM, DC_DIM), dtype=torch.float32, device=dev)
        self._ep_ds_hat   = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ep_r4_s     = torch.empty((B2, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ep_r4_diff  = torch.empty((B, P_DIM, C_DIM), dtype=torch.float32, device=dev)
        self._ep_r4_p_sum = torch.empty((P_DIM, C_DIM), dtype=torch.float32, device=dev)

    def _run_stage_grads(self, params, grads_out, px_u8, py_u8, y_carry, s_warm, *,
                         cold: bool, prune_k: int, pos_perm_i32=None, use_graph: bool = True):
        B = int(px_u8.shape[0])
        if B > self._ws_B:
            self._alloc_workspaces(B)
        th, ps = params["theta"], params["psi"]
        g_th, g_ps = grads_out["theta"], grads_out["psi"]
        s_ptr = ctypes.c_void_p(self.stream.cuda_stream)

        with torch.cuda.stream(self.stream):
            self.lib.rec_prep_weights_and_embed(
                ctypes.c_int(B), ctypes.c_float(self.norm_eps),
                _ptr(th["Ws"]), _ptr(th["bs"]),
                _ptr(th["Wt1"]), _ptr(th["Wt2"]), _ptr(th["Wc1"]), _ptr(th["Wc2"]),
                _ptr(th["Wy"]),
                _ptr(self.pos_oh), _ptr(px_u8), _ptr(y_carry),
                _ptr(self._Wt1_u_pad), _ptr(self._Wt2_u_pad), _ptr(self._Wc1_u), _ptr(self._Wc2_u),
                _ptr(self._pos_emb), _ptr(self._ln_y), _ptr(self._y_wy),
                _ptr(self._x_inj_f32),
                s_ptr,
            )

            if cold:
                hc0 = F.gelu(th["bc1"] * self.act_temp, approximate="tanh") * self.inv_temp
                self._s0_bias_f32.copy_(hc0 @ th["Wc2"] + th["bc2"])

            T_max = self.T_free if cold else self.T_free_warm
            self.lib.rec_free_phase(
                ctypes.c_int(B), ctypes.c_int(T_max), ctypes.c_int(1 if cold else 0), ctypes.c_int(self.n_polish),
                ctypes.c_float(self.norm_eps), ctypes.c_float(self.act_temp),
                ctypes.c_float(self.inv_temp), ctypes.c_float(1e-2), ctypes.c_float(self.aa_beta),
                ctypes.c_float(self.skip_tol), ctypes.c_int(self.check_every),
                _ptr(th["Wt1"]), _ptr(th["bt1"]), _ptr(th["Wt2"]), _ptr(th["bt2"]),
                _ptr(th["Wc1"]), _ptr(th["bc1"]), _ptr(th["Wc2"]), _ptr(th["bc2"]),
                _ptr(self._x_inj_f32), _ptr(self._s0_bias_f32),
                _ptr(s_warm),
                _ptr(self._F_f32), _ptr(self._G_f32),
                _ptr(self._gram), _ptr(self._a_board), _ptr(self._r_accum),
                _ptr(self._d_gn2), _ptr(self._d_x2),
                _ptr(self._x_act), _ptr(self._u_act), _ptr(self._f_act), _ptr(self._f_tmp), _ptr(self._x_inj_act),
                _ptr(self._h_t_act), _ptr(self._t_act), _ptr(self._h_c_act),
                _ptr(self._active_idx), _ptr(self._active_tmp), _ptr(self._conv_flag), _ptr(self._keep_src_pos),
                _ptr(self._done_dst), _ptr(self._done_src), _ptr(self._d_counts),
                _ptr(self._s_final),
                _ptr(self._zf[0]), _ptr(self._zf[1]), _ptr(self._zf[2]), _ptr(self._zf[3]),
                _ptr(self._full_tmp_u), _ptr(self._full_tmp_uT), _ptr(self._full_tmp_tT),
                s_ptr,
            )

            has_prune = (0 < prune_k < B)
            Bn = int(prune_k) if has_prune else B
            if has_prune:
                n_keep = int(round(float(self.cfg["prune_keep"]) * prune_k))
                self.lib.rec_prune_select(
                    ctypes.c_int(B), ctypes.c_int(prune_k), ctypes.c_int(n_keep),
                    _ptr(y_carry), _ptr(py_u8),
                    _ptr(ps["g_head"]), _ptr(ps["b_head"]), _ptr(ps["V"]), _ptr(ps["c"]),
                    _ptr(pos_perm_i32), _ptr(self._solved_buf), _ptr(self._rows_buf),
                    s_ptr,
                )

            self.lib.rec_nudged_and_grads(
                ctypes.c_int(B), ctypes.c_int(Bn), ctypes.c_int(1 if has_prune else 0),
                ctypes.c_int(self.T_nudg), ctypes.c_int(1 if (use_graph and self.use_graph) else 0),
                ctypes.c_float(self.beta), ctypes.c_float(self.lr_h), ctypes.c_float(self.mom),
                ctypes.c_float(self.norm_eps), ctypes.c_float(self.act_temp), ctypes.c_float(self.inv_temp),
                ctypes.c_float(self.var_pen), ctypes.c_float(self.var_target), ctypes.c_float(self.y_rate),
                _ptr(th["Ws"]), _ptr(th["bs"]),
                _ptr(th["Wt1"]), _ptr(th["bt1"]), _ptr(th["Wt2"]), _ptr(th["bt2"]),
                _ptr(th["Wc1"]), _ptr(th["bc1"]), _ptr(th["Wc2"]), _ptr(th["bc2"]),
                _ptr(th["Wy"]),
                _ptr(ps["g_head"]), _ptr(ps["b_head"]), _ptr(ps["V"]), _ptr(ps["c"]),
                _ptr(self._Wt1_u_pad), _ptr(self._Wt2_u_pad), _ptr(self._Wc1_u), _ptr(self._Wc2_u),
                _ptr(self.pos_oh),
                _ptr(px_u8), _ptr(py_u8), _ptr(y_carry), _ptr(self._x_inj_f32),
                _ptr(self._zf[0]), _ptr(self._zf[1]), _ptr(self._zf[2]), _ptr(self._zf[3]),
                _ptr(self._rows_buf) if has_prune else ctypes.c_void_p(0),
                _ptr(self._full_t_pred), _ptr(self._full_s_pred),
                _ptr(self._full_tmp_u), _ptr(self._full_tmp_uT), _ptr(self._full_tmp_tT),
                _ptr(self._pxr), _ptr(self._yr), _ptr(self._ycr), _ptr(self._xir),
                _ptr(self._ht0), _ptr(self._t0), _ptr(self._hc0), _ptr(self._s0),
                _ptr(self._us0), _ptr(self._ut0),
                _ptr(self._pre_ht0), _ptr(self._act_ht0), _ptr(self._r1_0),
                _ptr(self._r2_0),
                _ptr(self._pre_hc0), _ptr(self._act_hc0), _ptr(self._r3_0),
                _ptr(self._r4_0),
                _ptr(self._pre_z_ht0_pad), _ptr(self._pre_z_hc0),
                _ptr(self._dh_t), _ptr(self._dt), _ptr(self._dh_c), _ptr(self._ds),
                _ptr(self._mo_ht), _ptr(self._mo_t), _ptr(self._mo_hc), _ptr(self._mo_s),
                _ptr(self._dhm_ht), _ptr(self._dhm_hc),
                _ptr(self._du_s_T_h16), _ptr(self._dh_t_pad_h16), _ptr(self._du_t_h16), _ptr(self._dh_c_h16),
                _ptr(self._dpre_ht_pad_h16), _ptr(self._dt_hat_T_pad_h16), _ptr(self._dpre_hc_h16), _ptr(self._ds_hat_h16),
                _ptr(self._r1_h16), _ptr(self._r1_act_pad_h16), _ptr(self._r2_h16), _ptr(self._r2_T_pad_h16),
                _ptr(self._r3_h16), _ptr(self._r3_act_h16), _ptr(self._r4_h16),
                _ptr(self._bwd_ht_pad_h16), _ptr(self._bwd_hc_h16), _ptr(self._d_us_T_pad_h16), _ptr(self._d_ut_h16),
                _ptr(self._ep_us_pm_T), _ptr(self._ep_dus_pm_T), _ptr(self._ep_ut_pm), _ptr(self._ep_dut_pm),
                _ptr(self._ep_dpre_ht), _ptr(self._ep_ht_pm), _ptr(self._ep_e1_s),
                _ptr(self._ep_dt_hat_T), _ptr(self._ep_r2_s_T),
                _ptr(self._ep_dpre_hc), _ptr(self._ep_hc_pm), _ptr(self._ep_e3_s),
                _ptr(self._ep_ds_hat), _ptr(self._ep_r4_s), _ptr(self._ep_r4_diff), _ptr(self._ep_r4_p_sum),
                _ptr(self._y_new),
                _ptr(g_th["Ws"]), _ptr(g_th["bs"]), _ptr(g_th["Wt1"]), _ptr(g_th["bt1"]),
                _ptr(g_th["Wt2"]), _ptr(g_th["bt2"]), _ptr(g_th["Wc1"]), _ptr(g_th["bc1"]),
                _ptr(g_th["Wc2"]), _ptr(g_th["bc2"]), _ptr(g_th["Wy"]),
                _ptr(g_ps["g_head"]), _ptr(g_ps["b_head"]), _ptr(g_ps["V"]), _ptr(g_ps["c"]),
                _ptr(self._d_logs),
                s_ptr,
            )
        return Bn

    def _optimizer_step(self, step_idx: int, *, params=None, m_st=None, v_st=None,
                        grads=None, ema_ptrs=None, inplace: bool = True):
        if params is None:
            p_arr = self._p_ptrs
            g_arr = self._g_ptrs
            m_arr = self._m_ptrs
            v_arr = self._v_ptrs
            o_arr = self._p_ptrs
            e_arr = self._ema_ptrs if inplace else None
            out_p = self.params
        else:
            out_p = params if inplace else {
                g: {k: torch.empty_like(v) for k, v in sub.items()} for g, sub in params.items()
            }
            p_arr = (ctypes.c_void_p * 15)(*[params[g][k].data_ptr() for g, k in _PARAM_ORDER])
            g_arr = (ctypes.c_void_p * 15)(*[grads[g][k].data_ptr() for g, k in _PARAM_ORDER])
            m_arr = (ctypes.c_void_p * 15)(*[m_st[g][k].data_ptr() for g, k in _PARAM_ORDER])
            v_arr = (ctypes.c_void_p * 15)(*[v_st[g][k].data_ptr() for g, k in _PARAM_ORDER])
            o_arr = (ctypes.c_void_p * 15)(*[out_p[g][k].data_ptr() for g, k in _PARAM_ORDER])
            e_arr = ema_ptrs

        b1, b2, eps = 0.9, 0.999, 1e-8
        c_next = step_idx + 1
        inv_bc1 = 1.0 / (1.0 - (b1 ** c_next))
        inv_bc2 = 1.0 / (1.0 - (b2 ** c_next))
        lr = _lr_at(step_idx, self.lr_peak, self.lr_min, self.warmup_steps, self.total_steps)
        s_ptr = ctypes.c_void_p(self.stream.cuda_stream)

        with torch.cuda.stream(self.stream):
            self.lib.rec_adam_proj_ema(
                p_arr, g_arr, m_arr, v_arr, o_arr,
                e_arr if e_arr is not None else ctypes.c_void_p(0),
                self._lr_scales_c, self._n_elems_c, self._proj_v0_ptrs,
                _ptr(self._d_gnorm_sq),
                ctypes.c_float(1.0), ctypes.c_float(self.wd),
                ctypes.c_float(b1), ctypes.c_float(b2), ctypes.c_float(eps),
                ctypes.c_float(lr), ctypes.c_float(inv_bc1), ctypes.c_float(inv_bc2),
                ctypes.c_float(self.cap), ctypes.c_float(self.ema_decay),
                ctypes.c_int(1 if inplace else 0),
                s_ptr,
            )
        return out_p

    @torch.no_grad()
    def warmup(self):
        B = int(self.cfg["bs"])
        s_ptr = ctypes.c_void_p(self.stream.cuda_stream)
        th = self.params["theta"]
        with torch.cuda.stream(self.stream):
            self._px_dev.zero_()
            self._py_dev.zero_()
            self._y_carry.zero_()
            self.lib.rec_prep_weights_and_embed(
                ctypes.c_int(B), ctypes.c_float(self.norm_eps),
                _ptr(th["Ws"]), _ptr(th["bs"]),
                _ptr(th["Wt1"]), _ptr(th["Wt2"]), _ptr(th["Wc1"]), _ptr(th["Wc2"]),
                _ptr(th["Wy"]),
                _ptr(self.pos_oh), _ptr(self._px_dev), _ptr(self._y_carry),
                _ptr(self._Wt1_u_pad), _ptr(self._Wt2_u_pad), _ptr(self._Wc1_u), _ptr(self._Wc2_u),
                _ptr(self._pos_emb), _ptr(self._ln_y), _ptr(self._y_wy),
                _ptr(self._x_inj_f32),
                s_ptr,
            )
            self.lib.rec_autotune_gemms(
                ctypes.c_int(B),
                _ptr(th["Wt1"]), _ptr(th["Wt2"]), _ptr(th["Wc1"]), _ptr(th["Wc2"]),
                _ptr(self._Wt1_u_pad), _ptr(self._Wt2_u_pad), _ptr(self._Wc1_u), _ptr(self._Wc2_u),
                _ptr(self._u_act), _ptr(self._h_t_act), _ptr(self._t_act), _ptr(self._h_c_act),
                _ptr(self._du_s_T_h16), _ptr(self._dpre_ht_pad_h16), _ptr(self._du_t_h16), _ptr(self._dpre_hc_h16),
                s_ptr,
            )
            # Capture CUDA graphs on self.params (without mutating self.params)
            self._pos_perm_dev.copy_(torch.arange(B, dtype=torch.int32, device=self.device))
            self._run_stage_grads(self.params, self.grads_buf, self._px_dev, self._py_dev,
                                  self._y_carry, self._zf[3], cold=True, prune_k=0, use_graph=True)
            sched = P.parse_prune_sched(self.cfg["prune_sched"])
            for k in sorted(set(sched)):
                if 0 < k < B:
                    self._run_stage_grads(self.params, self.grads_buf, self._px_dev, self._py_dev,
                                          self._y_carry, self._zf[3], cold=False, prune_k=k,
                                          pos_perm_i32=self._pos_perm_dev, use_graph=True)
        self.stream.synchronize()

    @torch.no_grad()
    def single_step_debug(self, params_np, px_np, py_np, y_carry_np, z_warm_np, *,
                          cold: bool, prune_k: int, pos_perm_np=None, step_idx: int = 0):
        B = int(px_np.shape[0])
        if B > self._ws_B:
            self._alloc_workspaces(B)
        # Copy into fixed self.params buffers temporarily so CUDA Graph path is exercised identically
        saved = self._torch_to_np(self.params)
        for g in ("theta", "psi"):
            for k in self.params[g]:
                self.params[g][k].copy_(torch.tensor(np.asarray(params_np[g][k]), dtype=torch.float32, device=self.device))
        self._px_dev[:B].copy_(torch.tensor(np.asarray(px_np, dtype=np.uint8), device=self.device))
        self._py_dev[:B].copy_(torch.tensor(np.asarray(py_np, dtype=np.uint8), device=self.device))
        self._y_carry[:B].copy_(torch.tensor(np.asarray(y_carry_np, dtype=np.float32), device=self.device))
        s_warm = torch.tensor(np.asarray(z_warm_np[-1], dtype=np.float32), device=self.device).contiguous()
        pos_t = None
        if pos_perm_np is not None:
            self._pos_perm_dev[:B].copy_(torch.tensor(np.asarray(pos_perm_np, dtype=np.int32), device=self.device))
            pos_t = self._pos_perm_dev[:B]

        Bn = self._run_stage_grads(
            self.params, self.grads_buf, self._px_dev[:B], self._py_dev[:B],
            self._y_carry[:B], s_warm, cold=cold, prune_k=prune_k, pos_perm_i32=pos_t, use_graph=True)
        m_st = {g: {k: torch.zeros_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
        v_st = {g: {k: torch.zeros_like(v) for k, v in sub.items()} for g, sub in self.params.items()}
        nxt = self._optimizer_step(step_idx, params=self.params, m_st=m_st, v_st=v_st,
                                   grads=self.grads_buf, inplace=False)
        self.stream.synchronize()

        logs_cpu = self._d_logs.cpu().numpy()
        gnorm_cpu = self._d_gnorm_sq.cpu().numpy()
        out = {
            "z_free": tuple(a[:B].detach().cpu().numpy().astype(np.float32, copy=False) for a in self._zf),
            "theta_grad": {k: v.detach().cpu().numpy().astype(np.float32, copy=False) for k, v in self.grads_buf["theta"].items()},
            "psi_grad": {k: v.detach().cpu().numpy().astype(np.float32, copy=False) for k, v in self.grads_buf["psi"].items()},
            "next_params": self._torch_to_np(nxt),
            "y_new": self._y_new[:B].detach().cpu().numpy().astype(np.float32, copy=False),
            "logs": {
                "e_free": float(0.5 * logs_cpu[0] / B),
                "loss": float(logs_cpu[1]),
                "dy": float(logs_cpu[2]),
                "prune_rows": float(Bn),
                "gnorm_theta": float(math.sqrt(max(float(gnorm_cpu[1]), 0.0))),
            },
        }
        # Restore self.params
        for g in ("theta", "psi"):
            for k in self.params[g]:
                self.params[g][k].copy_(torch.tensor(saved[g][k], dtype=torch.float32, device=self.device))
        return out

    @torch.no_grad()
    def eval_params_jax(self):
        if self.ema_params is not None and self.ema_steps > 0:
            bias = 1.0 - (self.ema_decay ** self.ema_steps)
            eval_t = {g: {k: (v / bias).contiguous() for k, v in sub.items()} for g, sub in self.ema_params.items()}
            th = eval_t["theta"]
            s_ptr = ctypes.c_void_p(self.stream.cuda_stream)
            with torch.cuda.stream(self.stream):
                self.lib.rec_project_spectral_only(
                    _ptr(th["Wt1"]), _ptr(th["Wt2"]), _ptr(th["Wc1"]), _ptr(th["Wc2"]),
                    _ptr(self.proj_v0["Wt1"]), _ptr(self.proj_v0["Wt2"]),
                    _ptr(self.proj_v0["Wc1"]), _ptr(self.proj_v0["Wc2"]),
                    ctypes.c_float(self.cap), s_ptr,
                )
            self.stream.synchronize()
            p_np = self._torch_to_np(eval_t)
        else:
            self.stream.synchronize()
            p_np = self._torch_to_np(self.params)
        return jax.tree_util.tree_map(jnp.asarray, p_np)


@torch.no_grad()
def train(cfg, train_puzzles, train_solutions, valid_puzzles, valid_solutions, *,
          outdir, tag, augment_fn=None, log=print):
    """Drop-in fast CUDA equivalent of recursive.pipeline.train."""
    c = P.merge_cfg(cfg)
    P.set_matmul_precision(c)
    os.makedirs(outdir, exist_ok=True)
    log(f"[{tag}] {json.dumps(c)}")

    M.configure(c)

    PTR = jnp.asarray(train_puzzles)
    STR = jnp.asarray(train_solutions)
    n_valid = int(c["n_valid"])
    PVA = jnp.asarray(valid_puzzles)
    SVA = jnp.asarray(valid_solutions)
    if n_valid > 0:
        PVA, SVA = PVA[:n_valid], SVA[:n_valid]

    NTR = PTR.shape[0]
    BS = int(c["bs"])
    EP_N = min(NTR, int(c["ep_size"]) or NTR)

    params_init = M.init_params(jax.random.PRNGKey(int(c["seed"])), c)
    params_init = M.project_spectral(params_init, cap=c["cap"], n_iter=8)
    n_params = M.count_params(params_init)
    log(f"[{tag}] params total={n_params}")

    spe = EP_N // BS
    total_steps = int(round(c["epochs"] * spe * (c["n_sup_min"] + c["n_sup_max"]) / 2.0))
    init_np = jax.tree_util.tree_map(np.asarray, params_init)

    eng = RecursiveFastEngine(c, init_np, total_steps)
    t_w0 = time.perf_counter()
    eng.warmup()
    log(f"[{tag}] fast CUDA engine warmed up in {time.perf_counter() - t_w0:.1f}s "
        f"(fp32_master={int(eng.fp32_master)})")

    sched = P.parse_prune_sched(c["prune_sched"])
    rng_depth = np.random.default_rng(int(c["seed"]))
    key = jax.random.PRNGKey(int(c["seed"]) + 1)

    best_cell, best_board = 0.0, 0.0
    bank_board, bank_cell = -1.0, -1.0
    hist = []
    t_run0 = time.time()
    best_path = os.path.join(outdir, "best.pkl")
    last_path = os.path.join(outdir, "last.pkl")

    # Pre-allocate GPU log accumulator for 1 sync per epoch
    max_loops_ep = spe * int(c["n_sup_max"])
    ep_logs_gpu = torch.zeros((max_loops_ep, 5), dtype=torch.float32, device=eng.device)
    aug_jit = jax.jit(augment_fn) if augment_fn is not None else None

    for ep in range(int(c["epochs"])):
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, NTR)
        t0 = time.time()
        n_loops_ep = []
        log_idx = 0

        for i in range(spe):
            idx = perm[i * BS:(i + 1) * BS]
            if aug_jit is not None:
                key, ka = jax.random.split(key)
                px, sx = aug_jit(ka, PTR[idx], STR[idx])
            else:
                px, sx = PTR[idx], STR[idx]
            px_np = np.array(px, dtype=np.uint8, copy=True)
            py_np = np.array(sx - 1, dtype=np.uint8, copy=True)

            n_loops = P.draw_n_loops(c, rng_depth)
            n_loops_ep.append(n_loops)

            # Generate exact JAX prune permutations for this batch up front
            loop_meta = []
            for n in range(n_loops):
                key, ks = jax.random.split(key)
                prune_k = P.prune_rows_for_loop(sched, n, BS)
                if 0 < prune_k < BS:
                    _, ksel = jax.random.split(ks)
                    pos_np = np.array(jax.random.permutation(ksel, BS), dtype=np.int32, copy=True)
                else:
                    pos_np = None
                loop_meta.append((prune_k, pos_np))

            with torch.cuda.stream(eng.stream):
                eng._px_dev.copy_(torch.from_numpy(px_np), non_blocking=True)
                eng._py_dev.copy_(torch.from_numpy(py_np), non_blocking=True)
                eng._y_carry.zero_()

            for n, (prune_k, pos_np) in enumerate(loop_meta):
                if pos_np is not None:
                    with torch.cuda.stream(eng.stream):
                        eng._pos_perm_dev.copy_(torch.from_numpy(pos_np), non_blocking=True)
                    pos_t = eng._pos_perm_dev
                else:
                    pos_t = None

                Bn = eng._run_stage_grads(
                    eng.params, eng.grads_buf, eng._px_dev, eng._py_dev,
                    eng._y_carry, eng._zf[3], cold=(n == 0), prune_k=prune_k,
                    pos_perm_i32=pos_t, use_graph=True,
                )
                eng._optimizer_step(eng.step_count, inplace=True)
                eng.step_count += 1
                if eng.ema_params is not None:
                    eng.ema_steps += 1

                with torch.cuda.stream(eng.stream):
                    # Swap y_carry <- y_new
                    eng._y_carry, eng._y_new = eng._y_new, eng._y_carry
                    # Record logs on GPU (no host sync!)
                    ep_logs_gpu[log_idx, 0] = 0.5 * eng._d_logs[0] / float(BS)
                    ep_logs_gpu[log_idx, 1] = eng._d_logs[1]
                    ep_logs_gpu[log_idx, 2] = eng._d_logs[2]
                    ep_logs_gpu[log_idx, 3] = float(Bn)
                    ep_logs_gpu[log_idx, 4] = torch.sqrt(torch.clamp(eng._d_gnorm_sq[1], min=0.0))
                log_idx += 1

        eng.stream.synchronize()
        t_train = time.time() - t0
        logs_np = ep_logs_gpu[:log_idx].cpu().numpy()
        if not math.isfinite(float(logs_np[-1, 1])):
            log(f"[{tag}] ep{ep+1} NON-FINITE loss -> stop")
            break

        re_ = c["report_every"] or 1
        if (ep + 1) % re_ == 0 or ep == 0:
            eval_params = eng.eval_params_jax()
            cells, boards = P.eval_chain(eval_params, PVA, SVA, int(c["eval_stages"]), c, chunk=2000)
            cell, board = float(cells[-1]), float(boards[-1])
            row = dict(
                ep=ep + 1, cell=round(cell, 4), board=round(board, 4),
                stage_cell=[round(float(v), 4) for v in cells],
                stage_board=[round(float(v), 4) for v in boards],
                e_free=round(float(logs_np[:, 0].mean()), 4),
                loss=round(float(logs_np[:, 1].mean()), 4),
                dy_train=round(float(logs_np[:, 2].mean()), 4),
                gnorm=round(float(logs_np[:, 4].mean()), 4),
                prune_rows=round(float(logs_np[:, 3].mean()), 2),
                n_loops=round(float(np.mean(n_loops_ep)), 3),
                s_ep=round(t_train, 1), t_wall=round(time.time() - t_run0, 1),
            )
            banked = (board > bank_board) or (board == bank_board and cell > bank_cell)
            if banked or not hist:
                bank_board, bank_cell = board, cell
                P.save_checkpoint(best_path, eval_params, c, ep=ep + 1, cell=cell, board=board,
                                  stage_cell=row["stage_cell"], stage_board=row["stage_board"])
            best_cell, best_board = max(best_cell, cell), max(best_board, board)
            hist.append(row)
            log(f"[{tag}] {json.dumps(row)} best_board={best_board:.4f} ({time.time()-t0:.0f}s/ep)")
            try:
                import pickle
                d = {"params": eng._torch_to_np(eng.params), "cfg": c, "ep": ep + 1, "history": hist}
                if eng.ema_params is not None:
                    d["ema_params"] = eng._torch_to_np(eng.ema_params)
                    d["ema_steps"] = eng.ema_steps
                tmp = last_path + ".tmp"
                with open(tmp, "wb") as f:
                    pickle.dump(d, f)
                os.replace(tmp, last_path)
            except Exception as ex:  # noqa: BLE001
                log(f"[{tag}] WARNING: could not write last.pkl: {ex!r}")

    out = dict(tag=tag, cfg=c, best_cell=best_cell, best_board=best_board, hist=hist, n_params=n_params)
    with open(os.path.join(outdir, "log.json"), "w") as f:
        json.dump(out, f, indent=2)
    log(f"[{tag}] DONE best_cell={best_cell:.4f} best_board={best_board:.4f}")
    return best_path
