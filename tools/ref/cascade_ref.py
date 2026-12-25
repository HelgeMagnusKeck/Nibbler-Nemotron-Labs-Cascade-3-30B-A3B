"""Independent numpy reference of NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (architecture nemotron_h).

Reads the ModelOpt NVFP4 checkpoint read-only (BF16 dense weights, NVFP4 routed experts) through memory maps and
runs the model in float32 with unquantised activations (W4A16), for golden data and checks of the C++/CUDA engine.
Written from the official model code read as documentation; nothing in the checkpoint folder is imported or run.

    python -I tools/ref/cascade_ref.py selftest [--scan-scales]
    python -I tools/ref/cascade_ref.py run "some text"        (top-10 next tokens after a raw text)
"""

import json
import os
import struct
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEFAULT_MODEL_DIR = r"%USERPROFILE%\models\cascade3-nvfp4"
F32 = np.float32


def model_dir():
    return os.environ.get("CASCADE_MODEL_DIR", DEFAULT_MODEL_DIR)


# --------------------------------------------------------------------------------------------------------------
# Number formats
# --------------------------------------------------------------------------------------------------------------

def bf16_to_f32(u16):
    """BF16 bit patterns (uint16) to float32: the BF16 bits are the high half of the float32 bits, exact."""
    return (u16.astype(np.uint32) << 16).view(F32)


def _e4m3fn_table():
    # FP8 E4M3 "fn": bias 7, no infinities, S.1111.111 is NaN; exponent 0 is subnormal (m/8 * 2^-6).
    t = np.zeros(256, F32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 15 and m == 7:
            v = np.nan
        elif e == 0:
            v = m / 8.0 * 2.0 ** -6
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[b] = sign * v
    return t


def _e2m1_table():
    # FP4 E2M1: bias 1, codes 0..7 = 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
    t = np.zeros(16, F32)
    for c in range(16):
        sign = -1.0 if c & 8 else 1.0
        e, m = (c >> 1) & 3, c & 1
        v = m * 0.5 if e == 0 else (1.0 + m / 2.0) * 2.0 ** (e - 1)
        t[c] = sign * v
    return t


E4M3 = _e4m3fn_table()
E2M1 = _e2m1_table()
# One byte holds two E2M1 codes: the low nibble is the even column, the high nibble the odd column.
_B = np.arange(256)
E2M1_PAIR = np.stack([E2M1[_B & 15], E2M1[_B >> 4]], axis=1).astype(F32)  # (256, 2)


def dequant_nvfp4(packed, scale_e4m3, scale2, low_nibble_first=True):
    """ModelOpt NVFP4 matrix to float32.

    packed: uint8 [rows, K/2]; scale_e4m3: uint8 bit patterns [rows, K/16] (block j = columns 16j..16j+15);
    scale2: the float32 per-matrix `weight_scale_2`.  w = e2m1 * (e4m3 * scale2): the block scale is rounded to
    float32 once, then each code is multiplied by it (exact for codes 0, 0.5, 1, 2, 4; one rounding for 1.5, 3, 6).
    """
    rows, half = packed.shape
    k = 2 * half
    table = E2M1_PAIR if low_nibble_first else E2M1_PAIR[:, ::-1]
    vals = table[packed].reshape(rows, k // 16, 16)
    block = E4M3[scale_e4m3] * F32(scale2)
    return (vals * block[:, :, None]).reshape(rows, k)


# --------------------------------------------------------------------------------------------------------------
# Dense weight quantisation: what the engine does to the BF16 matrices at load (src/nh/quant.cpp), and the 8-bit
# and improved 4-bit alternatives of the sensitivity study (cascade_quant.py).  Each returns the dequantised
# float32 matrix; the forward pass then uses it in place of the BF16 weight.
# --------------------------------------------------------------------------------------------------------------

E4M3_POS = E4M3[:0x7F].copy()  # codes 0..126: the non-negative finite E4M3 values, increasing


def e4m3_code_rne(v):
    """Non-negative float32 values to E4M3 codes as quant.cpp's f32_to_e4m3: the nearest value, ties to the even
    code, v >= 448 saturates to 448 (code 0x7e), v <= 0 (or NaN) gives code 0."""
    v = np.asarray(v, F32)
    hi = np.minimum(np.searchsorted(E4M3_POS, v, side="left"), 0x7E)
    lo = np.maximum(hi - 1, 0)
    dl = v - E4M3_POS[lo]
    dh = E4M3_POS[hi] - v
    code = np.where(dl < dh, lo, np.where(dh < dl, hi, np.where(lo % 2 == 0, lo, hi)))
    code = np.where(v >= F32(448.0), 0x7E, code)
    return np.where(v > 0, code, 0).astype(np.uint8)


def e4m3_round(x):
    """Signed float32 to the nearest E4M3 value (ties to even, saturating at +-448), elementwise and fast.
    ml_dtypes' conversion after clipping; the selftest checks it against e4m3_code_rne, the engine's rule."""
    import ml_dtypes
    return np.clip(x, F32(-448.0), F32(448.0)).astype(ml_dtypes.float8_e4m3fn).astype(F32)


def e2m1_rne(x):
    """float32 to the nearest E2M1 value, ties to the even code, |x| > 6 saturating; as quant.cpp's f32_to_e2m1
    (midpoints 0.25, 1.25, 2.5, 5 round down, 0.75, 1.75, 3.5 round up)."""
    a = np.abs(x)
    c = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0))
    v = E2M1[c]
    return np.where(x < 0, -v, v)


def _nvfp4_blocks(b, sval, gs):
    """Blocks b [rows, k/16, 16] with block scale values sval [rows, k/16] and global scale gs, dequantised:
    codes = E2M1(w / (scale * gs)) (0 where the divisor is 0), value = (code * scale) * gs."""
    div = sval * gs
    with np.errstate(divide="ignore", invalid="ignore"):
        q = e2m1_rne(b / div[..., None])
    q = np.where(div[..., None] > 0, q, F32(0.0))
    return (q * sval[..., None]) * gs


MSE_FACTORS = tuple([1.0] + [round(0.80 + 0.025 * j, 3) for j in range(13) if abs(0.80 + 0.025 * j - 1.0) > 1e-9])
_QPOOL = []


def _by_rows(fn, w, rows=512):
    """fn applied to row chunks of w in threads (numpy releases the GIL in its loops); every scheme below is
    row-local once the matrix-wide numbers are known, so this changes no value."""
    if not _QPOOL:
        _QPOOL.append(ThreadPoolExecutor(os.cpu_count()))
    out = np.empty_like(w)

    def job(r0):
        out[r0:r0 + rows] = fn(w[r0:r0 + rows])

    list(_QPOOL[0].map(job, range(0, len(w), rows)))
    return out


def quant_nvfp4(w, factors=None):
    """quant.cpp quant_bf16_r8 dequantised.  gs = absmax / (6 * 448) over the whole (stacked) matrix; per row and
    block of 16: scale = E4M3(block amax / 6 / gs), codes = E2M1(w / (scale * gs)).

    factors: the improved variant: per block try the scales E4M3(block amax / 6 / gs * f) for each f and keep the
    one with the smallest squared error of the block (f = 1 first; a later f replaces it only when strictly better).
    """
    n, k = w.shape
    amax_all = F32(np.abs(w).max())
    gs = amax_all / F32(6.0 * 448.0) if amax_all > 0 else F32(1.0)

    def chunk(wc):
        b = wc.reshape(-1, k // 16, 16)
        target = np.abs(b).max(axis=-1) / F32(6.0) / gs
        if not factors:
            return _nvfp4_blocks(b, E4M3[e4m3_code_rne(target)], gs).reshape(-1, k)
        best = best_err = None
        for f in factors:
            q = _nvfp4_blocks(b, E4M3[e4m3_code_rne(target * F32(f))], gs)
            err = np.sum(np.square(q - b), axis=-1)
            if best is None:
                best, best_err = q, err
            else:
                better = err < best_err
                best = np.where(better[..., None], q, best)
                best_err = np.where(better, err, best_err)
        return best.reshape(-1, k)

    return _by_rows(chunk, w)


def quant_nvfp4_mse(w):
    return quant_nvfp4(w, factors=MSE_FACTORS)


def _fp8_row(w):
    amax = np.abs(w).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / F32(448.0), F32(1.0))
    return e4m3_round(w / s) * s


def quant_fp8_row(w):
    """FP8 E4M3 with one float32 scale per row: s = row absmax / 448, value = E4M3(w / s) * s."""
    return _by_rows(_fp8_row, w)


def _int8_row(w):
    amax = np.abs(w).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / F32(127.0), F32(1.0))
    return np.clip(np.rint(w / s), -127, 127) * s


def quant_int8_row(w):
    """Symmetric int8 with one float32 scale per row: s = row absmax / 127, value = clip(rint(w / s)) * s."""
    return _by_rows(_int8_row, w)


def _mxfp8(w):
    n, k = w.shape
    b = w.reshape(n, k // 32, 32)
    amax = np.abs(b).max(axis=-1)
    _, e = np.frexp(amax)  # amax = m 2^e, m in [0.5, 1): floor(log2 amax) = e - 1
    X = np.where(amax > 0, np.ldexp(F32(1.0), e - 9), F32(1.0)).astype(F32)[..., None]
    return (e4m3_round(b / X) * X).reshape(n, k)


def quant_mxfp8(w):
    """OCP MXFP8 (E4M3 elements, an E8M0 power-of-two scale per 32 inputs): X = 2^(floor(log2 amax) - 8),
    value = E4M3(w / X) * X, elements saturating at 448."""
    return _by_rows(_mxfp8, w)


def quant_copy(w):
    """Diagnostic: the weights unchanged, through the quantised path (its KL must be 0)."""
    return w.copy()


def quant_noise(w, rel=2.0 ** -10):
    """Diagnostic: w * (1 + rel * N(0, 1)), a perturbation far below any 8-bit format's (relative RMS error
    ~0.1 %), seeded from the matrix itself so every run draws the same noise: a floor for how much any small
    change to the weights moves the output."""
    seed = (int(abs(float(w.ravel()[:4096].astype(np.float64).sum())) * 1e6) ^ (w.shape[0] * 7919 + w.shape[1]))
    rng = np.random.default_rng(seed % 2 ** 32)
    return w * (F32(1.0) + F32(rel) * rng.standard_normal(w.shape, dtype=F32))


DENSE_SCHEMES = {"nvfp4": quant_nvfp4, "nvfp4_mse": quant_nvfp4_mse, "fp8_row": quant_fp8_row,
                 "int8_row": quant_int8_row, "mxfp8": quant_mxfp8, "copy": quant_copy, "noise": quant_noise}

# The BF16 matrices the engine quantises, by class; a class with several tensors is quantised as one row stack.
DENSE_CLASSES = {
    "in_proj": lambda i: [f"backbone.layers.{i}.mixer.in_proj.weight"],
    "out_proj": lambda i: [f"backbone.layers.{i}.mixer.out_proj.weight"],
    "qkv": lambda i: [f"backbone.layers.{i}.mixer.{p}_proj.weight" for p in "qkv"],
    "o_proj": lambda i: [f"backbone.layers.{i}.mixer.o_proj.weight"],
    "shared_up": lambda i: [f"backbone.layers.{i}.mixer.shared_experts.up_proj.weight"],
    "shared_down": lambda i: [f"backbone.layers.{i}.mixer.shared_experts.down_proj.weight"],
    "lm_head": lambda i: ["lm_head.weight"],
}
ALL_NVFP4 = {c: "nvfp4" for c in DENSE_CLASSES}


# --------------------------------------------------------------------------------------------------------------
# Checkpoint and configuration
# --------------------------------------------------------------------------------------------------------------

class Checkpoint:
    """All tensors of the safetensors shards of a folder, read through read-only memory maps."""

    def __init__(self, folder):
        self.folder = folder
        self.index = {}  # name -> (memmap, dtype, shape, begin, end)
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".safetensors"):
                continue
            path = os.path.join(folder, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            for name, v in header.items():
                if name == "__metadata__":
                    continue
                b, e = v["data_offsets"]
                self.index[name] = (mm, v["dtype"], tuple(v["shape"]), 8 + n + b, 8 + n + e)

    def has(self, name):
        return name in self.index

    def info(self, name):
        _, dt, shape, _, _ = self.index[name]
        return dt, shape

    def raw(self, name):
        """The stored bytes as uint8 (no copy), shaped [*shape, bytes per element]."""
        mm, dt, shape, b, e = self.index[name]
        return mm[b:e]

    def u8(self, name):
        """U8 and F8_E4M3 tensors as their uint8 bit patterns, in the stored shape."""
        dt, shape = self.info(name)
        assert dt in ("U8", "F8_E4M3"), (name, dt)
        return self.raw(name).reshape(shape)

    def f32(self, name):
        dt, shape = self.info(name)
        raw = self.raw(name)
        if dt == "BF16":
            return bf16_to_f32(raw.view(np.uint16)).reshape(shape)
        if dt == "F32":
            return np.array(raw.view(F32)).reshape(shape)
        raise ValueError(f"{name}: dtype {dt} is not a float format")


class Config:
    """The numbers of config.json that the forward pass uses."""

    def __init__(self, folder):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as fh:
            c = json.load(fh)
        self.raw = c
        self.hidden = c["hidden_size"]
        self.vocab = c["vocab_size"]
        self.n_layers = c["num_hidden_layers"]
        self.pattern = c["hybrid_override_pattern"]
        assert len(self.pattern) == self.n_layers
        self.eps = F32(c["layer_norm_epsilon"])
        assert not c.get("tie_word_embeddings", False)
        # Mamba-2
        self.m_heads = c["mamba_num_heads"]
        self.m_head_dim = c["mamba_head_dim"]
        self.m_inner = self.m_heads * self.m_head_dim
        self.m_groups = c["n_groups"]
        self.m_state = c["ssm_state_size"]
        self.conv_k = c["conv_kernel"]
        self.m_conv_dim = self.m_inner + 2 * self.m_groups * self.m_state
        self.m_norm_group = self.m_inner // self.m_groups  # MambaRMSNormGated group_size
        # time_step_limit is not in config.json: the code's default (0, inf) means no clamp of dt.
        lim = c.get("time_step_limit", c.get("mamba_dt_limit", [0.0, float("inf")]))
        self.dt_limit = (float(lim[0]), float(lim[1]))
        # attention
        self.a_heads = c["num_attention_heads"]
        self.a_kv_heads = c["num_key_value_heads"]
        self.a_head_dim = c["head_dim"]
        # MoE
        self.n_experts = c["n_routed_experts"]
        self.top_k = c["num_experts_per_tok"]
        self.moe_ff = c["moe_intermediate_size"]
        self.shared_ff = c["moe_shared_expert_intermediate_size"]
        self.routed_scale = float(c["routed_scaling_factor"])
        self.norm_topk = bool(c["norm_topk_prob"])
        assert c["n_group"] == 1 and c["topk_group"] == 1  # group-limited routing is then a no-op
        assert c["mlp_hidden_act"] == "relu2" and c["mamba_hidden_act"] == "silu"
        self.moe_layers = [i for i, k in enumerate(self.pattern) if k == "E"]
        self.mamba_layers = [i for i, k in enumerate(self.pattern) if k == "M"]
        self.attn_layers = [i for i, k in enumerate(self.pattern) if k == "*"]


# --------------------------------------------------------------------------------------------------------------
# Elementwise functions (float32 in, float32 out)
# --------------------------------------------------------------------------------------------------------------

def sigmoid(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(F32(0.0), x)


def rms_norm(x, w, eps):
    """x / sqrt(mean(x^2) + eps) * w over the last axis."""
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    return (x * (F32(1.0) / np.sqrt(var + eps))) * w


# --------------------------------------------------------------------------------------------------------------
# Mamba-2 selective scan: the exact recurrence and the chunked (SSD) form of the same sum
# --------------------------------------------------------------------------------------------------------------

def ssm_scan_sequential(x, dt, A, B, C, h):
    """h_t = exp(dt_t A) h_{t-1} + (dt_t B_t) x_t ;  y_t = h_t . C_t   (D x is added by the caller).

    x [T, H, P], dt [T, H], A [H], B/C [T, G, N], h [H, P, N] (not modified).  Head h reads group h // (H/G).
    Returns y [T, H, P] and the state after the last token.  This is also the decode form (T = 1).
    """
    T, H, P = x.shape
    rep = H // B.shape[1]
    Bh = np.repeat(B, rep, axis=1)  # [T, H, N]
    Ch = np.repeat(C, rep, axis=1)
    dA = np.exp(dt * A)  # [T, H]
    dB = dt[:, :, None] * Bh  # [T, H, N]
    h = h.copy()
    y = np.empty((T, H, P), F32)
    for t in range(T):
        h *= dA[t, :, None, None]
        h += x[t, :, :, None] * dB[t, :, None, :]
        y[t] = np.matmul(h, Ch[t, :, :, None])[..., 0]
    return y, h


def ssm_scan_chunked(x, dt, A, B, C, h, chunk=128):
    """The same scan computed chunk by chunk (state-space duality): within a chunk the outputs are a masked
    product with decays exp(cum_t - cum_s), the incoming state adds exp(cum_t) C_t h, and the state is carried
    from chunk to chunk.  Log-decay sums are float64; everything else float32."""
    T, H, P = x.shape
    G = B.shape[1]
    rep = H // G
    Bh = np.repeat(B, rep, axis=1)
    Ch = np.repeat(C, rep, axis=1)
    a = (dt * A).astype(np.float64)  # [T, H], log of the per-step decay
    xdt = x * dt[:, :, None]  # [T, H, P]
    h = h.copy()
    y = np.empty((T, H, P), F32)
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        L = e - s
        cum = np.cumsum(a[s:e], axis=0)  # [L, H]
        seg = cum[:, None, :] - cum[None, :, :]  # [t, u, H]
        tril = np.tril(np.ones((L, L), bool))[:, :, None]
        decay = np.where(tril, np.exp(np.minimum(seg, 0.0)), 0.0).astype(F32).transpose(2, 0, 1)  # [H, t, u]
        Cg = C[s:e].transpose(1, 0, 2)  # [G, L, N]
        Bg = B[s:e].transpose(1, 2, 0)  # [G, N, L]
        CB = np.repeat(np.matmul(Cg, Bg), rep, axis=0)  # [H, t, u]
        yc = np.matmul(CB * decay, xdt[s:e].transpose(1, 0, 2))  # [H, L, P]
        Cc = Ch[s:e].transpose(1, 0, 2)  # [H, L, N]
        yc += np.exp(cum).T.astype(F32)[:, :, None] * np.matmul(Cc, h.transpose(0, 2, 1))
        y[s:e] = yc.transpose(1, 0, 2)
        w_end = np.exp(cum[-1][None, :] - cum).astype(F32)  # [L, H]
        contrib = np.matmul((xdt[s:e] * w_end[:, :, None]).transpose(1, 2, 0), Bh[s:e].transpose(1, 0, 2))
        h = h * np.exp(cum[-1]).astype(F32)[:, None, None] + contrib
    return y, h


SCANS = {"seq": ssm_scan_sequential, "chunked": ssm_scan_chunked}


# --------------------------------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------------------------------

class State:
    """What a sequence carries between calls: per Mamba layer the last K-1 conv inputs (before the conv, oldest
    first) and the SSM state [heads, head_dim, state]; per attention layer the keys and values of every position."""

    def __init__(self, cfg):
        self.conv = {i: np.zeros((cfg.conv_k - 1, cfg.m_conv_dim), F32) for i in cfg.mamba_layers}
        self.ssm = {i: np.zeros((cfg.m_heads, cfg.m_head_dim, cfg.m_state), F32) for i in cfg.mamba_layers}
        self.k = {i: np.zeros((0, cfg.a_kv_heads, cfg.a_head_dim), F32) for i in cfg.attn_layers}
        self.v = {i: np.zeros((0, cfg.a_kv_heads, cfg.a_head_dim), F32) for i in cfg.attn_layers}
        self.pos = 0


class Model:
    """dense_quant: {class: scheme} (classes of DENSE_CLASSES, schemes of DENSE_SCHEMES) applied to every sequence
    that forward() is not given its own choice for; {} = the BF16 weights as stored (the golden definition).
    keep_quantised: keep the quantised copies after their layer (decoding); False frees them layer by layer."""

    def __init__(self, folder=None, expert_cache_gb=12.0, threads=None, dense_quant=None, keep_quantised=True):
        self.folder = folder or model_dir()
        self.cfg = Config(self.folder)
        self.ckpt = Checkpoint(self.folder)
        self._dense = {}
        self._experts = OrderedDict()  # (layer, expert) -> (up, down), least recently used first
        self._expert_budget = int(expert_cache_gb * 2**30)
        self._expert_bytes = 0
        self.pool = ThreadPoolExecutor(threads or os.cpu_count())
        self.times = {"M": 0.0, "*": 0.0, "E": 0.0, "dequant": 0.0, "head": 0.0, "quantise": 0.0}
        self.dequantised = 0
        self.low_nibble_first = True  # the selftest flips it to show that the other order breaks the model
        self.dense_quant = dict(dense_quant or {})
        self.keep_quantised = keep_quantised
        self._quantised = {}  # (layer, class, scheme) -> list of matrices (the stack split back into its tensors)
        self.qerr = {}  # (class, scheme) -> [sum of squared weight errors, sum of squared weights] over its layers

    # ---- weights ----
    def w(self, name):
        """A dense weight as float32, converted once and kept."""
        t = self._dense.get(name)
        if t is None:
            t = np.ascontiguousarray(self.ckpt.f32(name))
            self._dense[name] = t
        return t

    def dense(self, i, cls, q=None):
        """The matrices of a dense class in layer i (lm_head: i = -1) as the scheme q[cls] makes them (BF16 when q
        has no entry for the class).  Stacked classes (q/k/v) are quantised as one matrix and split back."""
        q = self.dense_quant if q is None else q
        names = DENSE_CLASSES[cls](i)
        scheme = q.get(cls, "bf16")
        if scheme == "bf16":
            return [self.w(n) for n in names]
        key = (i, cls, scheme)
        mats = self._quantised.get(key)
        if mats is None:
            t0 = time.perf_counter()
            parts = [self.w(n) for n in names]
            deq = DENSE_SCHEMES[scheme](np.concatenate(parts) if len(parts) > 1 else parts[0])
            mats = np.split(deq, np.cumsum([len(p) for p in parts])[:-1])
            self._quantised[key] = mats
            e = self.qerr.setdefault((cls, scheme), [0.0, 0.0])
            for p, d in zip(parts, mats):
                e[0] += float(np.square(d - p, dtype=np.float64).sum())
                e[1] += float(np.square(p, dtype=np.float64).sum())
            self.times["quantise"] += time.perf_counter() - t0
        return mats

    def drop_quantised(self, i):
        for key in [k for k in self._quantised if k[0] == i]:
            del self._quantised[key]

    def _dequant_expert(self, layer, e):
        out = []
        for proj in ("up_proj", "down_proj"):
            p = f"backbone.layers.{layer}.mixer.experts.{e}.{proj}."
            out.append(dequant_nvfp4(self.ckpt.u8(p + "weight"), self.ckpt.u8(p + "weight_scale"),
                                     self.ckpt.f32(p + "weight_scale_2"), self.low_nibble_first))
        return tuple(out)

    def experts(self, layer, ids):
        """{e: (up [ff, hidden], down [hidden, ff])} for the experts in ids, dequantised in parallel threads."""
        t0 = time.perf_counter()
        got = {}
        need = []
        for e in ids:
            key = (layer, int(e))
            if key in self._experts:
                self._experts.move_to_end(key)
                got[int(e)] = self._experts[key]
            else:
                need.append(int(e))
        for e, mats in zip(need, self.pool.map(lambda e: self._dequant_expert(layer, e), need)):
            got[e] = mats
            if self._expert_budget > 0:
                self._experts[(layer, e)] = mats
                self._expert_bytes += mats[0].nbytes + mats[1].nbytes
        while self._expert_bytes > self._expert_budget and self._experts:
            _, mats = self._experts.popitem(last=False)
            self._expert_bytes -= mats[0].nbytes + mats[1].nbytes
        self.dequantised += len(need)
        self.times["dequant"] += time.perf_counter() - t0
        return got

    # ---- the three mixers; each takes the normed hidden states u [T, hidden] of one sequence ----
    def mamba(self, i, u, st, scan="seq", q=None):
        c = self.cfg
        p = f"backbone.layers.{i}.mixer."
        T = u.shape[0]
        zxbcdt = u @ self.dense(i, "in_proj", q)[0].T  # [T, 4096 + 6144 + 64]
        z = zxbcdt[:, :c.m_inner]
        xBC = zxbcdt[:, c.m_inner:c.m_inner + c.m_conv_dim]
        dt = zxbcdt[:, c.m_inner + c.m_conv_dim:]
        # Causal depthwise conv over time (kernel 4, bias): output t sees inputs t-3..t, weight tap 3 = input t.
        cw = self.w(p + "conv1d.weight")[:, 0, :]  # [6144, 4]
        xpad = np.concatenate([st.conv[i], xBC])  # [3 + T, 6144]
        conv = np.repeat(self.w(p + "conv1d.bias")[None, :], T, axis=0)
        for k in range(c.conv_k):
            conv += xpad[k:k + T] * cw[:, k]
        st.conv[i] = np.ascontiguousarray(xpad[T:])
        xBC = silu(conv)
        x = xBC[:, :c.m_inner].reshape(T, c.m_heads, c.m_head_dim)
        gN = c.m_groups * c.m_state
        B = xBC[:, c.m_inner:c.m_inner + gN].reshape(T, c.m_groups, c.m_state)
        C = xBC[:, c.m_inner + gN:].reshape(T, c.m_groups, c.m_state)
        dt = softplus(dt + self.w(p + "dt_bias"))
        if c.dt_limit != (0.0, float("inf")):
            dt = np.clip(dt, F32(c.dt_limit[0]), F32(c.dt_limit[1]))
        A = -np.exp(self.w(p + "A_log"))
        y, st.ssm[i] = SCANS[scan](x, dt, A, B, C, st.ssm[i])
        y = (y + self.w(p + "D")[:, None] * x).reshape(T, c.m_inner)
        # Gated RMS norm, gate first (norm_before_gate=False), statistics per group of 512 channels.
        g = (y * silu(z)).reshape(T, c.m_inner // c.m_norm_group, c.m_norm_group)
        g = g * (F32(1.0) / np.sqrt(np.mean(np.square(g), axis=-1, keepdims=True) + c.eps))
        g = g.reshape(T, c.m_inner) * self.w(p + "norm.weight")
        return g @ self.dense(i, "out_proj", q)[0].T

    def attention(self, i, u, st, quant=None):
        c = self.cfg
        T = u.shape[0]
        D = c.a_head_dim
        wq, wk, wv = self.dense(i, "qkv", quant)
        q = (u @ wq.T).reshape(T, c.a_heads, D)
        k = (u @ wk.T).reshape(T, c.a_kv_heads, D)
        v = (u @ wv.T).reshape(T, c.a_kv_heads, D)
        st.k[i] = np.concatenate([st.k[i], k])
        st.v[i] = np.concatenate([st.v[i], v])
        K, V = st.k[i], st.v[i]
        S = K.shape[0]
        allowed = np.arange(S)[None, :] <= (S - T + np.arange(T))[:, None]  # [T, S], causal
        scale = float(1.0 / np.sqrt(D))
        rep = c.a_heads // c.a_kv_heads  # query head h reads key/value head h // rep
        out = np.empty((T, c.a_heads, D), F32)
        for g in range(c.a_kv_heads):
            qg = q[:, g * rep:(g + 1) * rep, :].transpose(1, 0, 2)  # [rep, T, D]
            s = np.matmul(qg, K[:, g, :].T) * scale  # [rep, T, S]
            s = np.where(allowed, s, F32(-np.inf))
            s -= s.max(axis=-1, keepdims=True)
            pr = np.exp(s)
            pr /= pr.sum(axis=-1, keepdims=True)
            out[:, g * rep:(g + 1) * rep, :] = np.matmul(pr, V[:, g, :]).transpose(1, 0, 2)
        return out.reshape(T, c.a_heads * D) @ self.dense(i, "o_proj", quant)[0].T

    def route(self, i, u):
        """Router: sigmoid scores, top-k by score + correction bias, weights = chosen scores normalised x 2.5.
        ids are ordered by descending score + bias (ties to the lower expert id)."""
        c = self.cfg
        p = f"backbone.layers.{i}.mixer.gate."
        scores = sigmoid(u @ self.w(p + "weight").T)  # [T, 128]
        choice = scores + self.w(p + "e_score_correction_bias")
        ids = np.argsort(-choice, axis=1, kind="stable")[:, :c.top_k]
        wts = np.take_along_axis(scores, ids, axis=1)
        if c.norm_topk:
            wts = wts / (wts.sum(axis=1, keepdims=True) + F32(1e-20))
        wts = wts * F32(c.routed_scale)
        return ids.astype(np.int32), wts.astype(F32)

    def moe(self, i, u, parts=None):
        """Routed experts (relu^2, no gate) weighted and summed in ascending expert id, plus the shared expert.
        parts: [(first row, end row, dense scheme)] when the rows come from sequences with different shared-expert
        weights; None = one part with the model's own choice."""
        ids, wts = self.route(i, u)
        out = np.zeros_like(u)
        used = np.unique(ids)
        mats = self.experts(i, used)
        for e in used:
            rows, slots = np.nonzero(ids == e)
            up, down = mats[int(e)]
            hdn = np.square(np.maximum(u[rows] @ up.T, F32(0.0)))
            out[rows] += (hdn @ down.T) * wts[rows, slots][:, None]
        for r0, r1, q in parts or [(0, len(u), None)]:
            hs = np.square(np.maximum(u[r0:r1] @ self.dense(i, "shared_up", q)[0].T, F32(0.0)))
            out[r0:r1] += hs @ self.dense(i, "shared_down", q)[0].T
        return out, ids, wts

    # ---- whole model ----
    def embed(self, ids):
        V, H = self.cfg.vocab, self.cfg.hidden
        table = self.ckpt.raw("backbone.embeddings.weight").view(np.uint16).reshape(V, H)
        return bf16_to_f32(table[np.asarray(ids)])

    def forward(self, seqs, states, hook=None, scan="seq", n_layers=None, quants=None):
        """Runs token sequences (each continuing its State) layer by layer through the stack.

        seqs: list of int arrays; states: list of State, updated in place.  MoE layers route the rows of all
        sequences together (a row's result does not depend on the others), so the experts are dequantised once
        for all.  quants: per sequence its {class: scheme} for the dense matrices (None = the model's
        dense_quant).  hook(i, kind, us, outs, xs, routing) sees each layer: mixer inputs (normed), mixer outputs,
        residual after the layer, and for MoE layers (ids, weights) per sequence.  Returns the residual stream after
        the last layer per sequence.
        """
        c = self.cfg
        qs = quants or [None] * len(seqs)
        xs = [self.embed(ids) for ids in seqs]
        for i in range(n_layers or c.n_layers):
            kind = c.pattern[i]
            t0 = time.perf_counter()
            nw = self.w(f"backbone.layers.{i}.norm.weight")
            us = [rms_norm(x, nw, c.eps) for x in xs]
            routing = None
            if kind == "M":
                outs = [self.mamba(i, u, st, scan, q) for u, st, q in zip(us, states, qs)]
            elif kind == "*":
                outs = [self.attention(i, u, st, q) for u, st, q in zip(us, states, qs)]
            elif kind == "E":
                ends = np.cumsum([len(u) for u in us])
                parts = [(int(e - len(u)), int(e), q) for u, e, q in zip(us, ends, qs)]
                out, ids, wts = self.moe(i, np.concatenate(us), parts)
                outs = np.split(out, ends[:-1])
                routing = (np.split(ids, ends[:-1]), np.split(wts, ends[:-1]))
            else:
                raise ValueError(kind)
            xs = [x + o for x, o in zip(xs, outs)]
            if not self.keep_quantised:
                self.drop_quantised(i)
            self.times[kind] += time.perf_counter() - t0
            if hook:
                hook(i, kind, us, outs, xs, routing)
        for ids, st in zip(seqs, states):
            st.pos += len(ids)
        return xs

    def final_norm(self, h):
        return rms_norm(h, self.w("backbone.norm_f.weight"), self.cfg.eps)

    def logits(self, h, q=None):
        t0 = time.perf_counter()
        out = self.final_norm(h) @ self.dense(-1, "lm_head", q)[0].T
        self.times["head"] += time.perf_counter() - t0
        return out


class TextTokenizer:
    """tokenizer.json through the `tokenizers` library (1.x: compile() first; 0.x: the Tokenizer itself).
    Never adds the post-processor's <s>: the chat template writes every special token itself."""

    def __init__(self, folder):
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self._t = t.compile() if hasattr(t, "compile") else t

    def encode(self, text):
        return np.array(self._t.encode(text, add_special_tokens=False).ids, np.int64)

    def decode(self, ids):
        return self._t.decode([int(i) for i in ids], skip_special_tokens=False)


def render_chat(folder, messages, tools=None, add_generation_prompt=True, enable_thinking=True):
    """The checkpoint's chat_template.jinja rendered as data in a sandboxed jinja2 environment set up the way
    transformers' apply_chat_template sets it up (trim_blocks, lstrip_blocks, loop controls, tojson)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    with open(os.path.join(folder, "chat_template.jinja"), encoding="utf-8") as fh:
        template = env.from_string(fh.read())
    kw = dict(messages=messages, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
              bos_token="<s>", eos_token="<|im_end|>")
    if tools:
        kw["tools"] = tools
    return template.render(**kw)


def top_k(logits, k):
    """Top-k ids and values per row, by descending logit, ties to the lower token id."""
    ids = np.argsort(-logits, axis=-1, kind="stable")[..., :k]
    return ids.astype(np.int32), np.take_along_axis(logits, ids, axis=-1)


# --------------------------------------------------------------------------------------------------------------
# Self test
# --------------------------------------------------------------------------------------------------------------

def _selftest(scan_scales):
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + what)
        ok &= bool(cond)

    # 1. Number formats.
    check(list(E2M1[:8]) == [0, 0.5, 1, 1.5, 2, 3, 4, 6] and list(E2M1[8:]) == [-0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
          "E2M1 code table")
    try:
        import ml_dtypes
        ref = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(F32)
        same = np.array_equal(ref, E4M3, equal_nan=True)
        check(same, "E4M3 table equals ml_dtypes.float8_e4m3fn for all 256 bit patterns")
        r2 = np.arange(16, dtype=np.uint8)
        try:
            ref4 = r2.view(ml_dtypes.float4_e2m1fn).astype(F32)
            check(np.array_equal(ref4, E2M1), "E2M1 table equals ml_dtypes.float4_e2m1fn")
        except (AttributeError, TypeError, ValueError):
            pass
    except ImportError:
        print("SKIP ml_dtypes not available")

    # 1b. Dense quantisation as src/nh/quant.cpp does it.
    rng = np.random.default_rng(7)
    mids = ((E4M3_POS[:-1].astype(np.float64) + E4M3_POS[1:]) / 2).astype(F32)  # exact ties, representable
    vals = np.concatenate([mids, E4M3_POS, rng.uniform(0, 470, 100000).astype(F32),
                           np.exp(rng.uniform(-14, 6.2, 100000)).astype(F32)])
    eng = E4M3[e4m3_code_rne(vals)]
    check(np.array_equal(e4m3_round(vals), eng) and np.array_equal(e4m3_round(-vals), -eng),
          f"fast E4M3 rounding == quant.cpp's f32_to_e4m3 rule on {len(vals)} values and their negatives "
          f"(all {len(mids)} midpoints included)")
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.25, -0.75, -5.0, 0.26, 4.99], F32)
    check(list(e2m1_rne(ties)) == [0, 1, 1, 2, 2, 4, 4, 6, 0, -1, -4, 0.5, 4],
          "E2M1 rounding: ties to the even code, saturation at 6")

    def f32_to_e2m1_scalar(v):  # quant.cpp's if-chain, transcribed
        a = abs(v)
        for lim, eq, c in ((0.25, 0, 0), (0.75, 2, 1), (1.25, 2, 2), (1.75, 4, 3), (2.5, 4, 4), (3.5, 6, 5),
                           (5.0, 6, 6)):
            if a < lim:
                return -E2M1[c] if v < 0 else E2M1[c]
            if a == lim:
                return -E2M1[eq] if v < 0 else E2M1[eq]
        return -E2M1[7] if v < 0 else E2M1[7]

    def quant_scalar(w):  # quant_bf16_r8 + r8_value, one value at a time in float32
        n, k = w.shape
        gmax = F32(0.0)
        for v in w.ravel():
            gmax = max(gmax, abs(v))
        gs = gmax / F32(6.0 * 448.0) if gmax > 0 else F32(1.0)
        out = np.zeros_like(w)
        for r in range(n):
            for b in range(k // 16):
                blk = w[r, 16 * b:16 * b + 16]
                amax = F32(0.0)
                for v in blk:
                    amax = max(amax, abs(v))
                sc = E4M3[int(e4m3_code_rne(np.array([amax / F32(6.0) / gs]))[0])]
                div = sc * gs
                for j in range(16):
                    code = f32_to_e2m1_scalar(blk[j] / div) if div > 0 else F32(0.0)
                    out[r, 16 * b + j] = F32(code) * sc * gs
        return out

    wt = (rng.standard_normal((1040, 32)) * 10.0 ** rng.uniform(-4, 1, (1040, 1))).astype(F32)  # 3 row chunks
    wt[3, 16:32] = 0.0
    wt[5, 7] = 900.0  # one outlier: most block scales of the matrix become subnormal or zero
    wt = bf16_to_f32((wt.view(np.uint32) >> 16).astype(np.uint16))
    qv = quant_nvfp4(wt)
    check(np.array_equal(qv, quant_scalar(wt)), "quant_nvfp4 == a scalar transcription of quant_bf16_r8 + "
          "r8_value (bit-exact, 1040 x 32 with a zero block and an outlier)")
    big = (rng.standard_normal((64, 256)) * 0.02).astype(F32)
    e_std = np.sum(np.square(quant_nvfp4(big) - big).reshape(64, 16, 16), axis=-1)
    e_mse = np.sum(np.square(quant_nvfp4_mse(big) - big).reshape(64, 16, 16), axis=-1)
    check(np.all(e_mse <= e_std) and e_mse.sum() < e_std.sum(),
          f"improved 4-bit never raises a block's squared error (total {e_mse.sum() / e_std.sum():.3f} of standard)")

    # 2. Chunked scan == sequential scan (random data, chunk boundaries inside, non-zero start state).
    rng = np.random.default_rng(1)
    T, H, P, G, N = 300, 64, 64, 8, 128
    x = rng.standard_normal((T, H, P)).astype(F32)
    dt = softplus(rng.standard_normal((T, H)).astype(F32) - 2)
    A = -np.exp(rng.uniform(-1, 2.5, H)).astype(F32)
    B = rng.standard_normal((T, G, N)).astype(F32) * F32(0.3)
    C = rng.standard_normal((T, G, N)).astype(F32) * F32(0.3)
    h0 = rng.standard_normal((H, P, N)).astype(F32)
    y1, s1 = ssm_scan_sequential(x, dt, A, B, C, h0)
    y2, s2 = ssm_scan_chunked(x, dt, A, B, C, h0, chunk=128)
    ey = np.abs(y1 - y2).max() / np.abs(y1).max()
    es = np.abs(s1 - s2).max() / np.abs(s1).max()
    check(ey < 1e-5 and es < 1e-5, f"chunked scan == sequential scan (rel. max diff y {ey:.2e}, state {es:.2e})")
    # One token at a time from the carried state == all tokens at once.
    y3 = np.empty_like(y1)
    s3 = h0
    for t in range(T):
        y3[t:t + 1], s3 = ssm_scan_sequential(x[t:t + 1], dt[t:t + 1], A, B[t:t + 1], C[t:t + 1], s3)
    check(np.array_equal(y1, y3) and np.array_equal(s1, s3), "token-by-token scan is bit-identical to the batch")

    # 3. Checkpoint: NVFP4 layout and the nibble order, from the data.
    m = Model(expert_cache_gb=0)
    ck = m.ckpt
    c = m.cfg
    li = c.moe_layers[0]
    pre = f"backbone.layers.{li}.mixer."
    dt_w, sh_w = ck.info(pre + "experts.0.up_proj.weight")
    dt_s, sh_s = ck.info(pre + "experts.0.up_proj.weight_scale")
    check(dt_w == "U8" and sh_w == (c.moe_ff, c.hidden // 2) and dt_s == "F8_E4M3" and sh_s == (c.moe_ff, c.hidden // 16),
          f"expert up_proj stored as U8 {sh_w} + F8_E4M3 {sh_s}")
    s2 = np.array([ck.f32(pre + f"experts.{e}.up_proj.weight_scale_2") for e in range(c.n_experts)])
    check(np.all(np.isfinite(s2)) and np.all(s2 > 0), f"weight_scale_2 finite and positive (layer {li}: "
          f"{s2.min():.3e} .. {s2.max():.3e})")
    if scan_scales:
        bad_nan = bad_neg = blocks = 0
        top6 = 0
        for layer in c.moe_layers:
            for e in range(c.n_experts):
                for proj in ("up_proj", "down_proj"):
                    p = f"backbone.layers.{layer}.mixer.experts.{e}.{proj}."
                    s = ck.u8(p + "weight_scale")
                    bad_nan += int(np.count_nonzero((s & 0x7F) == 0x7F))
                    bad_neg += int(np.count_nonzero(s & 0x80))
                    blocks += s.size
                    if e == 0:
                        wq = ck.u8(p + "weight")
                        codes = np.stack([wq & 15, wq >> 4], -1).reshape(s.shape[0], s.shape[1], 16) & 7
                        top6 += int(np.count_nonzero(codes.max(-1) == 7))
        check(bad_nan == 0 and bad_neg == 0, f"all {blocks} E4M3 block scales of all experts: {bad_nan} NaN, "
              f"{bad_neg} negative")
        print(f"info: blocks of expert 0 whose largest |code| is 6: share computed over all MoE layers = "
              f"{top6 / (blocks / c.n_experts):.3f}")

    # 4. The forward pass on real weights: the chunked and the sequential scan agree in a whole model run.
    ids = np.array([10, 1795, 1010, 1278, 6178, 1307, 1046], np.int64)
    ha = m.forward([ids], [State(c)], scan="seq", n_layers=5)[0]
    hb = m.forward([ids], [State(c)], scan="chunked", n_layers=5)[0]
    rel = np.abs(ha - hb).max() / np.abs(ha).max()
    check(rel < 1e-4, f"first 5 layers, sequential vs chunked scan on real weights: rel. max diff {rel:.2e}")

    # 5. Nibble order, functionally: the next-token loss on plain text with the two orders (llama.cpp's converter
    # reads ModelOpt's bytes as low nibble = even column; the model must agree).  Column statistics compared with
    # the shared expert were tried first and are not a valid test: their sign differs between layers.
    tok = TextTokenizer(m.folder)
    ids = tok.encode("In C++, a std::mutex protects shared data: lock it before you read or write the data, and "
                     "unlock it afterwards.")
    nll = {}
    for order in (True, False):
        m.low_nibble_first = order
        lg = m.logits(m.forward([ids], [State(c)])[0]).astype(np.float64)
        mx = lg.max(axis=1)
        lse = np.log(np.exp(lg - mx[:, None]).sum(axis=1)) + mx
        nll[order] = float(np.mean(lse[:-1] - lg[np.arange(len(ids) - 1), ids[1:]]))
    m.low_nibble_first = True
    check(nll[True] < 4.0 and nll[False] > nll[True] + 3.0,
          f"low nibble = even column: mean next-token NLL over {len(ids) - 1} tokens {nll[True]:.2f} "
          f"(high nibble first: {nll[False]:.2f})")
    print("selftest", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def _run(text):
    m = Model()
    tok = TextTokenizer(m.folder)
    ids = tok.encode(text)
    t0 = time.perf_counter()
    h = m.forward([ids], [State(m.cfg)])[0]
    lg = m.logits(h[-1:])[0]
    tid, tv = top_k(lg, 10)
    print(f"{len(ids)} tokens, {time.perf_counter() - t0:.1f} s")
    for i, v in zip(tid, tv):
        print(f"{i:7d} {v:9.4f} {tok.decode([i])!r}")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "selftest":
        sys.exit(_selftest("--scan-scales" in args))
    if len(args) == 2 and args[0] == "run":
        sys.exit(_run(args[1]))
    print(__doc__)
    sys.exit(2)
