"""FP8 prompt-path study for Cascade-3 with the numpy reference (cascade_ref.py): how much the output moves when the
prompt path's products take e4m3 operands (lab/hw/f8gemm.cu): X rounded to e4m3 with a power-of-two scale per row
and 128 inputs (|x^| < 32), each 4-bit weight e2m1 * s rounded to e4m3 at 2^-8 (s its E4M3 block scale). Mean
KL(ref || config) over all positions against the reference with the BF16 dense weights, beside the engine's present
arithmetic (dense weights in NVFP4, activations float32).

    python -I tools/ref/cascade_a8.py [--chunks 0] [--out %USERPROFILE%\\models\\cascade3-golden]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_ref as R  # noqa: E402
from cascade_quant import kl_rows, log_softmax64  # noqa: E402

F32 = np.float32
DEFAULT_OUT = r"%USERPROFILE%\models\cascade3-golden"
GROUP = 128


def qx(u):
    """X as the FP8 path sees it: f16 first (the prompt path's activations), then e4m3 with 2^(5-e) per row and
    group of 128 inputs, |x| < 2^e in the group."""
    u = u.astype(np.float16).astype(F32)
    t, k = u.shape
    kp = (k + GROUP - 1) // GROUP * GROUP
    up = np.zeros((t, kp), F32)
    up[:, :k] = u
    g = up.reshape(t, kp // GROUP, GROUP)
    amax = np.abs(g).max(axis=-1, keepdims=True)
    _, e = np.frexp(amax)
    sc = np.where(amax > 0, np.ldexp(F32(1.0), 5 - e), F32(1.0)).astype(F32)
    return (R.e4m3_round(g * sc) / sc).reshape(t, kp)[:, :k]


def w8(w, gs):
    """A 4-bit weight w = e2m1 * s * gs as the FP8 path's B operand: e4m3(e2m1 * s * 2^-8) * 2^8 * gs."""
    return R.e4m3_round(w / gs * F32(2.0 ** -8)) * F32(gs * 2.0 ** 8)


class A8T:
    """A transposed weight whose product quantises its left operand first: u @ m.T -> qx(u) @ w.T."""
    __array_ufunc__ = None

    def __init__(self, w):
        self.w = w

    def __rmatmul__(self, u):
        return qx(u) @ self.w.T


class A8Mat:
    def __init__(self, w):
        self.T = A8T(w)


class A8Model(R.Model):
    """Dense schemes "nvfp4+a8" (the engine's 4-bit weight rounded to e4m3, X in e4m3) besides cascade_ref's;
    q["experts"] == "a8" puts the routed experts' products on the same arithmetic."""

    def dense(self, i, cls, q=None):
        q = self.dense_quant if q is None else q
        scheme = q.get(cls, "bf16")
        if scheme != "nvfp4+a8":
            return super().dense(i, cls, q)
        key = (i, cls, scheme)
        mats = self._quantised.get(key)
        if mats is None:
            parts = [self.w(n) for n in R.DENSE_CLASSES[cls](i)]
            stack = np.concatenate(parts) if len(parts) > 1 else parts[0]
            amax = F32(np.abs(stack).max())
            gs = amax / F32(6.0 * 448.0) if amax > 0 else F32(1.0)
            deq = w8(R.quant_nvfp4(stack), gs)
            mats = [A8Mat(m) for m in np.split(deq, np.cumsum([len(p) for p in parts])[:-1])]
            self._quantised[key] = mats
        return mats

    def moe(self, i, u, parts=None):
        ids, wts = self.route(i, u)
        out = np.zeros_like(u)
        used = np.unique(ids)
        mats = self.experts(i, used)
        a8 = np.zeros(len(u), bool)
        for r0, r1, q in parts or [(0, len(u), None)]:
            if (self.dense_quant if q is None else q).get("experts") == "a8":
                a8[r0:r1] = True
        for e in used:
            rows, slots = np.nonzero(ids == e)
            up, down = mats[int(e)]
            for fp8 in (False, True):
                m = a8[rows] == fp8
                if not m.any():
                    continue
                r, sl = rows[m], slots[m]
                if fp8:
                    pu = f"backbone.layers.{i}.mixer.experts.{int(e)}.up_proj.weight_scale_2"
                    pd = f"backbone.layers.{i}.mixer.experts.{int(e)}.down_proj.weight_scale_2"
                    u8, d8 = w8(up, F32(self.ckpt.f32(pu))), w8(down, F32(self.ckpt.f32(pd)))
                    hdn = np.square(np.maximum(qx(u[r]) @ u8.T, F32(0.0)))
                    out[r] += (qx(hdn) @ d8.T) * wts[r, sl][:, None]
                else:
                    hdn = np.square(np.maximum(u[r] @ up.T, F32(0.0)))
                    out[r] += (hdn @ down.T) * wts[r, sl][:, None]
        for r0, r1, q in parts or [(0, len(u), None)]:
            hs = np.square(np.maximum(u[r0:r1] @ self.dense(i, "shared_up", q)[0].T, F32(0.0)))
            out[r0:r1] += hs @ self.dense(i, "shared_down", q)[0].T
        return out, ids, wts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--chunks", default="0", help="routing corpus chunks to add besides prompts A and B")
    args = ap.parse_args()
    t_start = time.perf_counter()
    m = A8Model(expert_cache_gb=0, keep_quantised=False)
    dense8 = {c: "nvfp4+a8" for c in R.DENSE_CLASSES if c != "lm_head"}
    cfgs = [("bf16", {}),
            ("all:nvfp4 (engine now)", dict(R.ALL_NVFP4)),
            ("fp8 dense products", {**R.ALL_NVFP4, **dense8}),
            ("fp8 expert products", {**R.ALL_NVFP4, "experts": "a8"}),
            ("fp8 dense + experts", {**R.ALL_NVFP4, **dense8, "experts": "a8"})]
    seq_names, seq_ids = [], []
    for tag in ("a", "b"):
        seq_names.append(f"prompt {tag.upper()}")
        seq_ids.append(np.fromfile(os.path.join(args.out, tag, "token_ids.i32"), np.int32).astype(np.int64))
    if args.chunks:
        corpus = np.fromfile(os.path.join(args.out, "routing", "corpus_ids.i32"), np.int32).astype(np.int64)
        offs = np.fromfile(os.path.join(args.out, "routing", "chunk_offsets.i32"), np.int32)
        for k in [int(s) for s in args.chunks.split(",")]:
            seq_names.append(f"corpus chunk {k}")
            seq_ids.append(corpus[offs[k]:offs[k + 1]])
    S = len(seq_ids)
    print(f"{len(cfgs)} configurations x {S} sequences ({sum(len(s) for s in seq_ids)} tokens each)", flush=True)
    seqs, quants = [], []
    for _, q in cfgs:
        for ids in seq_ids:
            seqs.append(ids)
            quants.append(q)
    hs = m.forward(seqs, [R.State(m.cfg) for _ in seqs], scan="chunked", quants=quants)
    print(f"forward {time.perf_counter() - t_start:.0f} s", flush=True)
    ref_lp = []
    results = {}
    for j, (name, q) in enumerate(cfgs):
        kl_all, top1, n = [], 0, 0
        for s in range(S):
            h = hs[j * S + s]
            for r0 in range(0, len(h), 512):
                lp = log_softmax64(m.logits(h[r0:r0 + 512], q))
                if j == 0:
                    ref_lp.append(lp.astype(F32))
                    continue
                ref = ref_lp[len(kl_all)].astype(np.float64)
                kl_all.append(kl_rows(ref, lp))
                top1 += int(np.sum(ref.argmax(-1) == lp.argmax(-1)))
                n += len(lp)
        m.drop_quantised(-1)
        if j:
            ka = np.concatenate(kl_all)
            results[name] = {"mean_kl": float(ka.mean()), "median": float(np.median(ka)),
                             "p90": float(np.quantile(ka, 0.9)), "max": float(ka.max()), "top1": top1 / n}
            r = results[name]
            print(f"{name:26s} mean KL {r['mean_kl']:.5f}  median {r['median']:.5f}  p90 {r['p90']:.5f}  "
                  f"max {r['max']:.3f}  top-1 {r['top1']:.3f}", flush=True)
    with open(os.path.join(args.out, "a8_study.json"), "w", encoding="utf-8") as fh:
        json.dump({"what": "mean KL(ref || config) over all positions; ref = BF16 dense weights, f32 activations; "
                           "fp8 = tools/ref/cascade_a8.py (lab/hw/f8gemm.cu's arithmetic)",
                   "sequences": seq_names, "results": results,
                   "seconds": round(time.perf_counter() - t_start, 1)}, fh, indent=1)
    print(f"total {time.perf_counter() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
