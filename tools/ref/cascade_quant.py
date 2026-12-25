"""Dense-weight quantisation study for Cascade-3 with the numpy reference (cascade_ref.py): how much each class of
BF16 matrix (Mamba in_proj / out_proj, attention qkv / o_proj, shared-expert up / down, lm_head) moves the output
when the engine stores it in 4 bits (src/nh/quant.cpp's NVFP4) or in an 8-bit format, as mean KL(ref || quantised)
over all positions.  All configurations run in one pass, layer by layer, so the routed experts (unchanged) are
dequantised once per layer for all of them.

    python -I tools/ref/cascade_quant.py [--set full|core] [--prompts ab|none] [--chunks 0,4] [--tag ab]
        [--engine-logits PATH] [--out %USERPROFILE%\\models\\cascade3-golden]

Writes <out>/quant_study_<tag>.json; when the run holds prompt A with every class in NVFP4 it also writes
<out>/a/logits_last_dense_nvfp4.f32 and compares it with the engine's logits (--engine-logits).
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_ref as R  # noqa: E402

F32 = np.float32
DEFAULT_OUT = r"%USERPROFILE%\models\cascade3-golden"
DEFAULT_ENGINE = r"%USERPROFILE%\AppData\Local\Temp\claude\s\608458560511\scratchpad\nh\logitsA.bin"
CLASSES = list(R.DENSE_CLASSES)
EIGHT_BIT = ("fp8_row", "int8_row", "mxfp8")


def study_configs(which):
    cfgs = [("bf16", {})]
    if which.startswith("cum+"):  # cum+<scheme>:a,b;c;d -> NVFP4 but {a,b}, {a,b,c}, {a,b,c,d} in the scheme
        s, groups = which[4:].split(":", 1)
        up = []
        for g in groups.split(";"):
            up += g.split(",")
            cfgs.append((f"all4-but:{'+'.join(up)}:{s}", {**R.ALL_NVFP4, **{c: s for c in up}}))
        return cfgs
    if which.startswith("loo"):  # every class 4-bit but one in the 8-bit scheme (loo or loo+<scheme>)
        s = which.split("+", 1)[1] if "+" in which else "int8_row"
        cfgs.append(("all:nvfp4", dict(R.ALL_NVFP4)))
        cfgs += [(f"all4-but:{c}:{s}", {**R.ALL_NVFP4, c: s}) for c in CLASSES]
        cfgs += [(f"all:{s}", {c: s for c in CLASSES}), ("all:copy", {c: "copy" for c in CLASSES}),
                 ("all:noise", {c: "noise" for c in CLASSES})]
        return cfgs
    cfgs += [(f"{c}:nvfp4", {c: "nvfp4"}) for c in CLASSES]
    cfgs += [("all:nvfp4", dict(R.ALL_NVFP4)), ("all:nvfp4_mse", {c: "nvfp4_mse" for c in CLASSES})]
    if which == "full":
        for s in EIGHT_BIT:
            cfgs += [(f"{c}:{s}", {c: s}) for c in CLASSES]
            cfgs.append((f"all:{s}", {c: s for c in CLASSES}))
    elif which.startswith("core+"):  # core plus one 8-bit format per class
        s = which.split("+", 1)[1]
        cfgs += [(f"{c}:{s}", {c: s}) for c in CLASSES]
    return cfgs


def class_bytes(m):
    """Elements, matrices and rows of each class over all layers, and its bytes in each format."""
    out = {}
    for cls, names_of in R.DENSE_CLASSES.items():
        layers = [-1] if cls == "lm_head" else (m.cfg.mamba_layers if cls in ("in_proj", "out_proj") else
                                                m.cfg.attn_layers if cls in ("qkv", "o_proj") else m.cfg.moe_layers)
        elems = rows = 0
        for i in layers:
            for n in names_of(i):
                r, k = m.ckpt.info(n)[1]
                elems += r * k
                rows += r
        mats = len(layers)
        out[cls] = {"elements": elems, "matrices": mats, "rows": rows, "bytes_bf16": 2 * elems,
                    "bytes_nvfp4": elems // 2 + elems // 16 + 4 * mats,
                    "bytes_fp8_row": elems + 4 * rows, "bytes_int8_row": elems + 4 * rows,
                    "bytes_mxfp8": elems + elems // 32}
    return out


def log_softmax64(x):
    x = x.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def kl_rows(lp_ref, lp_q):
    """KL(ref || q) per row, natural log."""
    return np.sum(np.exp(lp_ref) * (lp_ref - lp_q), axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", default="full", help="full | core | core+<8-bit scheme> | loo | loo+<8-bit scheme>")
    ap.add_argument("--scan", default="", choices=("", "seq", "chunked"),
                    help="default: seq for prompts A and B alone, chunked otherwise")
    ap.add_argument("--prompts", default="ab", choices=("ab", "none"))
    ap.add_argument("--chunks", default="", help="routing corpus chunks to add, e.g. 0,4")
    ap.add_argument("--tag", default="ab")
    ap.add_argument("--engine-logits", default=DEFAULT_ENGINE)
    args = ap.parse_args()

    t_start = time.perf_counter()
    m = R.Model(expert_cache_gb=0, keep_quantised=False)
    cfgs = study_configs(args.set)
    # The sequences every configuration runs: prompt A and B as saved in the golden folder, corpus chunks.
    seq_names, seq_ids, scans = [], [], []
    if args.prompts == "ab":
        for tag in ("a", "b"):
            seq_names.append(f"prompt {tag.upper()}")
            seq_ids.append(np.fromfile(os.path.join(args.out, tag, "token_ids.i32"), np.int32).astype(np.int64))
    if args.chunks:
        corpus = np.fromfile(os.path.join(args.out, "routing", "corpus_ids.i32"), np.int32).astype(np.int64)
        offs = np.fromfile(os.path.join(args.out, "routing", "chunk_offsets.i32"), np.int32)
        stats = json.load(open(os.path.join(args.out, "routing_stats.json"), encoding="utf-8"))
        for k in [int(s) for s in args.chunks.split(",")]:
            seq_names.append(f"corpus chunk {k}: {stats['chunks'][k]['what']}")
            seq_ids.append(corpus[offs[k]:offs[k + 1]])
    # Long sequences take the chunked scan (equal to the sequential one to ~3e-7), prompts the sequential one.
    scan = args.scan or ("seq" if args.prompts == "ab" and not args.chunks else "chunked")
    S = len(seq_ids)
    print(f"{len(cfgs)} configurations x {S} sequences ({sum(len(s) for s in seq_ids)} tokens each), {scan} scan",
          flush=True)

    seqs, quants = [], []
    for _, q in cfgs:
        for ids in seq_ids:
            seqs.append(ids)
            quants.append(q)
    hs = m.forward(seqs, [R.State(m.cfg) for _ in seqs], scan=scan, quants=quants)
    t_fwd = time.perf_counter() - t_start
    print(f"forward {t_fwd:.0f} s {({k: round(v) for k, v in m.times.items()})}", flush=True)

    # Logits per configuration, grouped by the lm_head scheme (one quantised head in memory at a time); the BF16
    # group first, it holds the reference.
    order = sorted(range(len(cfgs)), key=lambda j: (cfgs[j][1].get("lm_head", "bf16") != "bf16", j))
    ref_lp = [None] * S
    results = {}
    last_logits_a = {}
    head = None
    for j in order:
        name, q = cfgs[j]
        scheme = q.get("lm_head", "bf16")
        if head != scheme:
            m.drop_quantised(-1)
            head = scheme
        per_seq, kl_all = [], []
        for s in range(S):
            h = hs[j * S + s]
            kls = []
            top1 = 0
            for r0 in range(0, len(h), 512):
                lp = log_softmax64(m.logits(h[r0:r0 + 512], q))
                if j == 0:
                    ref_lp[s] = lp.astype(F32) if r0 == 0 else np.concatenate([ref_lp[s], lp.astype(F32)])
                    continue
                ref = ref_lp[s][r0:r0 + 512].astype(np.float64)
                kls.append(kl_rows(ref, lp))
                top1 += int(np.sum(ref.argmax(-1) == lp.argmax(-1)))
                if s == 0 and args.prompts == "ab" and r0 + 512 >= len(h):
                    last_logits_a[name] = m.logits(h[-1:], q)[0]
            if j == 0 and s == 0 and args.prompts == "ab":
                last_logits_a[name] = m.logits(h[-1:], q)[0]
            if j:
                kls = np.concatenate(kls)
                kl_all.append(kls)
                per_seq.append({"positions": int(len(h)), "mean_kl": float(kls.mean()), "top1_agree": top1 / len(h)})
        if j:
            n_all = sum(p["positions"] for p in per_seq)
            ka = np.sort(np.concatenate(kl_all))[::-1]
            top5 = max(1, len(ka) // 20)
            results[name] = {"classes": q, "per_sequence": per_seq,
                             "mean_kl_all_positions": float(ka.mean()),
                             "top1_agree_all_positions": sum(p["top1_agree"] * p["positions"] for p in per_seq) / n_all,
                             "kl_median": float(np.median(ka)), "kl_p90": float(np.quantile(ka, 0.9)),
                             "kl_max": float(ka[0]), "share_of_kl_in_top5pct_positions": float(ka[:top5].sum() / ka.sum())
                             if ka.sum() > 0 else 0.0}
            r = results[name]
            print(f"{name:26s} mean KL {r['mean_kl_all_positions']:.5f}  " +
                  "  ".join(f"{p['mean_kl']:.5f}" for p in per_seq) +
                  f"  top-1 {r['top1_agree_all_positions']:.3f}  median {r['kl_median']:.5f} p90 {r['kl_p90']:.5f} "
                  f"max {r['kl_max']:.3f} top5% share {r['share_of_kl_in_top5pct_positions']:.2f}", flush=True)
    m.drop_quantised(-1)

    out = {"what": "mean KL(ref || quantised) over all positions; ref = the reference with the BF16 dense weights; "
                   "quantised = the listed classes of dense matrices quantised and dequantised (cascade_ref.py "
                   "DENSE_SCHEMES; nvfp4 = src/nh/quant.cpp's quant_bf16_r8, qkv stacked with one global scale); "
                   "routed experts as shipped (NVFP4), router and embeddings as stored, activations float32",
           "sequences": seq_names, "scan": scan, "class_bytes": class_bytes(m), "results": results,
           "weight_rel_rms_error": {f"{c}:{s}": (e[0] / e[1]) ** 0.5 for (c, s), e in sorted(m.qerr.items())},
           "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "seconds": round(time.perf_counter() - t_start, 1)}

    # Every class in NVFP4 on prompt A: the engine's arithmetic up to its activations; compare with the engine.
    if "all:nvfp4" in last_logits_a and "bf16" in last_logits_a:
        lq = last_logits_a["all:nvfp4"].astype(F32)
        if scan == "seq":  # the golden file comes from the sequential scan, as a/logits_last.f32 does
            lq.tofile(os.path.join(args.out, "a", "logits_last_dense_nvfp4.f32"))
        lr = last_logits_a["bf16"].astype(F32)
        golden = np.fromfile(os.path.join(args.out, "a", "logits_last.f32"), F32)
        eng = {"bf16_run_vs_golden_max_abs_diff": float(np.abs(lr - golden).max())}
        lp_r, lp_q = log_softmax64(lr), log_softmax64(lq)
        eng["kl_ref_bf16__ref_dense_nvfp4"] = float(kl_rows(lp_r, lp_q))
        eng["p_top_ref_bf16"] = float(np.exp(lp_r.max()))
        eng["p_top_ref_dense_nvfp4"] = float(np.exp(lp_q.max()))
        eng["top1_ref_bf16"], eng["top1_ref_dense_nvfp4"] = int(lr.argmax()), int(lq.argmax())
        if args.engine_logits and os.path.exists(args.engine_logits):
            le = np.fromfile(args.engine_logits, F32)
            lp_e = log_softmax64(le)
            eng.update({"engine_file": args.engine_logits,
                        "kl_ref_dense_nvfp4__engine": float(kl_rows(lp_q, lp_e)),
                        "kl_engine__ref_dense_nvfp4": float(kl_rows(lp_e, lp_q)),
                        "kl_ref_bf16__engine": float(kl_rows(lp_r, lp_e)),
                        "p_top_engine": float(np.exp(lp_e.max())), "top1_engine": int(le.argmax()),
                        "max_abs_logit_diff_engine_vs_dense_nvfp4": float(np.abs(le - lq).max())})
        out["engine_check_prompt_a_last_position"] = eng
        print("engine check (prompt A, last position):", json.dumps(eng, indent=1), flush=True)
        mpath = os.path.join(args.out, "manifest.json")
        if scan == "seq" and os.path.exists(mpath):
            man = json.load(open(mpath, encoding="utf-8"))
            rel = "a/logits_last_dense_nvfp4.f32"
            man["files"] = [f for f in man["files"] if f["file"] != rel]
            man["files"].append({"file": rel, "dtype": "float32", "shape": [int(lq.size)], "bytes": int(lq.nbytes),
                                 "meaning": "logits of prompt A's last position with every dense BF16 class (Mamba "
                                            "in/out_proj, attention qkv stacked / o_proj, shared up/down, lm_head) "
                                            "quantised as src/nh/quant.cpp quant_bf16_r8 does (tools/ref/"
                                            "cascade_quant.py); experts as shipped, activations float32"})
            with open(mpath, "w", encoding="utf-8") as fh:
                json.dump(man, fh, indent=1, ensure_ascii=False)

    with open(os.path.join(args.out, f"quant_study_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    cb = out["class_bytes"]
    print("\nweight relative RMS error: " + ", ".join(f"{k} {v:.4f}" for k, v in out["weight_rel_rms_error"].items()))
    loo = [k for k in results if k.startswith("all4-but:")]
    if loo:
        base = results.get("all:nvfp4", {}).get("mean_kl_all_positions", float("nan"))
        print(f"\nall 4-bit: mean KL {base:.5f} (nan: not in this set, take it from a run on the same sequences); "
              "classes promoted to 8 bits (gain = all 4-bit minus this):")
        print("config                          +MB    mean KL     gain   gain per 100 MB")
        for k in loo:
            extra = sum(cb[c]["bytes_int8_row"] - cb[c]["bytes_nvfp4"] for c in k.split(":")[1].split("+")) / 1e6
            v = results[k]["mean_kl_all_positions"]
            print(f"{k:28s} {extra:7.1f}  {v:.5f}  {base - v:.5f}  {100 * (base - v) / extra:.5f}")
        print(f"total {time.perf_counter() - t_start:.0f} s")
        return 0
    print("\nclass        elements      4-bit MB  8-bit MB   KL 4-bit   " + "  ".join(f"{s:>9s}" for s in EIGHT_BIT))
    for c in CLASSES:
        row = f"{c:12s} {cb[c]['elements']:13,d} {cb[c]['bytes_nvfp4'] / 1e6:9.1f} {cb[c]['bytes_fp8_row'] / 1e6:9.1f}"
        row += f"   {results[f'{c}:nvfp4']['mean_kl_all_positions']:.5f}"
        for s in EIGHT_BIT:
            r = results.get(f"{c}:{s}")
            row += f"  {r['mean_kl_all_positions']:9.5f}" if r else "          -"
        print(row)
    s4 = sum(results[f"{c}:nvfp4"]["mean_kl_all_positions"] for c in CLASSES)
    print(f"sum of the classes alone (4-bit) {s4:.5f}; all 4-bit together "
          f"{results['all:nvfp4']['mean_kl_all_positions']:.5f}; all improved 4-bit "
          f"{results['all:nvfp4_mse']['mean_kl_all_positions']:.5f}")
    print(f"total {time.perf_counter() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
