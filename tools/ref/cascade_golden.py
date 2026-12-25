"""Golden data for the Cascade-3 engine, written by the numpy reference (cascade_ref.py): prompt A (a chat prompt)
with 32 greedy decode steps and the decode-vs-batch check, and prompt B (64 raw tokens) for quick tests.
Raw little-endian arrays plus manifest.json (file, dtype, shape, meaning) in the output folder.

    python -I tools/ref/cascade_golden.py [--out %USERPROFILE%\\models\\cascade3-golden] [--steps 32]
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
TOPK = 20

SYSTEM_A = ("You are an expert C++ engineer working inside a code editor. You write small, correct and well-tested "
            "functions in modern C++ (C++20). Prefer the standard library where it keeps the code clear, avoid "
            "undefined behaviour, and explain your design choices briefly after the code. When a requirement is "
            "ambiguous, state the assumption you make and continue. Put the code in one fenced block with the "
            "language tag, indent with four spaces and keep lines shorter than 100 characters.")
USER_A = ("Please write a C++ function\n\n"
          "    std::optional<std::array<int, 3>> parse_version(std::string_view text);\n\n"
          "that parses a semantic version string such as \"1.20.3\" into its three numbers. Requirements:\n"
          "- Accept exactly three non-negative decimal integers separated by dots.\n"
          "- Reject leading zeros (\"01.2.3\" is invalid), empty parts, signs, spaces and trailing characters.\n"
          "- Each number must fit into an int; reject values that would overflow.\n"
          "- Do not throw exceptions and do not allocate memory.\n\n"
          "Context: a small package manager calls this function for every dependency it reads from a manifest "
          "file, so it should be fast and it must never crash on bad input.\n\n"
          "After the function, add a short main() with assert-based tests for the valid and invalid cases above.")
# Cut to its first 64 tokens (the cut text re-encodes to the same ids; checked below).
TEXT_B = ("The scheduler keeps one run queue per core. When a thread blocks on a lock or on input, the core takes the "
          "next runnable thread from its own queue; when the queue is empty, it steals half of the work of the "
          "busiest neighbour. This keeps every core busy without a global lock, and it is why")
LEN_B = 64

FULL_LAYERS = (0, 1, 5)  # first Mamba, first MoE, first attention layer: mixer input and output at every position


class Writer:
    def __init__(self, root):
        self.root = root
        self.files = []
        os.makedirs(root, exist_ok=True)

    def save(self, rel, arr, meaning):
        arr = np.ascontiguousarray(arr)
        assert arr.dtype in (np.float32, np.int32), (rel, arr.dtype)
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arr.astype(arr.dtype.newbyteorder("<"), copy=False).tofile(path)
        self.files.append({"file": rel.replace("\\", "/"), "dtype": str(arr.dtype), "shape": list(arr.shape),
                           "bytes": int(arr.nbytes), "meaning": meaning})

    def text(self, rel, s, meaning):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(s)
        self.files.append({"file": rel.replace("\\", "/"), "dtype": "utf-8 text", "shape": [], "meaning": meaning})


class Recorder:
    """Hook for Model.forward: what one prompt run keeps of each layer."""

    def __init__(self, cfg, T, positions):
        self.cfg = cfg
        self.positions = positions
        self.resid = np.zeros((cfg.n_layers, len(positions), cfg.hidden), F32)
        self.mixer_in, self.mixer_out = {}, {}
        self.moe_index = {li: j for j, li in enumerate(cfg.moe_layers)}
        self.route_ids = np.zeros((len(cfg.moe_layers), T, cfg.top_k), np.int32)
        self.route_w = np.zeros((len(cfg.moe_layers), T, cfg.top_k), F32)

    def __call__(self, i, kind, us, outs, xs, routing):
        self.resid[i] = xs[0][self.positions]
        if i in FULL_LAYERS:
            self.mixer_in[i] = us[0].copy()
            self.mixer_out[i] = np.asarray(outs[0]).copy()
        if routing is not None:
            j = self.moe_index[i]
            self.route_ids[j] = routing[0][0]
            self.route_w[j] = routing[1][0]


def run_prompt(m, tok, ids, tag, wr, what):
    """Prefill one prompt from an empty state and save everything item 1 of the task lists."""
    c = m.cfg
    T = len(ids)
    pos = [0, 1, T - 1]
    rec = Recorder(c, T, pos)
    st = R.State(c)
    t0 = time.perf_counter()
    h = m.forward([ids], [st], hook=rec)[0]
    logits = m.logits(h)
    t_fwd = time.perf_counter() - t0
    top_ids, top_val = R.top_k(logits, TOPK)
    p = f"{tag}/"
    wr.save(p + "token_ids.i32", ids.astype(np.int32), f"{what}: the {T} token ids")
    wr.save(p + "positions.i32", np.array(pos, np.int32), "the positions whose residual streams are saved (0, 1, last)")
    wr.save(p + "embeddings.f32", m.embed(ids[pos]), "embedding rows (layer 0 input) at the saved positions [3, 2688]")
    wr.save(p + "resid_after_layer.f32", rec.resid,
            "residual stream after each layer l (x + mixer(norm(x))) at positions 0, 1, last [52, 3, 2688]")
    wr.save(p + "final_norm.f32", m.final_norm(h[pos]), "norm_f output (lm_head input) at the saved positions [3, 2688]")
    wr.save(p + "logits_last.f32", logits[-1], f"logits of the last position {T - 1} (predicts the next token) [131072]")
    wr.save(p + "top20_ids.i32", top_ids, f"top-{TOPK} token ids of every position, by descending logit, ties to the "
            f"lower id [{T}, {TOPK}]")
    wr.save(p + "top20_logits.f32", top_val, f"the logits of top20_ids [{T}, {TOPK}]")
    for li in FULL_LAYERS:
        kind = {"M": "Mamba-2", "E": "MoE", "*": "attention"}[c.pattern[li]]
        wr.save(p + f"layer{li:02d}_mixer_in.f32", rec.mixer_in[li],
                f"layer {li} ({kind}) mixer input = RMSNorm(x) * norm.weight, all positions [{T}, 2688]")
        wr.save(p + f"layer{li:02d}_mixer_out.f32", rec.mixer_out[li],
                f"layer {li} ({kind}) mixer output (before the residual add), all positions [{T}, 2688]")
    l0 = c.mamba_layers[0]
    wr.save(p + "layer00_conv_state.f32", st.conv[l0],
            "layer 0 conv state after the prompt: the last 3 conv inputs (xBC before the conv and SiLU), oldest "
            "first, channels = x 4096 | B 8x128 | C 8x128 [3, 6144]")
    wr.save(p + "layer00_ssm_state.f32", st.ssm[l0],
            "layer 0 SSM state after the prompt, h[head, head_dim p, state n] [64, 64, 128]")
    wr.save(p + "moe_layers.i32", np.array(c.moe_layers, np.int32), "the 23 MoE layer indices (row order of moe_*)")
    wr.save(p + "moe_expert_ids.i32", rec.route_ids,
            f"chosen experts per MoE layer and position, ordered by descending sigmoid + e_score_correction_bias "
            f"[23, {T}, 6]")
    wr.save(p + "moe_expert_weights.f32", rec.route_w,
            f"routing weights of moe_expert_ids (chosen sigmoids / their sum x 2.5) [23, {T}, 6]")
    print(f"[{tag}] {T} tokens prefilled in {t_fwd:.1f} s; next token {int(top_ids[-1, 0])} "
          f"{tok.decode([top_ids[-1, 0]])!r}", flush=True)
    return st, logits, h, t_fwd


def compare_states(sa, sb):
    out = {}
    for name in ("conv", "ssm", "k", "v"):
        da, db = getattr(sa, name), getattr(sb, name)
        worst = 0.0
        for li in da:
            scale = max(float(np.abs(db[li]).max()), 1e-30)
            worst = max(worst, float(np.abs(da[li] - db[li]).max()) / scale)
        out[name] = worst
    return out


def logit_diff(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "max_abs_logit": float(np.abs(b).max()),
            "argmax_equal": int(np.sum(a.argmax(-1) == b.argmax(-1))), "rows": int(a.shape[0]),
            "top20_sets_equal": int(sum(set(R.top_k(x, TOPK)[0]) == set(R.top_k(y, TOPK)[0]) for x, y in zip(a, b)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--cache-gb", type=float, default=16.0, help="dequantised expert cache (LRU)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    m = R.Model(expert_cache_gb=args.cache_gb)
    c = m.cfg
    tok = R.TextTokenizer(m.folder)
    wr = Writer(args.out)
    timings = {}
    checks = {}

    # ---- 1. prompt A ----
    text_a = R.render_chat(m.folder, [{"role": "system", "content": SYSTEM_A}, {"role": "user", "content": USER_A}],
                           add_generation_prompt=True, enable_thinking=True)
    ids_a = tok.encode(text_a)
    T = len(ids_a)
    assert ids_a[0] == 10 and ids_a[-1] == 12, "prompt A must start with <|im_start|> and end with <think>"
    wr.text("a/prompt.txt", text_a, "prompt A as rendered by chat_template.jinja (system + user, generation prompt, "
            "thinking on); tokenized without an added <s>")
    st_a, logits_a, _, timings["a_prefill_s"] = run_prompt(m, tok, ids_a, "a", wr, "prompt A (chat)")

    # ---- 2. greedy decode, one token at a time from the cached state ----
    gen = [int(logits_a[-1].argmax())]
    step_logits = np.zeros((args.steps, c.vocab), F32)
    t0 = time.perf_counter()
    for s in range(args.steps):
        h = m.forward([np.array([gen[-1]])], [st_a])[0]
        step_logits[s] = m.logits(h)[0]
        gen.append(int(step_logits[s].argmax()))
    timings["a_decode_s"] = time.perf_counter() - t0
    gen = np.array(gen, np.int64)
    gtext = tok.decode(gen[:args.steps])
    print(f"[a] decoded {args.steps} steps in {timings['a_decode_s']:.1f} s: {gtext!r}", flush=True)
    sid, sval = R.top_k(step_logits, TOPK)
    wr.save("a_decode/gen_ids.i32", gen.astype(np.int32),
            f"greedy ids: gen[0] = argmax of a/logits_last.f32; decode step s feeds gen[s] at position {T}+s and "
            f"gen[s+1] = argmax of its logits [{args.steps + 1}]")
    wr.save("a_decode/top20_ids.i32", sid, f"top-{TOPK} ids of decode steps 0..{args.steps - 1} [{args.steps}, {TOPK}]")
    wr.save("a_decode/top20_logits.f32", sval, f"the logits of top20_ids [{args.steps}, {TOPK}]")
    wr.save("a_decode/logits_step00.f32", step_logits[0], f"full logits of decode step 0 (input gen[0] at position {T})")
    wr.save(f"a_decode/logits_step{args.steps - 1:02d}.f32", step_logits[-1],
            f"full logits of decode step {args.steps - 1} (input gen[{args.steps - 1}] at position {T + args.steps - 1})")
    wr.text("a_decode/gen_text.txt", tok.decode(gen), "gen_ids decoded as text")

    # ---- decode form vs one batch over prompt + generated tokens (sequential and chunked scan) ----
    full = np.concatenate([ids_a, gen[:args.steps]])
    for scan in ("seq", "chunked"):
        st_b = R.State(c)
        t0 = time.perf_counter()
        hb = m.forward([full], [st_b], scan=scan)[0]
        lb = m.logits(hb[T - 1:])  # row 0 = last prompt position, row 1 + s = decode step s
        timings[f"a_batch_{scan}_s"] = time.perf_counter() - t0
        checks[f"decode_vs_batch_{scan}_scan"] = {
            "decode_steps": logit_diff(step_logits, lb[1:]),
            "last_prompt_position_vs_prompt_run": logit_diff(logits_a[-1:], lb[:1]),
            "states_after_all_tokens_rel_max_diff": compare_states(st_a, st_b),
        }
        print(f"[a] decode vs batch ({scan} scan): {json.dumps(checks[f'decode_vs_batch_{scan}_scan'])}", flush=True)

    # ---- 3. prompt B: raw text ----
    ids_b = tok.encode(TEXT_B)[:LEN_B]
    text_b = tok.decode(ids_b)
    assert np.array_equal(tok.encode(text_b), ids_b), "prompt B must re-encode to the same ids"
    wr.text("b/prompt.txt", text_b, f"prompt B: raw text (no chat template, no <s>), exactly {LEN_B} tokens")
    _, _, _, timings["b_prefill_s"] = run_prompt(m, tok, ids_b, "b", wr, "prompt B (raw text)")

    timings["total_s"] = time.perf_counter() - t_start
    timings["layer_kinds_s"] = {k: round(v, 1) for k, v in m.times.items()}
    timings["experts_dequantised"] = m.dequantised

    manifest_hashes = {}
    mf = os.path.join(m.folder, "MANIFEST")
    if os.path.exists(mf):
        for line in open(mf, encoding="utf-8"):
            parts = line.split()
            if len(parts) == 2 and parts[1].endswith(".safetensors"):
                manifest_hashes[parts[1]] = parts[0]
    manifest = {
        "what": "Golden data for Nemotron-Labs-Cascade-3-30B-A3B (nemotron_h), written by tools/ref/cascade_golden.py "
                "with the numpy reference tools/ref/cascade_ref.py",
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "checkpoint": {"dir": m.folder, "sha256 (from its MANIFEST)": manifest_hashes},
        "arithmetic": "float32 throughout (numpy/OpenBLAS sgemm); weights exactly as stored (BF16 -> float32; NVFP4 "
                      "experts w = e2m1 * (e4m3 * weight_scale_2), low nibble = even column); activations not "
                      "quantised (W4A16, input_scale unused); Mamba scan token by token (the decode form) for the "
                      "saved prompts; argmax/top-k ties to the lower id; routed experts summed in ascending expert id, "
                      "then the shared expert added.",
        "conventions": {
            "layout": "row-major (C order), little-endian; token ids int32",
            "tokenizer": "tokenizer.json via the tokenizers library, add_special_tokens=False (no <s>)",
            "residual": "resid_after_layer[l] = x_{l+1} = x_l + mixer_l(RMSNorm(x_l) * norm_l.weight), eps 1e-5",
            "logits": "lm_head(RMSNorm(x_52) * norm_f.weight)",
        },
        "prompts": {"a_tokens": int(T), "b_tokens": int(len(ids_b)), "a_generated_text": gtext},
        "checks": checks,
        "timings": timings,
        "files": wr.files,
    }
    mpath = os.path.join(args.out, "manifest.json")
    if os.path.exists(mpath):  # keep what cascade_routing.py and cascade_quant.py added
        with open(mpath, encoding="utf-8") as fh:
            old = json.load(fh)
        mine = {f["file"] for f in manifest["files"]}
        manifest["files"] += [f for f in old.get("files", []) if f["file"] not in mine]
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)
    print(f"wrote {len(wr.files)} files + manifest.json to {args.out} in {timings['total_s']:.0f} s; "
          f"layer time {timings['layer_kinds_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
