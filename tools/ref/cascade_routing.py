"""Expert routing statistics of Cascade-3 for hot-expert placement: runs the numpy reference (cascade_ref.py) over a
~16K-token calibration corpus (C++/CUDA, Python, TypeScript source, chat-formatted coding conversations, English
prose; chunks of up to 2,048 tokens, each from a fresh state) and counts, per MoE layer, how often each of the 128
experts is chosen and the sum of its routing weights.

    python -I tools/ref/cascade_routing.py [--out %USERPROFILE%\\models\\cascade3-golden] [--chunk 2048]

Writes <out>/routing_stats.json, <out>/routing/corpus_ids.i32 + chunk_offsets.i32 (the corpus as token ids, so an
engine can replay it) and adds those files to <out>/manifest.json when it exists.
"""

import argparse
import datetime
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_ref as R  # noqa: E402

DEFAULT_OUT = r"%USERPROFILE%\models\cascade3-golden"
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LLAMA = r"%USERPROFILE%\llamacpp\upstream"
FILE_TOKENS = 700  # at most this many tokens from the head of one source file, so a chunk mixes several files


# --------------------------------------------------------------------------------------------------------------
# Chat conversations (questions and answers written for this corpus)
# --------------------------------------------------------------------------------------------------------------

SYSTEM_CODER = ("You are a coding assistant inside an editor. Answer with working code first, then a short "
                "explanation. Keep answers brief.")

QA = [
    ("Write a C++ function that splits a std::string_view on a delimiter character and returns the parts as a "
     "std::vector<std::string_view>. Empty parts must be kept.",
     "```cpp\n#include <string_view>\n#include <vector>\n\nstd::vector<std::string_view> split(std::string_view s, "
     "char delim) {\n    std::vector<std::string_view> parts;\n    std::size_t start = 0;\n    while (true) {\n"
     "        const std::size_t end = s.find(delim, start);\n        if (end == std::string_view::npos) {\n"
     "            parts.push_back(s.substr(start));\n            return parts;\n        }\n"
     "        parts.push_back(s.substr(start, end - start));\n        start = end + 1;\n    }\n}\n```\n\n"
     "The views point into the caller's string, so the string must outlive the result. `\"a,,b\"` gives three parts, "
     "the middle one empty, and an empty input gives one empty part."),
    ("In Python, read a JSON Lines file and return the records whose \"status\" is \"failed\", sorted by their "
     "\"time\" field. Skip lines that are not valid JSON.",
     "```python\nimport json\n\ndef failed_records(path):\n    records = []\n    with open(path, encoding=\"utf-8\") "
     "as fh:\n        for line in fh:\n            line = line.strip()\n            if not line:\n                "
     "continue\n            try:\n                rec = json.loads(line)\n            except json.JSONDecodeError:\n"
     "                continue\n            if rec.get(\"status\") == \"failed\":\n                records.append(rec)\n"
     "    return sorted(records, key=lambda r: r.get(\"time\", 0))\n```\n\nRecords without a `time` field sort first. "
     "If the file is large, this still reads it line by line and keeps only the failed records in memory."),
    ("Write a typed debounce helper in TypeScript.",
     "```ts\nexport function debounce<A extends unknown[]>(fn: (...args: A) => void, waitMs: number) {\n"
     "  let timer: ReturnType<typeof setTimeout> | undefined;\n  return (...args: A): void => {\n"
     "    if (timer !== undefined) clearTimeout(timer);\n    timer = setTimeout(() => {\n      timer = undefined;\n"
     "      fn(...args);\n    }, waitMs);\n  };\n}\n```\n\nEach call restarts the timer, so `fn` runs once, "
     "`waitMs` after the last call, with the arguments of that last call."),
    ("This loop is slow. How can I make it faster?\n\n```cpp\nfloat sum_squares(const std::vector<float>& v) {\n"
     "    float s = 0;\n    for (size_t i = 0; i < v.size(); ++i) s += v[i] * v[i];\n    return s;\n}\n```",
     "The loop carries one dependency chain through `s`, so the compiler may not vectorise it without permission to "
     "reorder the additions. Give it independent accumulators:\n\n```cpp\nfloat sum_squares(const std::vector<float>& v) "
     "{\n    float a[8] = {};\n    std::size_t i = 0;\n    for (; i + 8 <= v.size(); i += 8)\n"
     "        for (int k = 0; k < 8; ++k) a[k] += v[i + k] * v[i + k];\n    float s = 0;\n"
     "    for (; i < v.size(); ++i) s += v[i] * v[i];\n    for (float x : a) s += x;\n    return s;\n}\n```\n\n"
     "With eight lanes the inner loop maps onto one AVX register. The result can differ from the serial sum in the "
     "last bits because the order of the additions changed."),
    ("I get `TypeError: 'NoneType' object is not subscriptable` from `port = get_config()['port']`. Why?",
     "`get_config()` returned `None`, most likely because it has a path that ends without a `return`, for example "
     "when the config file is missing. Make the failure explicit:\n\n```python\ndef get_config(path=\"config.json\"):\n"
     "    if not os.path.exists(path):\n        raise FileNotFoundError(f\"config file not found: {path}\")\n"
     "    with open(path, encoding=\"utf-8\") as fh:\n        return json.load(fh)\n```\n\nThen the error names the "
     "real cause instead of failing later at the subscript."),
    ("Implement a fixed-capacity ring buffer class template in C++ with push, pop and size.",
     "```cpp\n#include <array>\n#include <cstddef>\n#include <optional>\n\ntemplate <class T, std::size_t N>\n"
     "class RingBuffer {\npublic:\n    bool push(const T& v) {\n        if (count_ == N) return false;\n"
     "        data_[(head_ + count_) % N] = v;\n        ++count_;\n        return true;\n    }\n"
     "    std::optional<T> pop() {\n        if (count_ == 0) return std::nullopt;\n        T v = data_[head_];\n"
     "        head_ = (head_ + 1) % N;\n        --count_;\n        return v;\n    }\n"
     "    std::size_t size() const { return count_; }\n\nprivate:\n    std::array<T, N> data_{};\n"
     "    std::size_t head_ = 0, count_ = 0;\n};\n```\n\n`push` refuses new items when the buffer is full instead "
     "of overwriting the oldest one; change that branch if you want overwrite semantics."),
    ("Convert this to async/await:\n\n```ts\nfunction load(url: string, done: (err: Error | null, data?: string) => "
     "void) {\n  fetch(url).then(r => r.text()).then(t => done(null, t)).catch(e => done(e));\n}\n```",
     "```ts\nasync function load(url: string): Promise<string> {\n  const response = await fetch(url);\n"
     "  if (!response.ok) {\n    throw new Error(`HTTP ${response.status} for ${url}`);\n  }\n"
     "  return await response.text();\n}\n```\n\nCallers now use `try { const text = await load(url); } catch (e) "
     "{ ... }`. I also added a status check, which the callback version did not have."),
    ("Write a CUDA kernel that computes y = a * x + y for float arrays, and the host code to launch it.",
     "```cpp\n__global__ void saxpy(int n, float a, const float* x, float* y) {\n"
     "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) y[i] = a * x[i] + y[i];\n}\n\n"
     "void run_saxpy(int n, float a, const float* d_x, float* d_y, cudaStream_t stream) {\n"
     "    const int threads = 256;\n    const int blocks = (n + threads - 1) / threads;\n"
     "    saxpy<<<blocks, threads, 0, stream>>>(n, a, d_x, d_y);\n}\n```\n\nThe kernel is memory bound: it reads "
     "8 bytes and writes 4 per element, so its speed is set by the GPU's memory bandwidth, not by the arithmetic."),
]

REVIEW_ASKS = [
    "Review this code. Is there anything wrong or risky in it?",
    "Explain briefly what this file does.",
    "Where would you add tests for this code, and what would they check?",
]
REVIEW_ANSWERS = [
    "The main risk is in the error handling: several calls return a status that is not checked, so a failure would "
    "surface later as a confusing state. I would check each result where it is produced and return early. The rest "
    "reads well; the names say what the values mean, and the loops are bounded by sizes known in advance.",
    "It is a small module with one job. The first part declares the data it works on, the middle part does the "
    "work in a few functions that each handle one case, and the end wires those functions into the caller's flow. "
    "Nothing here allocates in a loop, so it should be cheap to call often.",
    "I would test the boundaries first: empty input, one element, and the largest size the code accepts. Then one "
    "test per error path, checking that it reports the error instead of continuing. Each test should run in well "
    "under a second and print what it checked.",
]

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file of the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace root."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace one exact text in a file with another.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace root."},
            "old_text": {"type": "string", "description": "The text to replace; it must occur once."},
            "new_text": {"type": "string", "description": "The replacement."}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "run_command", "description": "Run a shell command in the workspace and return its output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command line."}},
            "required": ["command"]}}},
]


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def head_tokens(tok, text, n):
    ids = tok.encode(text)
    return ids[:n]


def excerpt(tok, path, n):
    return tok.decode(head_tokens(tok, read_text(path), n))


def chat_documents(tok, folder, review_files, tool_files):
    docs = []
    for q, a in QA:
        docs.append(R.render_chat(folder, [{"role": "system", "content": SYSTEM_CODER}, {"role": "user", "content": q},
                                           {"role": "assistant", "content": a}], add_generation_prompt=False))
    for k, path in enumerate(review_files):
        lang = {".py": "python", ".ts": "ts"}.get(os.path.splitext(path)[1], "cpp")
        code = excerpt(tok, path, 450)
        msg = f"{REVIEW_ASKS[k % len(REVIEW_ASKS)]}\n\n```{lang}\n{code}\n```"
        docs.append(R.render_chat(folder, [{"role": "system", "content": SYSTEM_CODER}, {"role": "user", "content": msg},
                                           {"role": "assistant", "content": REVIEW_ANSWERS[k % len(REVIEW_ANSWERS)]}],
                                  add_generation_prompt=False))
    for path, rel in tool_files:
        content = excerpt(tok, path, 600)
        msgs = [
            {"role": "system", "content": "You are a coding agent working in the user's repository."},
            {"role": "user", "content": f"The build fails with a warning treated as an error in {rel}. Find the "
                                        f"cause and fix it."},
            {"role": "assistant", "content": "I will read the file first.",
             "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": rel}}}]},
            {"role": "tool", "content": content},
            {"role": "assistant", "content": "The file itself looks consistent; I will run the build to see the exact "
                                             "warning.",
             "tool_calls": [{"type": "function", "function": {"name": "run_command",
                                                               "arguments": {"command": "build.cmd main all"}}}]},
            {"role": "tool", "content": f"{rel}(42): error C2220: the following warning is treated as an error\n"
                                        f"{rel}(42): warning C4244: 'initializing': conversion from 'double' to "
                                        f"'float', possible loss of data"},
            {"role": "assistant", "content": "Line 42 initialises a float from a double expression. Making the "
                                             "literal a float removes the conversion.",
             "tool_calls": [{"type": "function", "function": {"name": "edit_file", "arguments": {
                 "path": rel, "old_text": "float scale = 1.0 / n;", "new_text": "float scale = 1.0f / n;"}}}]},
            {"role": "tool", "content": "ok: 1 replacement"},
            {"role": "assistant", "content": "Fixed: the initialiser now divides a float literal, so no double is "
                                             "converted to float and the warning is gone."},
        ]
        docs.append(R.render_chat(folder, msgs, tools=TOOLS, add_generation_prompt=False))
    return docs


# --------------------------------------------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------------------------------------------

def files_under(root, subdirs, exts, exclude=("third_party", "node_modules", "build", "fixtures")):
    out = []
    for sub in subdirs:
        base = os.path.join(root, sub)
        if os.path.isfile(base):
            out.append(base)
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in exclude)
            for f in sorted(filenames):
                if os.path.splitext(f)[1] in exts and os.path.getsize(os.path.join(dirpath, f)) > 1500:
                    out.append(os.path.join(dirpath, f))
    return out


def pack(tok, docs, n_tokens):
    """Token ids of the documents one after another (separated by a blank line) up to n_tokens."""
    ids = []
    used = []
    for name, text in docs:
        if len(ids) >= n_tokens:
            break
        piece = tok.encode(text + "\n\n")
        ids.extend(piece[:n_tokens - len(ids)].tolist())
        used.append(name)
    return np.array(ids, np.int64), used


def build_corpus(tok, folder, chunk):
    rnd = random.Random(20261221)

    def pick(paths, k=None):
        paths = list(paths)
        rnd.shuffle(paths)
        return paths if k is None else paths[:k]

    def source_docs(paths):
        for p in paths:
            rel = os.path.relpath(p, REPO if p.startswith(REPO) else LLAMA).replace("\\", "/")
            yield rel, tok.decode(head_tokens(tok, read_text(p), FILE_TOKENS))

    cpp_own = files_under(REPO, ["src"], {".cpp", ".h", ".cu", ".cuh"})
    cpp_llama = files_under(LLAMA, ["src", "common"], {".cpp", ".h"})
    py = (files_under(REPO, ["tools"], {".py"}, exclude=("ref",)) +
          files_under(LLAMA, ["gguf-py/gguf", "convert_hf_to_gguf.py", "conversion"], {".py"}))
    ts = files_under(LLAMA, ["ui/apps/chat/src"], {".ts"})
    prose = ([os.path.join(REPO, "README.md")] + files_under(REPO, ["docs"], {".md"}) +
             files_under(LLAMA, ["docs"], {".md"}))
    chunks = []
    plan = [("C++/CUDA (this repository, src/)", list(source_docs(pick(cpp_own)))),
            ("C++ (llama.cpp src/, common/)", list(source_docs(pick(cpp_llama, 20)))),
            ("Python (tools/, llama.cpp gguf-py, converter)", list(source_docs(pick(py, 20)))),
            ("TypeScript (llama.cpp ui/apps/chat)", list(source_docs(pick(ts, 20))))]
    review = pick(cpp_own, 2) + pick(py, 1) + pick(ts, 1) + pick(cpp_llama, 2)
    tool_files = [(p, os.path.relpath(p, REPO).replace("\\", "/")) for p in pick(cpp_own, 3)]
    chat = chat_documents(tok, folder, review, tool_files)
    chat_docs = [(f"conversation {k}", d) for k, d in enumerate(chat)]
    prose_docs = []
    for p in pick(prose, 12):
        rel = os.path.relpath(p, REPO if p.startswith(REPO) else LLAMA).replace("\\", "/")
        prose_docs.append((rel, tok.decode(head_tokens(tok, read_text(p), FILE_TOKENS))))
    for name, docs in plan:
        ids, used = pack(tok, docs, chunk)
        chunks.append((name, ids, used))
    # The conversations fill three chunks; the template writes every special token, the documents end with
    # <|im_end|>\n so they are joined without a separator.
    chat_ids = np.concatenate([tok.encode(d) for _, d in chat_docs])
    for k in range(3):
        part = chat_ids[k * chunk:(k + 1) * chunk]
        if len(part):
            chunks.append((f"chat-formatted coding conversations, part {k + 1}", part, [n for n, _ in chat_docs]))
    ids, used = pack(tok, prose_docs, chunk)
    chunks.append(("English prose (Markdown documentation)", ids, used))
    return chunks


# --------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------

def skew(counts):
    c = np.sort(np.asarray(counts, np.float64))[::-1]
    total = c.sum()
    cum = np.cumsum(c) / total
    n = len(c)
    return {"top25pct_share": float(c[:n // 4].sum() / total),          # 32 of 128 experts
            "top40pct_share": float(c[:int(0.4 * n)].sum() / total),    # 51 of 128 experts
            "experts_for_50pct": int(np.searchsorted(cum, 0.5) + 1),
            "experts_for_80pct": int(np.searchsorted(cum, 0.8) + 1),
            "experts_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
            "never_chosen": int(np.sum(c == 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--dry", action="store_true", help="build and describe the corpus only")
    args = ap.parse_args()

    t_start = time.perf_counter()
    m = R.Model(expert_cache_gb=0)
    c = m.cfg
    tok = R.TextTokenizer(m.folder)
    chunks = build_corpus(tok, m.folder, args.chunk)
    n_tok = sum(len(ids) for _, ids, _ in chunks)
    for name, ids, used in chunks:
        print(f"{len(ids):5d} tokens  {name}  ({len(used)} documents)")
    print(f"{n_tok} tokens in {len(chunks)} chunks", flush=True)
    if args.dry:
        return 0

    L = len(c.moe_layers)
    counts = np.zeros((L, c.n_experts), np.int64)
    wsum = np.zeros((L, c.n_experts), np.float64)
    per_chunk = np.zeros((len(chunks), L, c.n_experts), np.int64)
    idx = {li: j for j, li in enumerate(c.moe_layers)}

    def hook(i, kind, us, outs, xs, routing):
        if routing is None:
            return
        j = idx[i]
        for k, (ids, wts) in enumerate(zip(*routing)):
            np.add.at(counts[j], ids.ravel(), 1)
            np.add.at(wsum[j], ids.ravel(), wts.ravel().astype(np.float64))
            np.add.at(per_chunk[k, j], ids.ravel(), 1)
        print(f"  layer {i:2d} routed, {time.perf_counter() - t_start:.0f} s", flush=True)

    seqs = [ids for _, ids, _ in chunks]
    t0 = time.perf_counter()
    m.forward(seqs, [R.State(c) for _ in seqs], hook=hook, scan="chunked")
    t_fwd = time.perf_counter() - t0

    sk = [skew(counts[j]) for j in range(L)]
    sk_w = [skew(wsum[j]) for j in range(L)]
    # Stability of the hot set across content: overlap of the top 32 of the code/chat chunks with the prose chunk.
    prose_k = len(chunks) - 1
    overlap = []
    for j in range(L):
        top_code = set(np.argsort(-per_chunk[:prose_k, j].sum(0), kind="stable")[:32])
        top_prose = set(np.argsort(-per_chunk[prose_k, j], kind="stable")[:32])
        overlap.append(len(top_code & top_prose))

    stats = {
        "counts": counts.tolist(),
        "moe_layer_ids": c.moe_layers,
        "weight_sums": [[round(float(v), 6) for v in row] for row in wsum],
        "tokens": int(n_tok),
        "choices_per_token": c.top_k,
        "n_experts": c.n_experts,
        "skew_by_count": sk,
        "skew_by_weight_sum": sk_w,
        "mean_skew_by_count": {k: float(np.mean([s[k] for s in sk])) for k in sk[0]},
        "top32_overlap_code_chat_vs_prose": overlap,
        "per_chunk_counts": per_chunk.tolist(),
        "chunks": [{"what": name, "tokens": int(len(ids)), "documents": used} for name, ids, used in chunks],
        "how": "tools/ref/cascade_routing.py: numpy reference, float32, W4A16, chunked Mamba scan; each chunk from a "
               "fresh state; counts[j][e] = number of (token, slot) choices of expert e in MoE layer moe_layer_ids[j] "
               "(each token chooses 6); weight_sums[j][e] = sum of the routing weights (sigmoid / sum x 2.5) of those "
               "choices.",
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.join(args.out, "routing"), exist_ok=True)
    with open(os.path.join(args.out, "routing_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    corpus = np.concatenate(seqs).astype(np.int32)
    offsets = np.cumsum([0] + [len(s) for s in seqs]).astype(np.int32)
    corpus.tofile(os.path.join(args.out, "routing", "corpus_ids.i32"))
    offsets.tofile(os.path.join(args.out, "routing", "chunk_offsets.i32"))

    mpath = os.path.join(args.out, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as fh:
            man = json.load(fh)
        man["files"] = [f for f in man["files"] if not f["file"].startswith("routing")]
        man["files"] += [
            {"file": "routing_stats.json", "dtype": "json", "shape": [],
             "meaning": "expert choice counts and routing weight sums per MoE layer over the calibration corpus "
                        "(counts: 23 lists of 128 in model order, layers moe_layer_ids), with skew numbers"},
            {"file": "routing/corpus_ids.i32", "dtype": "int32", "shape": [int(len(corpus))], "bytes": int(corpus.nbytes),
             "meaning": "the calibration corpus as token ids, chunks one after another"},
            {"file": "routing/chunk_offsets.i32", "dtype": "int32", "shape": [int(len(offsets))],
             "bytes": int(offsets.nbytes),
             "meaning": "chunk k is corpus_ids[offsets[k]:offsets[k+1]]; each chunk runs from a fresh state"}]
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(man, fh, indent=1, ensure_ascii=False)

    print(f"forward {t_fwd:.0f} s, total {time.perf_counter() - t_start:.0f} s, layer time "
          f"{ {k: round(v, 1) for k, v in m.times.items()} }")
    print("layer  top25%  top40%  n50  n80  n90  never  top32-overlap(code/chat vs prose)")
    for j, li in enumerate(c.moe_layers):
        s = sk[j]
        print(f"{li:5d}  {s['top25pct_share']:.3f}   {s['top40pct_share']:.3f}  {s['experts_for_50pct']:4d} "
              f"{s['experts_for_80pct']:4d} {s['experts_for_90pct']:4d}  {s['never_chosen']:5d}  {overlap[j]:3d}")
    ms = stats["mean_skew_by_count"]
    print(f"mean   {ms['top25pct_share']:.3f}   {ms['top40pct_share']:.3f}  {ms['experts_for_50pct']:4.1f} "
          f"{ms['experts_for_80pct']:4.1f} {ms['experts_for_90pct']:4.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
