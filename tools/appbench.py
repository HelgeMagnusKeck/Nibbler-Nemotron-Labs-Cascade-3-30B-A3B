# The Nibbler app's benchmark without the app: the same tests (Nibbler-App src/server/Benchmark.cpp: the 15 writing
# tests, the 6 prose tests, the 10 files with line numbers, prefill at the 10 context steps 4K-1M, the 4 time to first
# token tests, the agent's 5 turns, 1/2/4/8 at once, or with --atonce the counts the app offers a server that takes
# more, such as 1,2,4,8,16,32 at 32 requests at once; atonce sends the C# new code request n times, atonce-distinct n
# different coding requests at the same counts, request i the app's task i (atOnceTasks, a line each), as the app's
# "n at once, different requests"), the same request bodies, and the same figures: the server's own
# timings where it sends them (llama-server, Basalt, Nibbler), else tokens from usage over the time from the first text
# chunk to the last (TensorFold), less the first chunk's share. The requests sent at the same moment have seeds of their
# own, 42, 43, 44, ... in the order sent. The time to first token runs from the request sent to its first text chunk
# (thinking, answer or tool call), else to the first timings of a written token. Tests run one after another with a
# pause between. The sample texts are read from the app's src/server/BenchmarkSamples.cpp and BenchmarkAgent.cpp by
# name (cpp, csharp, javascript, proseSource, atOnceTasks, agent...), so a sample the app adds does not break this
# script; --list checks the test names and the agent's constants against the app's Benchmark.cpp and sends nothing.
# Usage: python -I tools\appbench.py <Nibbler-App folder> <port> <out.json>
#        [groups: write,prose,numbered,read,ttft,agent,atonce,atonce-distinct] [pause s]
#        [read steps in K, default 4,8,16,32,64,128,192,256,512,1024] [--atonce 1,2,4,8,16,32]
#        python -I tools\appbench.py <Nibbler-App folder> --list
import argparse, json, re, sys, time, random, threading, urllib.request

GROUPS = ("write", "prose", "numbered", "read", "ttft", "agent", "atonce", "atonce-distinct")
ap = argparse.ArgumentParser(description="The Nibbler app's benchmark tests, sent by a script (see the file's head).")
ap.add_argument("app", help="the Nibbler-App folder (its src/server/BenchmarkSamples.cpp, BenchmarkAgent.cpp and "
                "Benchmark.cpp)")
ap.add_argument("port", nargs="?", type=int, help="the server's port on 127.0.0.1")
ap.add_argument("out", nargs="?", help="the results as JSON (written after every test)")
ap.add_argument("groups", nargs="?", default=",".join(GROUPS),
                help="the groups to run, joined with commas (default %s)" % ",".join(GROUPS))
ap.add_argument("pause", nargs="?", type=float, default=5.0, help="seconds between tests (default 5; reads 30 at least)")
ap.add_argument("steps", nargs="?", default="4,8,16,32,64,128,192,256,512,1024",
                help="the read steps in K, joined with commas")
ap.add_argument("--atonce", default="1,2,4,8",
                help="the counts of requests sent at once, joined with commas (default 1,2,4,8, the app's with 8 "
                "requests at once; it offers 16 and 32 too where the server takes 32: start that server with 32 slots)")
ap.add_argument("--list", action="store_true",
                help="print the tests and their prompt sizes, check the names against the app's, send nothing")
args = ap.parse_args()
if not args.list and (args.port is None or args.out is None):
    ap.error("a port and an output file are needed (or --list)")
try:
    AT_ONCE = [int(x) for x in args.atonce.split(",") if x.strip()]
except ValueError:
    AT_ONCE = []
if not AT_ONCE or any(n < 1 or n > 32 for n in AT_ONCE):
    ap.error("--atonce: counts from 1 to 32, joined with commas")
app, port, out, pause = args.app, args.port, args.out, args.pause
groups = [g.strip() for g in args.groups.split(",") if g.strip()]
unknown = [g for g in groups if g not in GROUPS]
if unknown:
    ap.error("unknown group(s): %s (%s)" % (", ".join(unknown), ", ".join(GROUPS)))

# The samples by the name of the function that returns each: const char* <name>() { return R"sample(...)sample"; }
samples = {}
for source in ("BenchmarkSamples.cpp", "BenchmarkAgent.cpp"):
    text = open(app + "/src/server/" + source, encoding="utf-8").read()
    samples.update({name: body.replace("\r", "") for name, body in
                    re.findall(r'const char\*\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', text, re.S)})
AGENT_TEXTS = ("agentInstructions", "agentConventions", "agentPractice", "agentDetails", "agentProject",
               "agentSearchNote", "agentTestFile", "agentTools", "agentTask", "agentEditDone", "agentBuildFailed", "agentTestsPassed")
needed = ("cpp", "csharp", "javascript", "proseSource") + AGENT_TEXTS
if "atonce-distinct" in groups and "atOnceTasks" not in samples and args.groups == ",".join(GROUPS):
    # Only by default: an app from before its different requests has no atOnceTasks.
    print("appbench: %s has no atOnceTasks yet, atonce-distinct left out" % app, file=sys.stderr)
    groups.remove("atonce-distinct")
if "atonce-distinct" in groups:
    needed += ("atOnceTasks",)
missing = [n for n in needed if n not in samples]
if missing:
    sys.exit("appbench: %s/src/server has no sample %s (it has: %s)"
             % (app, ", ".join(missing), ", ".join(samples) or "none"))
cpp, cs, js, prose_source = samples["cpp"], samples["csharp"], samples["javascript"], samples["proseSource"]
# The tests at once with different requests (the app's "n at once, different requests"): its coding tasks, a line
# each; request i of n sends task i.
at_once_tasks = [line for line in samples.get("atOnceTasks", "").split("\n") if line.strip()]
if "atonce-distinct" in groups and len(at_once_tasks) < max(AT_ONCE):
    sys.exit("appbench: the app's atOnceTasks has %d tasks, --atonce asks for %d" % (len(at_once_tasks), max(AT_ONCE)))

def fenced(lang, code): return "```" + lang + "\n" + code + "\n```\n\n"

def code_text(tokens):
    code = cpp + "\n" + cs + "\n" + js
    chars = tokens * 38 // 10
    t = code
    while len(t) < chars:
        t = t + "\n" + t
    return t[:chars]

def code_prompt(tokens): return code_text(tokens) + "\n\nSay OK."

cs_new = ("Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL "
          "(TimeProvider). Include XML doc comments, then a few xUnit tests.")
W = []  # (name, max_tokens, prompt, think)
W.append(("C++ new code", 1536, "Write a header-only C++20 class template: a thread-safe LRU cache whose entries "
          "also expire after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.", False))
W.append(("C# new code", 1536, cs_new, False))
W.append(("JS new code", 1536, "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also "
          "expire after a TTL, with getOrLoad(key, loader) that runs the loader only once for concurrent calls. "
          "Include JSDoc comments, then a few node:test tests.", False))
W.append(("C++ rewrite file", 4096, fenced("cpp", cpp) + "Return the complete header, unchanged except that the "
          "class TextIndex is renamed to Bm25Index. Output only the code.", False))
W.append(("C# rewrite file", 4096, fenced("csharp", cs) + "Return the complete file, unchanged except that the "
          "namespace is Shop.Ordering and every exception message is in German. Output only the code.", False))
W.append(("JS rewrite file", 4096, fenced("js", js) + "Return the complete file, unchanged except that the class "
          "Inventory is renamed to StockLedger and every error message is in German. Output only the code.", False))
W.append(("C++ code edit", 4096, fenced("cpp", cpp) + "Change this header: add a method remove_document(std::size_t "
          "doc_id) that takes the document out of the postings and the length total (keep the ids of the others: a "
          "removed document keeps its slot with length 0, and document_count() counts only the live ones), and give "
          "search() a parameter double min_score = 0.0 after limit that drops weaker hits. Return the complete "
          "updated header. Output only the code.", False))
W.append(("C# code edit", 4096, fenced("csharp", cs) + "Change this file: add a method RemoveLine(string sku) to "
          "Order that only works on draft orders and throws KeyNotFoundException for an unknown SKU; in AddLine, "
          "reject an empty SKU and a quantity above 1000 with clear messages; give OrderService an "
          "ILogger<OrderService> (Microsoft.Extensions.Logging, a third constructor parameter) and log the submitted "
          "order with its total and discount in SubmitAsync. Return the complete updated file. Output only the "
          "code.", False))
W.append(("JS code edit", 4096, fenced("js", js) + "Change this file: add a method extend(id, extraMs) to Inventory "
          "that moves a reservation's expiry back (extraMs a positive integer, InventoryError UNKNOWN_RESERVATION for "
          "an unknown or expired one, emits 'extended'); let reserve take an optional third argument { ttlMs } that "
          "overrides the default lifetime; and give the constructor an optional logger (default: none) that "
          "#expireReservations uses to log every expired reservation. Return the complete updated file. Output only "
          "the code.", False))
W.append(("C++ write tests", 3072, fenced("cpp", cpp) + "Write GoogleTest tests for TextIndex (adding documents, "
          "ranking, the limit, empty and unknown queries, tokenizing). Output only the test file.", False))
W.append(("C# write tests", 3072, fenced("csharp", cs) + "Write xUnit tests for Order and DiscountPolicy (state "
          "transitions, validation, discounts). Output only the test file.", False))
W.append(("JS write tests", 3072, fenced("js", js) + "Write node:test tests for Inventory (adding stock, "
          "reservations, expiry with a fake clock, validation, events). Output only the test file.", False))
W.append(("C++ think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in C++20 "
          "with try_push/try_pop and correct memory ordering. Explain the memory ordering briefly, then give the "
          "code.", True))
W.append(("C# think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in C# 12 "
          "with TryEnqueue/TryDequeue and correct memory ordering (Volatile, Interlocked). Explain the memory "
          "ordering briefly, then give the code.", True))
W.append(("JS think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in "
          "JavaScript over a SharedArrayBuffer shared by the main thread and a worker, with tryPush/tryPop and "
          "correct memory ordering (Atomics). Explain the memory ordering briefly, then give the code.", True))

# The prose tests (the app's BenchmarkGroup::Prose: tools/prosebench.py's tasks, texts and limits)
P = []  # (name, max_tokens, prompt)
P.append(("Short story", 1200, "Write a short story of about 800 words about a lighthouse keeper who finds a message "
          "in a bottle that is addressed to them. Literary style, no title."))
P.append(("Essay", 1200, "Write an essay of about 800 words on why cities should plant more trees. Use clear "
          "paragraphs and a short conclusion."))
P.append(("Explain", 1000, "Explain to a curious 14-year-old how a refrigerator keeps food cold. About 600 words, "
          "friendly tone, no bullet lists."))
P.append(("Letter", 800, "Write a polite but firm letter to a landlord asking for a broken heating system to be "
          "repaired within a week. About 400 words."))
P.append(("Rewrite prose", 1200, "Rewrite the following text in the present tense, keep everything else the same:\n\n"
          + prose_source))
P.append(("Translate", 1200, "Translate the following text into German:\n\n" + prose_source))

# The files with line numbers (the app's BenchmarkGroup::Numbered: tools/numbered_replay.py's cases on the C++
# sample): its lines numbered as cat -n numbers them, behind an arrow, a colon or a bar, or as it is; back whole with
# one name changed, or only two of its functions, changed.
def numbered_view(f, numbers):
    if numbers is None:
        return f + "\n"
    fmt = {"catn": "%6d\t", "arrow": "%6d\u2192", "colon": "%d: ", "bar": "%4d | "}[numbers]
    return "".join(fmt % (i + 1) + line + "\n" for i, line in enumerate(f.split("\n")))

def numbered_prompt(numbers, rewrite):
    bare = ", without the line numbers" if numbers else ""
    p = ("This is include/search/text_index.h as the read tool shows it" + (", with line numbers" if numbers else "")
         + ":\n\n" + numbered_view(cpp, numbers) + "\n")
    if rewrite:
        return p + ("Rename `doc_lengths_` to `lengths_` everywhere in this file. Reply with the whole new file in one "
                    "```cpp block" + bare + ", and nothing else.")
    return p + ("Change only the functions `search` and `document_count`: in `search`, rename `avg_length` to "
                "`mean_length` and return an empty list at once when `limit` is 0; make `document_count` count only "
                "the documents whose length is above 0. Reply with only those two functions as changed, in one ```cpp "
                "block" + bare + ", and nothing else.")

N = []  # (name, max_tokens, prompt)
for rewrite in (True, False):
    for label, numbers in (("cat -n", "catn"), ("arrow", "arrow"), ("colon", "colon"), ("bar", "bar"), ("no", None)):
        N.append(("%s, %s numbers" % ("Rewrite" if rewrite else "Edit", label), 4096, numbered_prompt(numbers, rewrite)))

# The time to first token (the app's BenchmarkGroup::FirstToken): a few tokens each, every prompt with a new mark.
# (name, max_tokens, prompts sent at once, next turn)
F = [("Short prompt, cold", 8, ["In one sentence: what does a mutex protect against?"], None),
     ("Next turn, cached", 32, [code_text(16 * 970) + "\n\nWhich class in this code ranks documents for a query? "
                                "Answer in one line."], "And which class reserves stock? Answer in one line."),
     ("Long prompt, cold", 8, [code_prompt(32 * 970)], None),
     ("Four prompts at once", 8, [code_prompt(k * 970) for k in (1, 4, 8, 16)], None)]
NEXT_TURN_TOKENS = 16

# The agent's turns (the app's BenchmarkGroup::Agent): a coding agent's session, request by request, its tool calls
# scripted; each step the one before with the next call and the tool's answer, the cache on, one session mark.
AGENT_STEPS = ["Step 1: the task", "Step 2: the file read", "Step 3: the edit made", "Step 4: a build error",
               "Step 5: the tests pass"]
AGENT_MAX_TOKENS = [256, 1024, 256, 256, 384]
AGENT_PATH = "include/search/text_index.h"
AGENT_BUILD = "cmake --build build -j 8 && ctest --test-dir build --output-on-failure"
agent_tools = json.loads(samples["agentTools"])

def agent_system(session):
    return ("Session " + session + ".\n\n" + samples["agentInstructions"] + "\n" + samples["agentConventions"] + "\n"
            + samples["agentPractice"] + "\n" + samples["agentDetails"] + "\n" + samples["agentProject"] + "\n"
            + samples["agentSearchNote"] + "\n# Files open in the editor\n\ntests/text_index_test.cpp\n\n```cpp\n"
            + samples["agentTestFile"] + "```\n\nservices/Orders/Orders.cs\n\n```csharp\n" + cs
            + "\n```\n\nweb/inventory.js\n\n```js\n" + js + "\n```\n")

def agent_old_search():
    a = cpp.find("    std::vector<Hit> search(")
    b = cpp.find("\n\n    std::size_t document_count()")
    return cpp[a:b] if a >= 0 and b >= 0 else ""

def agent_new_search():
    code = agent_old_search().replace("std::size_t limit = 10) const {\n", "std::size_t limit = 10, double min_score = "
                                      "0.0) const {\n        if (limit == 0) return {};\n", 1)
    return code.replace("        for (const auto& [doc, score] : scores) hits.push_back({doc, score});\n",
                        "        for (const auto& [doc, score] : scores) {\n"
                        "            if (score >= min_score) hits.push_back({doc, score});\n        }\n", 1)

def tool_call(cid, name, arguments):
    # Arguments as JSON text, keys sorted and without spaces, as the app's JSON library writes them.
    text = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": text}}]}

def tool_answer(cid, content): return {"role": "tool", "tool_call_id": cid, "content": content}

def agent_messages(step, session):
    m = [{"role": "system", "content": agent_system(session)}, {"role": "user", "content": samples["agentTask"]}]
    done = samples["agentEditDone"]
    if step >= 1:
        m += [tool_call("call_1", "read_file", {"path": AGENT_PATH}),
              tool_answer("call_1", numbered_view(cpp, "catn"))]
    if step >= 2:
        m += [tool_call("call_2", "edit_file", {"path": AGENT_PATH, "old_string": agent_old_search(),
                                                "new_string": agent_new_search()}),
              tool_answer("call_2", done)]
    if step >= 3:
        m += [tool_call("call_3", "run_command", {"command": AGENT_BUILD}),
              tool_answer("call_3", samples["agentBuildFailed"])]
    if step >= 4:
        m += [tool_call("call_4", "edit_file", {"path": AGENT_PATH, "old_string": "#include <cctype>\n",
                                                "new_string": "#include <cctype>\n#include <cmath>\n"}),
              tool_answer("call_4", done),
              tool_call("call_5", "run_command", {"command": AGENT_BUILD}),
              tool_answer("call_5", samples["agentTestsPassed"])]
    return m

def mark(): return "%012x" % random.getrandbits(48)

def chat_body(messages, max_tokens, seed, cache, think):
    body = {"messages": messages, "max_tokens": max_tokens, "seed": seed, "cache_prompt": cache, "stream": True,
            "timings_per_token": True, "return_progress": True, "stream_options": {"include_usage": True}}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body

def send(body, res):
    # Keys sorted, as the app's JSON library keeps them: the tools' schemas reach the prompt in that order.
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body, sort_keys=True).encode(),
                                 headers={"Content-Type": "application/json"})
    sent = time.perf_counter()
    timings = None; first = last = None; chunks = 0; usage = None; tf = None; spec = None; err = None
    timed_at = None; cache_n = None; answer = ""
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d: err = str(d["error"]); continue
                t = d.get("timings")
                if t and t.get("predicted_n", 0) > 0:
                    timings = t
                    if timed_at is None: timed_at = time.perf_counter()
                if t and "cache_n" in t: cache_n = t["cache_n"]
                ch = d.get("choices") or []
                if ch:
                    dl = ch[0].get("delta") or {}
                    calls = "".join(((c.get("function") or {}).get("name") or "")
                                    + ((c.get("function") or {}).get("arguments") or "")
                                    for c in (dl.get("tool_calls") or []))
                    answer += dl.get("content") or ""
                    if (dl.get("content") or "") + (dl.get("reasoning_content") or "") + calls:
                        now = time.perf_counter()
                        if first is None: first = now
                        last = now; chunks += 1
                if d.get("usage"): usage = d["usage"]
                if d.get("tensorfold"): tf = d["tensorfold"]
                if d.get("speculative"): spec = d["speculative"]
    except Exception as e:
        err = repr(e)
    end = time.perf_counter()
    o = {"error": err, "seconds": end - sent, "answer": answer}
    at = first if first is not None else timed_at
    if at is not None: o["ttft_ms"] = (at - sent) * 1000.0
    if timings:
        o.update(tokens=timings["predicted_n"], write=timings.get("predicted_per_second"),
                 prompt=timings.get("prompt_n"), read=timings.get("prompt_per_second"),
                 drafted=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"), cached=cache_n)
    elif usage:
        toks = usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        prompt_n = usage.get("prompt_tokens", 0) - cached
        span = (last - first) if first is not None else 0
        o.update(tokens=toks, write=toks * (chunks - 1) / chunks / span if span > 0 and chunks > 1 else None,
                 prompt=prompt_n, cached=cached)
        pf = tf.get("prefill_seconds") if tf else None
        secs = pf if pf and pf > 0 else (first - sent if first is not None else None)
        o["read"] = prompt_n / secs if secs else None
        if tf: o["own"] = tf
        if spec: o.update(drafted=spec.get("drafted"), accepted=spec.get("accepted"))
    res.append(o)

def send_all(bodies):
    # Sent at the same moment, a thread each; the results in the order sent.
    res = [[] for _ in bodies]
    th = [threading.Thread(target=send, args=(b, res[i])) for i, b in enumerate(bodies)]
    for t in th: t.start()
    for t in th: t.join()
    return [r[0] for r in res]

def run(name, max_tokens, prompt, think=False, n=1, reading=False, prompts=None):
    t0 = time.perf_counter()
    # Each request at a seed of its own: 42, 43, 44, ... in the order sent; with `prompts`, request i sends prompts[i].
    own = [prompts[i] if prompts else prompt for i in range(n)]
    res = send_all([chat_body([{"role": "user", "content": ("Run %s.\n\n" % mark() + p) if reading else p}],
                              max_tokens, 42 + i, False, think) for i, p in enumerate(own)])
    secs = time.perf_counter() - t0
    for r in res: r.pop("answer", None)
    ok = [r for r in res if r.get("tokens") is not None]
    rec = {"name": name, "runs": res}
    if ok:
        rec["write"] = sum(r["write"] or 0 for r in ok) / len(ok)
        rec["read"] = ok[0].get("read"); rec["prompt"] = ok[0].get("prompt")
        rec["tokens"] = sum(r["tokens"] for r in ok)
        drafted = sum(r.get("drafted") or 0 for r in ok)
        if drafted: rec["accepted"] = sum(r.get("accepted") or 0 for r in ok) / drafted
        if n > 1 or " at once" in name: rec["together"] = rec["tokens"] / secs
    errs = [r["error"] for r in res if r["error"]]
    if errs: rec["errors"] = errs
    fig = rec.get("together") if "together" in rec else rec.get("read") if reading else rec.get("write")
    print("%-24s %9s  %s" % (name, "%.1f" % fig if fig else "-",
          ("tokens %s" % rec.get("tokens")) + (("  prompt %s" % rec.get("prompt")) if reading else "")
          + (("  drafts %.0f%%" % (100 * rec["accepted"])) if "accepted" in rec and not reading else "")
          + (("  ERR %s" % errs[0][:120]) if errs else "")), flush=True)
    return rec

def median(v):
    v = sorted(v)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2

def run_ttft(name, max_tokens, prompts, next_turn):
    t0 = time.perf_counter()
    if next_turn is None:
        # Read fresh, each prompt with a new mark and the cache off, at seeds of their own.
        res = send_all([chat_body([{"role": "user", "content": "Run %s.\n\n" % mark() + p}], max_tokens, 42 + i,
                                  False, False) for i, p in enumerate(prompts)])
    else:
        # A conversation: its first turn read fresh and kept, then the next turn, which goes on from it.
        messages = [{"role": "user", "content": "Run %s.\n\n" % mark() + prompts[0]}]
        res = send_all([chat_body(messages, max_tokens, 42, True, False)])
        if not res[0]["error"]:
            messages = messages + [{"role": "assistant", "content": res[0]["answer"]},
                                   {"role": "user", "content": next_turn}]
            res += send_all([chat_body(messages, NEXT_TURN_TOKENS, 42, True, False)])
    secs = time.perf_counter() - t0
    for r in res: r.pop("answer", None)
    rec = {"name": name, "runs": res, "seconds": secs}
    errs = [r["error"] for r in res if r["error"]]
    if errs: rec["errors"] = errs
    each = [r.get("ttft_ms") for r in res]
    if not errs and all(x is not None for x in each):
        rec["ttfts"] = each
        rec["ttft_ms"] = each[-1] if next_turn is not None else median(each)
        rec["prompt"] = res[-1].get("prompt") if len(prompts) == 1 else sum(r.get("prompt") or 0 for r in res)
        rec["cached"] = res[-1].get("cached")
    elif not errs:
        rec["errors"] = ["the server sent no token"]
    print("%-24s %9s  %s" % (name, "%.0f ms" % rec["ttft_ms"] if "ttft_ms" in rec else "-",
          ("each %s ms" % ", ".join("%.0f" % x for x in rec["ttfts"]) if len(rec.get("ttfts", [])) > 1 else "")
          + (("  prompt %s" % rec.get("prompt")) if rec.get("prompt") is not None else "")
          + (("  cached %s" % rec.get("cached")) if rec.get("cached") else "")
          + (("  ERR %s" % rec["errors"][0][:120]) if rec.get("errors") else "")), flush=True)
    return rec

def run_agent(step, session):
    name = AGENT_STEPS[step]
    body = chat_body(agent_messages(step, session), AGENT_MAX_TOKENS[step], 42, True, False)
    body["tools"] = agent_tools
    res = send_all([body])
    r = res[0]; r.pop("answer", None)
    rec = {"name": name, "runs": res, "seconds": r["seconds"]}
    for k in ("ttft_ms", "write", "tokens", "prompt", "cached"):
        if r.get(k) is not None: rec[k] = r[k]
    if r.get("drafted"): rec["accepted"] = (r.get("accepted") or 0) / r["drafted"]
    if r["error"]: rec["errors"] = [r["error"]]
    elif "ttft_ms" not in rec: rec["errors"] = ["the server sent no token"]
    print("%-24s %9s  %s" % (name, "%.0f ms" % rec["ttft_ms"] if "ttft_ms" in rec else "-",
          "write %s  tokens %s  prompt %s  cached %s%s  %.1f s" % (
              "%.1f" % rec["write"] if rec.get("write") else "-", rec.get("tokens"), rec.get("prompt"),
              rec.get("cached"), ("  drafts %.0f%%" % (100 * rec["accepted"])) if "accepted" in rec else "",
              rec["seconds"])
          + (("  ERR %s" % rec["errors"][0][:120]) if rec.get("errors") else "")), flush=True)
    return rec

def read_name(k): return "Read %s tokens of code" % ("1M" if k == 1024 else "%dK" % k)
steps = [int(x) for x in args.steps.split(",") if x.strip()]

if args.list:
    # The names of the app's tests, in its order, against this script's; and the agent's constants
    bench = open(app + "/src/server/Benchmark.cpp", encoding="utf-8").read()
    app_write = re.findall(r'test\(G::Writing,\s*"([^"]+)"', bench)
    app_prose = re.findall(r'\bprose\("([^"]+)"', bench)
    app_numbered = re.findall(r'\bnumbered\("([^"]+)"', bench)
    app_ttft = re.findall(r'\bfirstToken\("([^"]+)"', bench)
    block = re.search(r'const char\* const steps\[kAgentSteps\] = \{(.*?)\};', bench, re.S)
    app_agent = re.findall(r'"([^"]+)"', block.group(1)) if block else []
    limits = re.search(r'kAgentMaxTokens\[kAgentSteps\] = \{([^}]*)\}', bench)
    app_limits = [int(x) for x in limits.group(1).split(",")] if limits else []
    app_path = re.search(r'kAgentPath = "([^"]*)"', bench)
    app_build = re.search(r'kAgentBuild = "([^"]*)"', bench)
    print("samples: " + ", ".join("%s (%d chars)" % (n, len(b)) for n, b in samples.items()))
    for name, mt, p, think in W: print("write    %-24s max %5d  prompt %6d chars%s" % (name, mt, len(p), "  think" if think else ""))
    for name, mt, p in P: print("prose    %-24s max %5d  prompt %6d chars" % (name, mt, len(p)))
    for name, mt, p in N: print("numbered %-24s max %5d  prompt %6d chars" % (name, mt, len(p)))
    for k in steps: print("read     %-24s max %5d  prompt %6d chars" % (read_name(k), 1, len(code_prompt(k * 970))))
    for name, mt, ps, nt in F: print("ttft     %-24s max %5d  prompt %6d chars%s" % (name, mt, max(len(p) for p in ps),
                                     "  %d at once" % len(ps) if len(ps) > 1 else "  next turn" if nt else ""))
    for i, name in enumerate(AGENT_STEPS):
        b = chat_body(agent_messages(i, "000000000000"), AGENT_MAX_TOKENS[i], 42, True, False)
        chars = (sum(len(m["content"] or "") + sum(len(c["function"]["arguments"]) for c in m.get("tool_calls", []))
                     for m in b["messages"]) + len(json.dumps(agent_tools)))
        print("agent    %-24s max %5d  prompt %6d chars, %d messages" % (name, AGENT_MAX_TOKENS[i], chars, len(b["messages"])))
    for n in AT_ONCE: print("atonce   %-24s max %5d  prompt %6d chars" % ("%d at once" % n, 1536, len(cs_new)))
    for n in AT_ONCE if at_once_tasks else []: print("atonce-distinct %-30s max %5d  prompts %4d-%d chars" % (
        "%d at once, different requests" % n, 1536, min(len(p) for p in at_once_tasks[:n]),
        max(len(p) for p in at_once_tasks[:n])))
    ok = True
    # The app's names of the tests at once, and its 32 different tasks.
    for form in ('"%d at once"',) + (('"%d at once, different requests"',) if "atonce-distinct" in groups else ()):
        if form not in bench:
            ok = False
            print("DIFFERENT atonce: the app's Benchmark.cpp has no test %s" % form)
    if "atonce-distinct" in groups and (len(at_once_tasks) != 32 or len(set(at_once_tasks)) != 32):
        ok = False
        print("DIFFERENT atonce-distinct: the app's atOnceTasks has %d tasks, %d different, not 32"
              % (len(at_once_tasks), len(set(at_once_tasks))))
    for what, mine, theirs in (("writing", [x[0] for x in W], app_write), ("prose", [x[0] for x in P], app_prose),
                               ("numbered", [x[0] for x in N], app_numbered), ("ttft", [x[0] for x in F], app_ttft),
                               ("agent", AGENT_STEPS, app_agent), ("agent max_tokens", AGENT_MAX_TOKENS, app_limits),
                               ("agent path", [AGENT_PATH], [app_path.group(1)] if app_path else []),
                               ("agent build", [AGENT_BUILD], [app_build.group(1)] if app_build else [])):
        if mine != theirs:
            ok = False
            print("DIFFERENT %s: the app has %s, this script %s" % (what, theirs, mine))
    if not agent_old_search() or agent_new_search() == agent_old_search():
        ok = False
        print("the agent's edit does not fit the C++ sample any more")
    print("the tests match the app's" if ok else "update this script's tests to the app's Benchmark.cpp")
    sys.exit(0 if ok else 1)

results = []
def save():
    json.dump(results, open(out, "w"), indent=1)
if "write" in groups:
    for name, mt, p, think in W:
        results.append(run(name, mt, p, think)); save(); time.sleep(pause)
if "prose" in groups:
    for name, mt, p in P:
        results.append(run(name, mt, p)); save(); time.sleep(pause)
if "numbered" in groups:
    for name, mt, p in N:
        results.append(run(name, mt, p)); save(); time.sleep(pause)
if "read" in groups:
    for k in steps:   # the app's kCtxSteps in K: prompts of 97 % of each step
        results.append(run(read_name(k), 1, code_prompt(k * 970), reading=True)); save()
        time.sleep(max(pause, 30))   # heat: back-to-back long reads lose 7-10 %
if "ttft" in groups:
    for name, mt, ps, nt in F:
        results.append(run_ttft(name, mt, ps, nt)); save(); time.sleep(pause)
if "agent" in groups:
    # One session for the five steps, one after the other without a pause, as an agent sends them.
    session = mark()
    agent = [run_agent(i, session) for i in range(len(AGENT_STEPS))]
    results.extend(agent); save(); time.sleep(pause)
    later = [r["ttft_ms"] for r in agent[1:] if "ttft_ms" in r]
    print("agent session: %.1f s%s" % (sum(r["seconds"] for r in agent), ", first token of the later steps %.0f ms "
          "on average" % (sum(later) / len(later)) if later else ""))
if "atonce" in groups:
    for n in AT_ONCE:
        results.append(run("%d at once" % n, 1536, cs_new, n=n)); save(); time.sleep(pause)
if "atonce-distinct" in groups:
    for n in AT_ONCE:
        results.append(run("%d at once, different requests" % n, 1536, None, n=n, prompts=at_once_tasks[:n]))
        save(); time.sleep(pause)
for what, tests in (("writing", W), ("prose", P), ("numbered", N)):
    v = [r["write"] for r in results if r["name"] in {x[0] for x in tests} and r.get("write")]
    if v: print("mean of %d %s speeds: %.1f" % (len(v), what, sum(v) / len(v)))
