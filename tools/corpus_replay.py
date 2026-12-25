# corpus_replay.py - lever 12 (docs/LEVERS.md, src/engine/README.md "Copy corpus"): the request patterns the
# cross-request copy corpus is for, against nibbler on port 8096 (never 8085) started twice: without the corpus and
# with --copy-corpus 64. In order: a new file written (the first request, nothing to copy from), the same request again
# (a retry, greedy), the same request sampled with another seed (a retry at T 1), the file written again in a new
# conversation with a changed spec, a subagent's edit asked again by its parent in another conversation, and new code
# unrelated to all of them (the control: the corpus must not cost anything there). Prints per request the tokens,
# rounds, tokens per round, drafts kept / offered, the drafts kept from the corpus (NIBBLER_TRACE's request lines) and
# tok/s as a by-product.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <basalt>\.venv\Scripts\python.exe -Is tools\corpus_replay.py
#        build\<name>\bin\nibbler.exe [on] [off]
# REPLAY_ARGS: nibbler's arguments (default "--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536 --slots 8");
# the second start adds --copy-corpus 64.
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
PORT = 8096
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_ARGS = r"--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536 --slots 8"

sys.path.insert(0, HERE)
from edit_replay import http, start, stop, trace_requests, policy_cpp  # noqa: E402

SPEC = ("Write a Python module `inventory.py` with a dataclass `Item` (sku, name, qty, price) and a class `Inventory` "
        "that keeps items by sku, with methods add(item), remove(sku, qty), total_value(), find(name_part), "
        "to_json() and from_json(text) (a classmethod), each with a short docstring and type hints. Reply with the "
        "module in one ```python block and nothing else.")
SPEC2 = ("We need `inventory.py` again: a dataclass `Item` (sku, name, qty, price) and a class `Inventory` that keeps "
         "items by sku, with add(item), remove(sku, qty), total_value(), find(name_part), to_json() and from_json(text) "
         "(a classmethod), each with a short docstring and type hints, and also a method low_stock(threshold) that "
         "returns the items with qty below the threshold. Reply with the whole module in one ```python block and "
         "nothing else.")


def body(messages, temperature=0.0, seed=42, max_tokens=4000):
    return {"messages": messages, "max_tokens": max_tokens, "seed": seed, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}}


def requests():
    pol = policy_cpp()
    sub = ("You are a subagent. This is src/engine/policy.cpp as the read tool returned it:\n\n```cpp\n" + pol +
           "\n```\n\nReturn the functions `RoundCost::ms` and `RoundCost::observe` with `kOffsetWeight` renamed to "
           "`kBlend`, in one ```cpp block, and nothing else.")
    parent = ("A subagent changed `RoundCost::ms` and `RoundCost::observe` in src/engine/policy.cpp (kOffsetWeight "
              "renamed to kBlend). Its reply was cut off. Write those two functions as they are now, with that rename, "
              "in one ```cpp block, and nothing else. Here is the file before the change:\n\n```cpp\n" + pol + "\n```")
    return [
        ("write a new file (first)", body([{"role": "user", "content": SPEC}], seed=42)),
        ("retry, greedy", body([{"role": "user", "content": SPEC}], seed=42)),
        ("retry, T 1 seed 43", body([{"role": "user", "content": SPEC}], temperature=1.0, seed=43)),
        ("written again, new conversation", body([{"role": "system", "content": "You are a careful Python developer."},
                                                  {"role": "user", "content": SPEC2}], seed=44)),
        ("subagent edit (its own request)", body([{"role": "user", "content": sub}], seed=45)),
        ("parent asks for the same edit", body([{"role": "user", "content": parent}], seed=46)),
        ("control: unrelated new code", body([{"role": "user", "content":
                                              "Write a C function `int parse_duration(const char* s)` that parses strings "
                                              "like \"1h30m\", \"45s\", \"2h\" into seconds and returns -1 on bad input, "
                                              "with a few asserts as tests in main(). One ```c block, nothing else."}],
                                             seed=47)),
    ]


def run_all(exe, extra, label):
    trace = os.path.join(tempfile.gettempdir(), f"corpus_replay_{os.getpid()}_{label}.trace")
    server = start(exe, extra, trace, {})
    res = []
    try:
        for name, b in requests():
            seen = len(trace_requests(trace))
            _, r = http("/v1/chat/completions", b)
            t = r.get("timings", {})
            req = {}
            for _ in range(50):
                reqs = trace_requests(trace)
                if len(reqs) > seen:
                    req = reqs[-1]
                    break
                time.sleep(0.1)
            n = t.get("predicted_n", 0)
            rounds = int(req.get("rounds", 0)) or None
            x = {"name": name, "n": n, "rounds": rounds, "tpr": n / rounds if rounds else None,
                 "offered": t.get("draft_n", 0), "kept": t.get("draft_n_accepted", 0),
                 "corpus_kept": int(req.get("corpus_kept", 0)), "tok_s": t.get("predicted_per_second", 0.0),
                 "text": r["choices"][0]["message"].get("content") or ""}
            res.append(x)
            print(f"  {name:34} {x['n']:6} {x['rounds'] or '?':>6} {x['tpr'] or 0:9.2f} {x['kept']:>7} / {x['offered']:<7} "
                  f"{x['corpus_kept']:>11} {x['tok_s']:8.1f}", flush=True)
    finally:
        stop(server)
        try:
            os.remove(trace)
        except OSError:
            pass
    return res


def main():
    args = sys.argv[1:]
    exe = args[0]
    want_on, want_off = "on" in args[1:], "off" in args[1:]
    if not want_on and not want_off:
        want_on = want_off = True
    extra = os.environ.get("REPLAY_ARGS", DEFAULT_ARGS).split()
    head = f"  {'request':34} {'tokens':>6} {'rounds':>6} {'tok/round':>9} {'kept / offered':>17} {'corpus kept':>11} {'tok/s':>8}"
    off = on = None
    if want_off:
        print("without the copy corpus")
        print(head)
        off = run_all(exe, extra, "off")
    if want_on:
        print("with --copy-corpus 64")
        print(head)
        on = run_all(exe, extra + ["--copy-corpus", "64"], "on")
    if off and on:
        print("\nrequest                              tok/round off -> on    rounds off -> on   same text")
        for a, b in zip(off, on):
            same = "yes" if a["text"] == b["text"] else ("no (sampled)" if "T 1" in a["name"] else "NO")
            print(f"  {a['name']:34} {a['tpr'] or 0:8.2f} -> {b['tpr'] or 0:<8.2f} {a['rounds'] or 0:>6} -> {b['rounds'] or 0:<6} {same}")


if __name__ == "__main__":
    main()
