# numbered_replay.py - lever 10 (docs/LEVERS.md): an agent's edit and rewrite of a file its read tool showed with line
# numbers. Each case asks once for the file back (a whole rewrite with one name changed, or one region of it changed),
# from a prompt that shows the file in one of the read tools' formats (cat -n "     1\t", "     1→", "1: ", "   1 | ")
# or as is, greedy and sampled; it prints the drafts offered and kept, the tokens per round (NIBBLER_TRACE's request
# lines) and the speed as a by-product. It starts nibbler on port 8096 (never 8085), runs, and stops it.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 600 <basalt>\.venv\Scripts\python.exe -Is tools\numbered_replay.py
#        build\<name>\bin\nibbler.exe [quick]
# quick: only the cat -n and as-is cases. REPLAY_ARGS: nibbler's arguments (an environment variable, since gpu.ps1 would
# take arguments that start with - for its own); default "--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536
# --slots 8".
# The file is src/engine/policy.cpp as of master 7ba1965 (read with git show, so later edits do not change the case).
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

FORMATS = {
    "cat -n (tab)": lambda i, line: f"{i:6}\t{line}",
    "arrow": lambda i, line: f"{i:6}\u2192{line}",
    "colon": lambda i, line: f"{i}: {line}",
    "bar": lambda i, line: f"{i:4} | {line}",
}


def http(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def start(exe, extra, trace):
    env = dict(os.environ, NIBBLER_TRACE=trace)
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit("nibbler exited")
        try:
            if http("/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 120:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 120 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(extra)})", flush=True)
    return server


def view(file_text, fmt):
    if fmt is None:
        return file_text + "\n"
    return "".join(FORMATS[fmt](i, line) + "\n" for i, line in enumerate(file_text.split("\n"), 1))


def body(file_text, fmt, task, temperature):
    shown = "with line numbers " if fmt else ""
    user = f"This is src/engine/policy.cpp as the read tool shows it {shown}:\n\n" + view(file_text, fmt) + "\n"
    if task == "rewrite":
        user += ("Rename `max_drafts` to `draft_cap` everywhere in this file. Reply with the whole new file in one ```cpp "
                 "block" + (", without the line numbers" if fmt else "") + ", and nothing else.")
    else:
        user += ("Rename `kOffsetWeight` to `kBlend` in the functions from `RoundCost::ms` through "
                 "`DraftCalibration::update`, and make `RoundCost::observe` also return early when `ms` is not finite "
                 "(std::isfinite). Reply with only those functions as changed, in one ```cpp block"
                 + (" without the line numbers" if fmt else "") + ", and nothing else.")
    return {"messages": [{"role": "user", "content": user}], "max_tokens": 6000, "seed": 42,
            "temperature": temperature, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}


def trace_requests(path):
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("# request "):
                    w = line.split()
                    out.append({w[i]: w[i + 1] for i in range(2, len(w) - 1, 2)})
    except OSError:
        pass
    return out


def once(b, trace):
    seen = len(trace_requests(trace))
    st, r = http("/v1/chat/completions", b)
    t = r.get("timings", {})
    rounds = None
    for _ in range(50):   # the trace is written when the batch falls idle, right after the reply
        reqs = trace_requests(trace)
        if len(reqs) > seen:
            rounds = int(reqs[-1]["rounds"])
            break
        time.sleep(0.1)
    n = t.get("predicted_n", 0)
    return {"tok_s": t.get("predicted_per_second", 0.0), "n": n, "offered": t.get("draft_n", 0),
            "kept": t.get("draft_n_accepted", 0), "rounds": rounds, "text": r["choices"][0]["message"].get("content") or ""}


def main():
    args = sys.argv[1:]
    exe = args[0]
    quick = "quick" in args[1:]
    extra = os.environ.get("REPLAY_ARGS", DEFAULT_ARGS).split()
    file_text = subprocess.run(["git", "-C", ROOT, "show", "7ba1965:src/engine/policy.cpp"], capture_output=True,
                               text=True, encoding="utf-8", check=True).stdout.rstrip("\n")
    fmts = ["cat -n (tab)", None] if quick else ["cat -n (tab)", "arrow", "colon", "bar", None]
    cases = [(f, task, 0.0) for task in ("rewrite", "edit") for f in fmts]
    cases += [("cat -n (tab)", task, 1.0) for task in ("rewrite", "edit")] + [(None, "rewrite", 1.0)]
    trace = os.path.join(tempfile.gettempdir(), f"numbered_replay_{os.getpid()}.trace")
    server = start(exe, extra, trace)
    try:
        print(f"{'case':38} {'tokens':>6} {'rounds':>6} {'tok/round':>9} {'drafts kept / offered':>22} {'tok/s':>7}")
        for fmt, task, temp in cases:
            r = once(body(file_text, fmt, task, temp), trace)
            tpr = f"{r['n'] / r['rounds']:.2f}" if r["rounds"] else "?"
            name = f"{task}, {fmt or 'as is'}, T {temp:g}"
            print(f"{name:38} {r['n']:6} {r['rounds'] or '?':>6} {tpr:>9} {r['kept']:>10} / {r['offered']:<10} "
                  f"{r['tok_s']:7.1f}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        try:
            os.remove(trace)
        except OSError:
            pass


if __name__ == "__main__":
    main()
