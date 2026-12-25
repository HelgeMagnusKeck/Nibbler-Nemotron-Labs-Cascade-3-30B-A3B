# readahead_real.py - lever 54 (src/engine README "Read ahead") on the REAL engine: after a reply with thinking the
# engine reads it again while it idles, in the form a client that drops reasoning_content sends it back, so that
# client's next turn reads only its own new turn. Two server runs with the same requests (temperature 0, logprobs),
# NIBBLER_READ_AHEAD=0 and the default (on):
#   1. contexts of ~1.5K and ~6K tokens: a prose answer, then the next turn without the reasoning. On: the next turn
#      resumes after the reply (its uncached rest is the new user turn), /metrics ahead_hits counts it. Under 4,096
#      tokens the whole prompt reads on the windows' bits either way, so the next turn must equal a cold read of the
#      same prompt (another cache_salt) token for token and logprob for logprob.
#   2. a next turn sent at once after the reply (the read ahead stopped or not yet begun): answered as without it.
#   3. a client that sends the reasoning back: its turn continues the conversation as written, and its next reply is
#      not read ahead (its client keeps the thinking).
#   4. replies that end in a tool call (calls allowed in parallel, and parallel_tool_calls false: the one-call stop at
#      </tool_call>) are not read ahead: the tool's result comes back too soon.
#   5. every request of the run with read ahead on equals the run with it off (replies and logprobs): the read ahead
#      only moves where a read is cut, which changes no bit of the 4-bit reads.
# It starts nibbler (port 8102, never 8085; it refuses a port that already answers), waits for /health, runs, and stops
# only that process; the server's stderr goes to readahead_real_<mode>.txt in the temp folder. GPU: through
# tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 300 python.exe -Is tests\server\readahead_real.py build\<name>\bin\nibbler.exe [model dir]
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

PORT = 8102
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = ""
FAILS = []
SYSTEM = "You are a helpful assistant for a C++ code base. Answer in plain prose."
TOOLS = [{"type": "function", "function": {"name": "Grep", "description": "Searches file contents with a regular expression.",
          "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                                                          "glob": {"type": "string"}}, "required": ["pattern"]}}}]
CALL_ASK = "Use the Grep tool to search for 'snapshot_save' in src/engine with glob *.cpp, then tell me what you find."
ASK = "Do not use any tools. In about 150 words of plain prose, explain what the code above does."
FOLLOW = "Thanks. Now say the same in two sentences."
# the race: an answer long enough that its read ahead (several 256-token pieces) is still running when the next turn,
# sent at once, arrives
RACE_ASK = "Do not use any tools. In about 500 words of plain prose, explain what the code above does, part by part."


def http(method, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else b""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
    s.sendall((head + "\r\n").encode() + data)
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    head, _, payload = buf.partition(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    if b"chunked" in head.lower():
        out, rest = b"", payload
        while rest:
            n, _, rest = rest.partition(b"\r\n")
            n = int(n, 16)
            if n == 0:
                break
            out += rest[:n]
            rest = rest[n + 2:]
        payload = out
    text = payload.decode("utf-8", "replace")
    return status, (json.loads(text) if text.startswith("{") else {"raw": text})


def start(mode, model_dir):
    try:   # someone else's server on the port: leave it alone
        http("GET", "/health", timeout=1)
        raise SystemExit(f"port {PORT} already answers: stop that server first (this script stops only its own)")
    except OSError:
        pass
    env = dict(os.environ, NIBBLER_READ_AHEAD="1" if mode == "on" else "0")
    cmd = [EXE, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "16384", "--slots", "2", "--no-vision", "--ngram-ssd"]
    if model_dir:
        cmd += ["--model-dir", model_dir]
    log_path = os.path.join(tempfile.gettempdir(), f"readahead_real_{mode}.txt")
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log, env=env)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit(f"nibbler exited (its log: {log_path})")
        try:
            if http("GET", "/health", timeout=1)[0] == 200:
                break
        except (OSError, ValueError, IndexError):
            pass
        if time.perf_counter() - t0 > 180:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 180 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s (read ahead {mode})", flush=True)
    return server


def stop(server):
    server.terminate()
    try:
        server.wait(20)
    except subprocess.TimeoutExpired:
        server.kill()


def expect(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def metrics():
    st, b = http("GET", "/metrics", timeout=10)
    return b["engine"]["cache"] if st == 200 else {}


def chat(messages, salt, max_tokens, extra=None):
    body = {"model": "nibbler", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "reasoning_effort": "low", "cache_salt": salt, "logprobs": True, "top_logprobs": 3}
    body.update(extra or {})
    body = {k: v for k, v in body.items() if v is not None}   # extra may take a field out
    st, b = http("POST", "/v1/chat/completions", body)
    if st != 200:
        raise SystemExit(f"HTTP {st}: {json.dumps(b)[:300]}")
    c = b["choices"][0]
    u = b.get("usage") or {}
    m = c["message"]
    calls = [(x["function"]["name"], x["function"]["arguments"]) for x in m.get("tool_calls") or []]
    return {"msg": m, "finish": c.get("finish_reason"), "prompt": u.get("prompt_tokens", 0),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), "out": u.get("completion_tokens", 0),
            # what must not change: the text, the calls and every logprob (call ids are random)
            "bits": json.dumps([m.get("reasoning_content"), m.get("content"), calls, c.get("logprobs")], sort_keys=True)}


def document(tokens):
    out, n, want = [], 0, int(tokens * 3.3)
    for f in sorted(os.listdir(os.path.join(REPO, "src", "engine"))):
        if f.endswith((".cpp", ".h")):
            t = open(os.path.join(REPO, "src", "engine", f), encoding="utf-8", errors="replace").read()
            out.append(f"// file: src/engine/{f}\n{t}\n")
            n += len(out[-1])
            if n >= want:
                break
    return "".join(out)[:want]


def dropped(m):
    """The reply as a client that drops the thinking sends it back."""
    return {k: v for k, v in m.items() if k in ("role", "content", "tool_calls")}


def run(mode, model_dir):
    server = start(mode, model_dir)
    rec = {}
    on = mode == "on"
    try:
        for k in range(2):   # warm-up
            chat([{"role": "user", "content": "Say hi."}], f"ra-warm{k}", 8)
        # 1. a prose answer, then the next turn without its reasoning
        for ctx in (1500, 6000):
            salt = f"ra-{ctx}"
            base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": document(ctx) + "\n\n" + ASK}]
            r1 = chat(base, salt, 1500)
            rec[f"{ctx} first"] = r1["bits"]
            body = r1["out"] - len(r1["msg"].get("reasoning_content") or "") // 4   # rough: the answer's tokens
            print(f"  {ctx}: first prompt {r1['prompt']}, reply {r1['out']} tokens ({r1['finish']}), answer ~{body} tokens", flush=True)
            time.sleep(2.0)   # the user reads the answer: the engine idles
            m0 = metrics()
            msgs = base + [dropped(r1["msg"]), {"role": "user", "content": FOLLOW}]
            r2 = chat(msgs, salt, 40)
            m1 = metrics()
            rec[f"{ctx} next"] = r2["bits"]
            rest = r2["prompt"] - r2["cached"]
            print(f"  {ctx}: next turn prompt {r2['prompt']}, cached {r2['cached']}, read {rest}; ahead_reads "
                  f"{m1.get('ahead_reads', 0)}, ahead_hits +{m1.get('ahead_hits', 0) - m0.get('ahead_hits', 0)}", flush=True)
            if on:
                expect(rest <= 40, f"{ctx}: the next turn without the reasoning reads only its own turn ({rest} tokens)")
                expect(m1.get("ahead_hits", 0) - m0.get("ahead_hits", 0) == 1, f"{ctx}: /metrics ahead_hits counts it")
            else:
                expect(rest > 40, f"{ctx}: without read ahead it reads the answer again ({rest} tokens)")
            if r2["prompt"] < 4096:
                cold = chat(msgs, f"{salt}-cold", 40)
                expect(cold["cached"] == 0, f"{ctx}: the cold read starts cold ({cold['cached']} cached)")
                expect(cold["bits"] == r2["bits"], f"{ctx}: the next turn equals a cold read of its prompt (tokens and logprobs)")
        # 2. the next turn at once: the read ahead is stopped (or has not begun); the answer as without it
        salt = "ra-race"
        base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": document(1200) + "\n\n" + RACE_ASK}]
        m0 = metrics()   # before the reply: nothing comes between it and the next turn (no logprobs: a short response)
        r1 = chat(base, salt, 2000, {"logprobs": None, "top_logprobs": None})
        r2 = chat(base + [dropped(r1["msg"]), {"role": "user", "content": FOLLOW}], salt, 40)
        m1 = metrics()
        rec["race first"], rec["race next"] = r1["bits"], r2["bits"]
        cancelled = m1.get("ahead_cancelled", 0) - m0.get("ahead_cancelled", 0)
        hits = m1.get("ahead_hits", 0) - m0.get("ahead_hits", 0)
        print(f"  race: reply {r1['out']} tokens ({r1['finish']}), next turn read {r2['prompt'] - r2['cached']} tokens; "
              f"ahead_cancelled +{cancelled}, ahead_hits +{hits} (which one is timing)", flush=True)
        if on and r1["finish"] == "stop":
            expect(cancelled + hits == 1, "race: the read ahead was stopped by the next turn or done before it")
        # 3. a client that sends the reasoning back
        salt = "ra-keep"
        base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": document(1000) + "\n\n" + ASK}]
        r1 = chat(base, salt, 1500)
        time.sleep(1.5)   # its read ahead (a first turn: the client's kind is not known yet) is done by then
        keep1 = {k: v for k, v in r1["msg"].items() if k in ("role", "content", "reasoning_content", "tool_calls")}
        msgs = base + [keep1, {"role": "user", "content": "Thanks. Which file did you look at first? One sentence."}]
        m0 = metrics()
        r2 = chat(msgs, salt, 600)
        time.sleep(1.5)
        m1 = metrics()
        rec["keep first"], rec["keep next"] = r1["bits"], r2["bits"]
        expect(r2["cached"] >= r1["prompt"] + r1["out"] - 1, f"keep: the next turn continues the reply as written "
               f"(cached {r2['cached']} of {r2['prompt']}, the first turn {r1['prompt']} + {r1['out']})")
        if on and r2["finish"] == "stop":
            expect(m1.get("ahead_reads", 0) == m0.get("ahead_reads", 0),
                   "keep: a reply whose client sends the reasoning back is not read ahead")
        # 4. replies that end in a call: their next request comes within the tool's run time, not read ahead
        for tag, extra in (("calls", {"tools": TOOLS}), ("one call", {"tools": TOOLS, "parallel_tool_calls": False})):
            salt = f"ra-{tag}"
            base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": document(1200) + "\n\n" + CALL_ASK}]
            m0 = metrics()
            r1 = chat(base, salt, 600, extra)
            time.sleep(1.5)
            m1 = metrics()
            calls = r1["msg"].get("tool_calls") or []
            rec[f"{tag} first"] = r1["bits"]
            print(f"  {tag}: reply {r1['out']} tokens ({r1['finish']}, {len(calls)} calls); ahead_reads "
                  f"+{m1.get('ahead_reads', 0) - m0.get('ahead_reads', 0)}", flush=True)
            expect(r1["finish"] == "tool_calls" and len(calls) >= 1, f"{tag}: the reply is a call")
            expect(m1.get("ahead_reads", 0) == m0.get("ahead_reads", 0), f"{tag}: a reply with a call is not read ahead")
            nxt = [{"role": "tool", "tool_call_id": c["id"], "content": "src/engine/core.cpp:5150: bool Core::snapshot_save(...)"}
                   for c in calls]
            r2 = chat(base + [dropped(r1["msg"])] + nxt, salt, 40, extra)
            rec[f"{tag} next"] = r2["bits"]
            m2 = metrics()
            expect(m2.get("ahead_hits", 0) == m1.get("ahead_hits", 0),
                   f"{tag}: its next turn resumes where it did before (read {r2['prompt'] - r2['cached']} tokens)")
        c = metrics()
        print("  metrics: " + " ".join(f"{k} {c.get(k)}" for k in ("ahead_reads", "ahead_tokens", "ahead_hits", "ahead_used",
                                                                   "ahead_cancelled", "ahead_dropped", "evictions")), flush=True)
    finally:
        stop(server)
    return rec


def main():
    global EXE
    if len(sys.argv) < 2:
        print("usage: readahead_real.py nibbler.exe [model dir]")
        return 2
    EXE = os.path.abspath(sys.argv[1])
    model_dir = sys.argv[2] if len(sys.argv) > 2 else ""
    t0 = time.time()
    off = run("off", model_dir)
    on = run("on", model_dir)
    # 5. on against off: every request the same
    for key in off:
        expect(on.get(key) == off[key], f"read ahead on = off: {key}")
    print(f"readahead_real: {len(FAILS)} failed, {time.time() - t0:.0f} s", flush=True)
    return 1 if FAILS else 0


sys.exit(main())
