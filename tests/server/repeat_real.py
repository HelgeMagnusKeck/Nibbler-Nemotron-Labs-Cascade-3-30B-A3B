# repeat_real.py - exact repeats (src/engine/README "Exact repeats", docs/LEVERS.md 84) against the REAL engine: per
# prompt size, a first request (a fresh cache_salt, so it is read cold) and then the same request again, streamed:
# the client's time to the first token, the cached tokens and the engine's prompt_ms of each, and whether every
# repeat's reply equals the first one (greedy, and sampled with a seed: run the server with NIBBLER_SPEC=match, the
# rule under which a seed fixes the text whatever the rounds). Run it once with NIBBLER_REPEAT=0 and once without to
# compare. Last a raw /v1/completions prompt of ~20K tokens (no chat template, so no turn header near its end: before
# the lever its repeat resumed at the last 8,192-token stride point; the completions usage carries no cached count, so
# only the client times and replies are shown). It starts nibbler on port 8098 (refuses a busy port), waits for /health, runs, and stops the server it
# started (also on failure). GPU: through tools\gpu.ps1, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 300 <python> -Is tests\server\repeat_real.py build\<name>\bin\nibbler.exe
#        [repeats=3] [reply=32] [args for nibbler ...]
import glob
import json
import os
import socket
import subprocess
import sys
import time

PORT = 8098
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPLY = 32
SYSTEM = "You are a senior C++ and CUDA reviewer. Answer questions about the code you are given, briefly and exactly."


def connect(timeout):
    return socket.create_connection(("127.0.0.1", PORT), timeout=timeout)


def get(path, timeout=2):
    s = connect(timeout)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n\r\n".encode())
    buf = b""
    while chunk := s.recv(1 << 16):
        buf += chunk
    s.close()
    return int(buf.split(b" ")[1])


def stream_chat(body, path="/v1/chat/completions"):
    """POSTs a streamed request; returns (ttft ms, total ms, text, last chunk with usage and timings)."""
    data = json.dumps(dict(body, stream=True)).encode()
    s = connect(300)
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n")
    t0 = time.perf_counter()
    s.sendall(head.encode() + data)
    raw, ttft, text, last = b"", -1.0, [], None
    headers_done, chunked, pending = False, False, b""
    while chunk := s.recv(1 << 16):
        now = (time.perf_counter() - t0) * 1000
        raw += chunk
        if not headers_done:
            if b"\r\n\r\n" not in raw:
                continue
            h, _, raw = raw.partition(b"\r\n\r\n")
            if int(h.split(b" ")[1]) != 200:
                raise SystemExit(f"HTTP error: {h[:200]!r} {raw[:300]!r}")
            headers_done, chunked = True, b"chunked" in h.lower()
        if not chunked:
            pending, raw = pending + raw, b""
        while chunked and b"\r\n" in raw:   # whole transfer chunks of the body move to the SSE text
            n, _, rest = raw.partition(b"\r\n")
            size = int(n, 16)
            if len(rest) < size + 2:
                break
            pending, raw = pending + rest[:size], rest[size + 2:]
        while b"\n\n" in pending:
            ev, _, pending = pending.partition(b"\n\n")
            for line in ev.split(b"\n"):
                i = line.find(b"data: ")
                if i < 0:
                    continue
                payload = line[i + 6:].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    j = json.loads(payload)
                except ValueError:
                    continue
                for c in j.get("choices", []):
                    d = c.get("delta", {})
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "") + (c.get("text") or "")
                    if piece:
                        if ttft < 0:
                            ttft = now
                        text.append(piece)
                if "usage" in j and j["usage"]:
                    last = j
    s.close()
    return ttft, (time.perf_counter() - t0) * 1000, "".join(text), last


def document(chars):
    parts, total = [], 0
    for pat in ("src/engine/*.cpp", "src/engine/*.h", "src/server/*.cpp"):
        for p in sorted(glob.glob(os.path.join(REPO, pat))):
            t = open(p, encoding="utf-8", errors="replace").read()
            parts.append(f"===== {os.path.relpath(p, REPO)} =====\n{t}\n")
            total += len(parts[-1])
            if total >= chars:
                return "".join(parts)[:chars]
    return "".join(parts)


FAILS = []


def expect(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def main():
    global REPLY
    if len(sys.argv) < 2:
        raise SystemExit("usage: repeat_real.py nibbler.exe [repeats=3] [reply=32] [nibbler args ...]")
    exe = os.path.abspath(sys.argv[1])
    repeats, extra = 3, []
    for a in sys.argv[2:]:
        if a.startswith("repeats="):
            repeats = int(a[8:])
        elif a.startswith("reply="):
            REPLY = int(a[6:])
        else:
            extra.append(a)
    try:
        connect(1).close()
        raise SystemExit(f"port {PORT} is busy: no server started")
    except OSError:
        pass
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "65536", "--slots", "2",
                               "--no-vision"] + extra, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.perf_counter()
        while True:
            if server.poll() is not None:
                raise SystemExit("nibbler exited")
            try:
                if get("/health", timeout=1) == 200:
                    break
            except OSError:
                pass
            if time.perf_counter() - t0 > 120:
                raise SystemExit("nibbler did not answer /health in 120 s")
            time.sleep(0.2)
        env = " ".join(f"{k}={v}" for k, v in os.environ.items() if k.startswith("NIBBLER_") and k != "NIBBLER_MODELS")
        print(f"nibbler ready in {time.perf_counter() - t0:.1f} s; {env or 'no NIBBLER_ options'} {' '.join(extra)}",
              flush=True)
        run = time.time_ns()
        prompts = [
            ("short", "Write a C++ function that reverses a string in place."),
            ("2K", document(6600) + "\n\nQuestion: which function above allocates memory, and where is it freed?"),
            ("14K", document(46000) + "\n\nQuestion: which file defines the conversation cache, and what does it match on?"),
        ]
        ttft_first, ttft_rep = {}, {}
        for name, user in prompts:
            for mode in ("greedy", "sampled"):
                body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                        "max_tokens": REPLY, "reasoning_effort": "off", "cache_salt": f"repeat-{run}-{name}-{mode}"}
                body.update({"temperature": 0} if mode == "greedy" else
                            {"temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 7})
                rows = []
                for k in range(repeats + 1):
                    ttft, total, text, last = stream_chat(body)
                    u = last["usage"] if last else {}
                    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", -1)
                    pms = (last or {}).get("timings", {}).get("prompt_ms", -1)
                    rows.append((ttft, cached, u.get("prompt_tokens", -1), text))
                    label = "first (cold)" if k == 0 else f"repeat {k}"
                    print(f"  {name:>5} {mode:<7} {label:<12} prompt {u.get('prompt_tokens', -1):>6} cached {cached:>6} "
                          f"engine prompt_ms {pms:>7.1f}  client ttft {ttft:>7.1f} ms, all {total:>7.1f} ms  "
                          f"{json.dumps(text[:40])}", flush=True)
                if mode == "greedy":
                    ttft_first[name] = rows[0][0]
                    ttft_rep[name] = sorted(r[0] for r in rows[1:])[len(rows[1:]) // 2]
                expect(rows[0][1] == 0, f"{name} {mode}: the first request is read cold (cached {rows[0][1]})")
                expect(all(r[3] == rows[0][3] for r in rows[1:]), f"{name} {mode}: every repeat's reply equals the first")
                if os.environ.get("NIBBLER_REPEAT", "1") != "0":
                    expect(all(r[1] == r[2] - 1 for r in rows[1:]),
                           f"{name} {mode}: every repeat resumes at P - 1 (cached {[r[1] for r in rows[1:]]})")
        # raw completions: the prompt is the text itself, nothing after it
        raw = document(66000) + "\n\nThe file that defines the conversation cache is"
        body = {"prompt": raw, "max_tokens": REPLY, "temperature": 0, "cache_salt": f"repeat-{run}-raw"}
        rows = []
        for k in range(repeats + 1):
            ttft, total, text, last = stream_chat(body, "/v1/completions")
            u = last["usage"] if last else {}
            rows.append((ttft, text))
            label = "first (cold)" if k == 0 else f"repeat {k}"
            print(f"  raw20K greedy  {label:<12} prompt {u.get('prompt_tokens', -1):>6}  client ttft {ttft:>7.1f} ms, all "
                  f"{total:>7.1f} ms  {json.dumps(text[:40])}", flush=True)
        ttft_first["raw20K"] = rows[0][0]
        ttft_rep["raw20K"] = sorted(r[0] for r in rows[1:])[len(rows[1:]) // 2]
        expect(all(r[1] == rows[0][1] for r in rows[1:]), "raw20K greedy: every repeat's reply equals the first")
        prompts.append(("raw20K", raw))
        print("client time to the first token, first request / median repeat: " +
              ", ".join(f"{n} {ttft_first[n]:.1f} / {ttft_rep[n]:.1f} ms" for n, _ in prompts), flush=True)
    finally:
        server.kill()
        server.wait()
    print(f"repeat_real: {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
