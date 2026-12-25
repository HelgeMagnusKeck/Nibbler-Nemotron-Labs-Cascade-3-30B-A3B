# slots_real.py - several requests at once (--slots, src/nh/engine/README.md) on the REAL engine: replies written
# together against the same requests alone (greedy, sampled with a seed, JSON under a schema, a rewrite with drafts,
# short ones, a stop string, one whose client leaves, more requests than slots, joining one after another), turns of
# several conversations that find their caches, one read once and shared, and how long a writer stands still while a
# long prompt is read. It starts nibbler (port 8097 or NIBBLER_TEST_PORT, never 8085), refuses a port that already
# answers, waits for /health, runs, and stops only that process. GPU: through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare
# -I itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 75 python.exe -Is tests\server\slots_real.py
#        build\<name>\bin\nibbler.exe exact|wide [model dir or ""] [server options, such as --drafter-dir <folder>]
# exact: --copy-wide 0 (steps of up to 8 rows: every reply must be the same). wide: the server's defaults (more rows
#   go over the tensor cores: greedy replies may part at a near tie, which is reported, not failed).
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

PORT = int(os.environ.get("NIBBLER_TEST_PORT", "8097"))
FAILS = []
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def expect(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def source(rel, chars):
    return open(os.path.join(REPO, rel), encoding="utf-8").read()[:chars]


class Reply:
    def __init__(self):
        self.text, self.finish, self.error, self.times, self.timings, self.usage = "", None, None, [], {}, {}
        self.t0 = time.perf_counter()


def ask(body, leave_after=0):
    """One streamed chat request; leave_after: close the connection after that many pieces of text."""
    r = Reply()
    body = dict({"temperature": 0, "stream": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
                 "stream_options": {"include_usage": True}}, **body)
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=70)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        res = c.getresponse()
        if res.status != 200:
            r.error = f"{res.status} {res.read()[:200]}"
            return r
        for line in res:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            r.timings = d.get("timings") or r.timings
            r.usage = d.get("usage") or r.usage
            for ch in d.get("choices", []):
                t = ch["delta"].get("content")
                if t:
                    r.text += t
                    r.times.append(time.perf_counter())
                r.finish = ch.get("finish_reason") or r.finish
            if leave_after and len(r.times) >= leave_after:
                break
    except Exception as e:
        r.error = repr(e)
    finally:
        c.close()
    return r


def together(bodies, gap=0.0, leave=None):
    out = [None] * len(bodies)
    ts = []
    for i, b in enumerate(bodies):
        t = threading.Thread(target=lambda i=i, b=b: out.__setitem__(i, ask(b, (leave or {}).get(i, 0))))
        t.start()
        ts.append(t)
        time.sleep(gap)
    for t in ts:
        t.join()
    return out


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    c.request("GET", path)
    d = c.getresponse().read()
    c.close()
    return d


def user(text, **more):
    return dict({"messages": [{"role": "user", "content": text}]}, **more)


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["name", "year", "tags"], "properties": {
    "name": {"type": "string"}, "year": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4}}}


def cases():
    code = source("src/nh/warm.h", 3000)
    return {
        "new code": user("Write a Python class for a priority queue with update and remove, with docstrings.", max_tokens=220),
        "sampled": user("Tell a short story about a lighthouse keeper.", max_tokens=180, temperature=0.8, top_p=0.95, seed=7),
        "json": user("Describe the programming language Fortran.", max_tokens=150, response_format={
            "type": "json_schema", "json_schema": {"name": "lang", "strict": True, "schema": SCHEMA}}),
        "rewrite": user("Repeat this file exactly, in one code block:\n\n" + code, max_tokens=400),
        "short": user("Say hello.", max_tokens=5),
        "stop string": user("Count from 1 to 30, one number a line.", max_tokens=120, stop=["17"]),
        "explain": user("Explain how a hash map handles collisions.", max_tokens=200),
        "penalties": user("List ten uses for a brick.", max_tokens=150, temperature=0.7, seed=3, frequency_penalty=0.4),
    }


def compare(name, alone, got, exact, sampled):
    if got.error:
        return expect(False, f"{name}: {got.error}")
    if got.text == alone.text and got.finish == alone.finish:
        return expect(True, f"{name}: {len(got.times)} pieces, the same reply")
    n = next((i for i, (a, b) in enumerate(zip(alone.text, got.text)) if a != b), min(len(alone.text), len(got.text)))
    what = f"{name}: parts from the reply alone at character {n} of {len(alone.text)}"
    if exact:
        return expect(False, f"{what}\n        alone    {alone.text[max(0, n - 30):n + 40]!r}\n        together {got.text[max(0, n - 30):n + 40]!r}")
    print(f"  note  {what}{' (sampled)' if sampled else ''}", flush=True)


def run(exact, slots):
    cs = cases()
    names = list(cs)
    alone = {n: ask(cs[n]) for n in names}
    for n in names:
        expect(not alone[n].error and alone[n].text, f"alone, {n}: {alone[n].error or alone[n].finish}")
    json.loads(alone["json"].text)

    peak = [0]
    done = threading.Event()

    def watch():
        while not done.is_set():
            rows = json.loads(get("/slots"))
            peak[0] = max(peak[0], sum(bool(r.get("is_processing")) for r in rows))
            time.sleep(0.05)
    w = threading.Thread(target=watch)
    w.start()
    print(f"-- {len(names)} requests at once on {slots} slots")
    for n, r in zip(names, together([cs[n] for n in names])):
        compare(n, alone[n], r, exact, "temperature" in cs[n])
    done.set()
    w.join()
    expect(peak[0] == slots, f"/slots showed {peak[0]} of {slots} busy")
    print("-- one after another, 0.15 s apart, one client leaves")
    for i, (n, r) in enumerate(zip(names, together([cs[n] for n in names], gap=0.15, leave={0: 20}))):
        if i == 0:
            expect(alone[n].text.startswith(r.text), f"{n}: the part its client saw is the same")
        else:
            compare(n, alone[n], r, exact, "temperature" in cs[n])

    print("-- conversations beside each other keep their caches")
    files = ["src/nh/warm.h", "src/nh/verify.h", "src/nh/prefill.h"]
    turn1 = [user("Read this file and say in one sentence what it is for.\n\n" + source(f, 9000), max_tokens=60, cache_prompt=True) for f in files]
    first = together(turn1)
    turn2 = [dict(b, messages=b["messages"] + [{"role": "assistant", "content": r.text}, {"role": "user", "content": "Name its first include."}])
             for b, r in zip(turn1, first)]
    second = together(turn2)
    for f, a, b in zip(files, first, second):
        read = (b.usage.get("prompt_tokens") or 0) - ((b.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        expect(not b.error and 0 < read < 300, f"{f}: the second turn read {read} of {b.usage.get('prompt_tokens')} tokens")
    shared = [dict(b, messages=turn1[0]["messages"] + [{"role": "assistant", "content": first[0].text}, {"role": "user", "content": q}])
              for b, q in zip([turn1[0]] * 3, ["Is it short?", "Which language is it in?", "Does it use a mutex?"])]
    for r in together(shared):
        read = (r.usage.get("prompt_tokens") or 0) - ((r.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        expect(not r.error and 0 < read < 300, f"three questions to one conversation: {read} of {r.usage.get('prompt_tokens')} tokens read")

    # Beside a writer the first is read in parts, so the others come while it can still stop where they part: read once.
    # On an idle engine it is one chunk, which may be under way when the others come: then the second reads it again.
    print("-- the same long beginning, asked three questions at once")
    for busy, most in ((True, 1.2), (False, 2.2)):
        text = f"Here is a file ({busy}).\n\n" + source("src/nh/model.cpp", 24000) + "\n\n"
        if busy:
            w = threading.Thread(target=ask, args=(dict(cs["explain"], max_tokens=300),))
            w.start()
            time.sleep(0.4)
        rs = together([user(text + q, max_tokens=30, cache_prompt=True) for q in ("What is it for?", "Which classes does it use?", "Name one constant.")])
        if busy:
            w.join()
        size = rs[0].usage.get("prompt_tokens") or 0
        read = sum((r.usage.get("prompt_tokens") or 0) - ((r.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for r in rs)
        expect(not any(r.error for r in rs) and size <= read < size * most,
               f"three prompts of {size} tokens, {'beside a writer' if busy else 'engine idle'}: {read} read in all")

    print("-- a long prompt read while another request writes")
    long = user("Summarise in five words:\n\n" + "\n".join(source(f, 60000) for f in ("src/nh/model.cpp", "src/nh/engine/engine.cpp")), max_tokens=20)
    out = [None, None]
    a = threading.Thread(target=lambda: out.__setitem__(0, ask(dict(cs["explain"], max_tokens=300))))
    a.start()
    time.sleep(0.6)
    out[1] = ask(long)
    a.join()
    t = out[0].times
    gaps = sorted((y - x for x, y in zip(t, t[1:])), reverse=True)[:3]
    expect(not out[0].error and not out[1].error and gaps[0] < 0.5,
           f"the writer's longest pauses {', '.join(f'{g * 1000:.0f}' for g in gaps)} ms while {out[1].usage.get('prompt_tokens')} "
           f"tokens were read in {(out[1].timings.get('prompt_ms') or 0) / 1000:.2f} s")
    if exact:
        expect(out[0].text.startswith(alone["explain"].text), "and its reply is the same")


def main():
    exe, mode = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("NIBBLER_MODEL_DIR", "")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"port {PORT} already answers")
    slots = 4
    log = open(os.path.join(tempfile.gettempdir(), "slots_real_stderr.txt"), "w+b")
    p = subprocess.Popen([exe, "--port", str(PORT), "--slots", str(slots), "--ctx", "65536"] + (["--model-dir", model] if model else []) +
                         (["--copy-wide", "0"] if mode == "exact" else []) + sys.argv[4:], stdout=log, stderr=log)
    try:
        for _ in range(120):
            if p.poll() is not None:
                break
            try:
                if json.loads(get("/health")).get("loaded"):
                    break
            except Exception:
                pass
            time.sleep(0.25)
        if p.poll() is None:
            props = json.loads(get("/props"))
            expect(props["total_slots"] == slots, f"/props: {props['total_slots']} slots")
            run(mode == "exact", slots)
        expect(p.poll() is None, "the server is still there")
    finally:
        p.terminate()
        p.wait(10)
        log.seek(0)
        err = [x for x in log.read().decode("utf-8", "replace").splitlines() if "engine:" in x]
        expect(not err, "no engine errors" + "".join("\n        " + x for x in err[:5]))
        log.close()
    print(f"slots ({mode}): {len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


main()
