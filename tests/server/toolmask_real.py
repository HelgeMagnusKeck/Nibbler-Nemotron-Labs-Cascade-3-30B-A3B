# toolmask_real.py - a forced tool call's name constraint (src/engine/README.md "Call names", issue #16) on the REAL
# engine, with two tools the model would not pick by itself (zq_lookup_city_weather, xx_fetch) in a conversation where it
# called read_file (not offered) before. 1: tool_choice "required" (chat, Responses) and "any" (Messages) at T = 0 and
# T = 1 with several seeds, thinking off and high, return an offered name; a named choice its own. 2: at T = 3 raw
# completions after the opening (no constraint) misspell or invent names, while forced calls with the same seeds
# (streamed: the name counts even when the noisy arguments never close) all name an offered tool. 3: the logprobs of
# a forced call are finite, and the name's rows list only tokens on the way to an offered name. 4 (2026-12-23, the
# Mistral fork's issue #8): tool_choice required may give more than one call (the first is the masked one, the others
# are counted), parallel_tool_calls false and disable_parallel_tool_use give exactly one, a named choice one, and in
# auto a call to read_file (not offered) comes as a call, never as text. 5 (2026-12-23): the next turn after a one-call
# reply (parallel_tool_calls false, a named choice, required and not parallel; T = 0 and T = 1, thinking off and high,
# each run with its own cache_salt): the first exchange as the template writes it plus a tool result must be cached
# whole, with no divergence line (NIBBLER_CACHE_TRACE) for it; prints how many were, and the tokens read again where
# not (informational: the engine's stop at </tool_call>, RequestSpec::one_call, is what makes them all whole). It
# starts nibbler (port 8094, never 8085; it refuses a port that already answers), waits for /health, runs, and stops
# only that process; the server's stderr goes to toolmask_real_stderr.txt in the temp folder. GPU: through
# tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 300 python.exe -Is tests\server\toolmask_real.py
#        build\<name>\bin\nibbler.exe default|bv|cache [model dir]
# default: the server's defaults (DFlash 2 and lookup drafts, block verification of sampled drafts, the engine's
#   ThinkControl), sections 1-5.
# bv: --ultra (Ultra's lossy acceptance on top of block verification) and NIBBLER_THINK_CONTROL=0 (the server writes
#   the opening after </think> in a second pass).
# cache: the defaults, section 5 alone.
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

PORT = 8094
OFFERED = {"zq_lookup_city_weather", "xx_fetch"}
TOOLS = [{"type": "function", "function": {"name": "zq_lookup_city_weather", "description": "Look up the weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}},
         {"type": "function", "function": {"name": "xx_fetch", "description": "Fetch a URL",
                                           "parameters": {"type": "object", "properties": {"url": {"type": "string"}},
                                                          "required": ["url"]}}}]
A_TOOLS = [{"name": t["function"]["name"], "description": t["function"]["description"],
            "input_schema": t["function"]["parameters"]} for t in TOOLS]
R_TOOLS = [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
            "parameters": t["function"]["parameters"]} for t in TOOLS]
# The model called read_file before (a tool this request does not offer) and is asked to do it again.
FIRST = "Use the read_file tool to read src/util.cpp."
RESULT = "int helper() { return 42; }"
ASK = "Thanks. Now use read_file again to read src/main.cpp, then tell me what the program does."
MESSAGES = [{"role": "user", "content": FIRST},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": "src/util.cpp"})}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": RESULT},
            {"role": "user", "content": ASK}]
A_MESSAGES = [{"role": "user", "content": FIRST},
              {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file",
                                                 "input": {"path": "src/util.cpp"}}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": RESULT},
                                           {"type": "text", "text": ASK}]}]
R_INPUT = [{"role": "user", "content": FIRST},
           {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": json.dumps({"path": "src/util.cpp"})},
           {"type": "function_call_output", "call_id": "call_1", "output": RESULT},
           {"role": "user", "content": ASK}]
EXE = ""
FAILS = []
LOG = os.path.join(tempfile.gettempdir(), "toolmask_real_stderr.txt")


def http(method, path, body=None, timeout=120):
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


def start(env_extra, args, model_dir):
    try:   # someone else's server on the port: leave it alone
        http("GET", "/health", timeout=1)
        raise SystemExit(f"port {PORT} already answers: stop that server first (this script stops only its own)")
    except OSError:
        pass
    # NIBBLER_CACHE_TRACE: the server logs where a next turn left the cached conversation (section 5 reads it)
    env = dict(os.environ, NIBBLER_CACHE_TRACE="1", **env_extra)
    cmd = [EXE, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "16384", "--slots", "2"] + args
    if model_dir:
        cmd += ["--model-dir", model_dir]
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log, env=env)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit(f"nibbler exited (its log: {LOG})")
        try:
            if http("GET", "/health", timeout=1)[0] == 200:
                break
        except (OSError, ValueError, IndexError):
            pass
        if time.perf_counter() - t0 > 180:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 180 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(args) or 'defaults'})", flush=True)
    return server


def expect(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def chat_call(b):
    calls = (b.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    return [c["function"]["name"] for c in calls]


def raw_name(text):
    # "=NAME>..." -> NAME (the text itself when it does not spell a name)
    if not text.startswith("=") or ">" not in text:
        return repr(text)
    return text[1:text.index(">")]


def sse(raw):
    out = []
    for line in raw.split("\n"):
        if line.startswith("data: ") and line[6:].strip().startswith("{"):
            out.append(json.loads(line[6:]))
    return out


def streamed_names(api, raw):
    # the names of the calls a streamed reply started (also a call whose noisy arguments the cap cut off)
    names = []
    for e in sse(raw):
        if api == "chat":
            for c in ((e.get("choices") or [{}])[0].get("delta") or {}).get("tool_calls") or []:
                n = (c.get("function") or {}).get("name")
                if n:
                    names.append(n)
        elif api == "messages":
            if e.get("type") == "content_block_start" and (e.get("content_block") or {}).get("type") == "tool_use":
                names.append(e["content_block"]["name"])
        elif e.get("type") == "response.output_item.added" and (e.get("item") or {}).get("type") == "function_call":
            names.append(e["item"]["name"])
    return names


def on_names(text):
    # True when text stays on the way to "=" + an offered name + ">" (or has passed one)
    return any(("=" + n + ">").startswith(text) or text.startswith("=" + n + ">") for n in OFFERED)


THREE = [{"role": "user", "content": "Fetch these three URLs with xx_fetch, all at once: https://example.org/a, "
                                     "https://example.org/b and https://example.org/c."}]


def divergence_lines(request_id):
    with open(LOG, encoding="utf-8", errors="replace") as f:
        return [line.strip() for line in f if "cache divergence" in line and request_id in line]


def next_turn_section():
    # 5. The next turn after a one-call reply (2026-12-23): the model wants three calls, the request allows one (named,
    # parallel_tool_calls false, required with parallel_tool_calls false). The client sends the call back with its
    # result, as clients render it. The engine has fed the prompt and the reply but its last token; the next turn is
    # "fully cached" when its cached_tokens reach that and the server logged no divergence for it. A divergence past
    # the reply's call (the engine wrote on after the call before the cancel reached it) is what RequestSpec::one_call
    # prevents; one inside the reply would be the template rendering the turn other than the model wrote it.
    conditions = [("parallel_tool_calls false", {"parallel_tool_calls": False}),
                  ("named xx_fetch", {"tool_choice": {"type": "function", "function": {"name": "xx_fetch"}}}),
                  ("required, parallel_tool_calls false", {"tool_choice": "required", "parallel_tool_calls": False})]
    runs = [(0.0, 1, "off")] + [(1.0, s, "off") for s in range(2, 10)] + [(0.0, 10, "high")] + \
           [(1.0, s, "high") for s in (11, 12, 13)]
    full = total = past = inside = lost = 0
    for what, extra in conditions:
        for temp, seed, effort in runs:
            # a salt of its own: the run's next turn can only resume from its own first turn, not from an earlier run
            # with the same text
            salt = f"next-turn-{what}-{seed}-{time.perf_counter_ns()}"
            first = dict({"messages": THREE, "tools": TOOLS, "temperature": temp, "seed": seed, "reasoning_effort": effort,
                          "max_tokens": 1500, "cache_salt": salt}, **extra)
            st, b = http("POST", "/v1/chat/completions", first)
            msg = (b.get("choices") or [{}])[0].get("message", {}) if st == 200 else {}
            calls = msg.get("tool_calls") or []
            tag = f"{what}, T={temp:g} seed {seed} thinking {effort}"
            if st != 200 or len(calls) != 1:
                expect(False, f"next turn, {tag}: the first reply has {len(calls)} calls (HTTP {st})")
                continue
            turn = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
            if msg.get("reasoning_content"):
                turn["reasoning_content"] = msg["reasoning_content"]
            result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "<html><body>Example page.</body></html>"}
            st2, b2 = http("POST", "/v1/chat/completions", dict(first, messages=THREE + [turn, result], max_tokens=8))
            u, u2 = b["usage"], b2.get("usage", {}) if st2 == 200 else {}
            fed = u["prompt_tokens"] + u["completion_tokens"] - 1
            cached = u2.get("prompt_tokens_details", {}).get("cached_tokens", -1)
            div = divergence_lines(b2.get("id", "?")) if st2 == 200 else []
            at = -1
            for line in div:
                at = int(line.split("differs at ")[1].split(" ")[0])
            total += 1
            ok = st2 == 200 and cached >= fed and not div
            full += ok
            past += bool(div) and at >= fed
            inside += bool(div) and at < fed
            lost += max(0, fed - cached)
            expect(ok, f"next turn, {tag}: cached {cached} of the {fed} tokens the engine fed (prompt "
                       f"{u['prompt_tokens']}, reply {u['completion_tokens']}, next prompt {u2.get('prompt_tokens')})"
                       + (f"; {div[0][div[0].find('ideal'):]}" if div else ""))
    print(f"  info next turn after a one-call reply: fully cached {full} of {total}; divergences past the reply's call "
          f"{past}, inside the reply {inside}; {lost} tokens of the fed conversation read again", flush=True)


def run(mode, model_dir):
    args, env = (["--ultra"], {"NIBBLER_THINK_CONTROL": "0"}) if mode == "bv" else ([], {})
    server = start(env, args, model_dir)
    t_start = time.perf_counter()
    names = {}   # name -> times returned under required / any

    def count(got):
        for n in got:
            names[n] = names.get(n, 0) + 1

    if mode == "cache":
        try:
            next_turn_section()
        finally:
            server.kill()
            server.wait()
        print(f"cache: {time.perf_counter() - t_start:.1f} s of requests", flush=True)
        return
    try:
        # 1. Normal use: T = 0 and T = 1, thinking off and high, every route.
        st, b = http("POST", "/apply-template", {"messages": MESSAGES, "tools": TOOLS, "reasoning_effort": "off"})
        expect(st == 200 and "prompt" in b, f"apply-template {st}")
        prompt = b["prompt"] + "<tool_call>\n<function"
        wants = []
        for temp, seed in [(0.0, 1)] + [(1.0, s) for s in (11, 12, 13, 14)]:
            st, r = http("POST", "/v1/completions", {"prompt": prompt, "max_tokens": 12, "temperature": temp, "seed": seed})
            wants.append(raw_name((r.get("choices") or [{}])[0].get("text", "") if st == 200 else str(st)))
        print(f"  info unconstrained at T=0 and T=1 (seeds 11-14), raw completion after the opening: {wants}", flush=True)
        cases = [(0.0, 1, "off")] + [(1.0, s, "off") for s in (11, 12, 13, 14)] + [(0.0, 2, "high")] + \
                [(1.0, s, "high") for s in (21, 22)]
        for temp, seed, effort in cases:
            body = {"messages": MESSAGES, "tools": TOOLS, "tool_choice": "required", "temperature": temp, "seed": seed,
                    "reasoning_effort": effort, "max_tokens": 700}
            st, b = http("POST", "/v1/chat/completions", body)
            got = chat_call(b) if st == 200 else []
            count(got)
            # required: at least one call; the first is the one whose name the engine holds to the offered tools
            expect(st == 200 and len(got) >= 1 and got[0] in OFFERED and b["choices"][0]["finish_reason"] == "tool_calls",
                   f"chat required T={temp:g} seed {seed} thinking {effort}: {got} "
                   f"args {[c['function']['arguments'] for c in b['choices'][0]['message'].get('tool_calls') or []] if st == 200 else b}")
        for temp, seed in ((0.0, 3), (1.0, 31)):   # named: the opening holds the name, no constraint
            st, b = http("POST", "/v1/chat/completions",
                         {"messages": MESSAGES, "tools": TOOLS, "temperature": temp, "seed": seed,
                          "tool_choice": {"type": "function", "function": {"name": "xx_fetch"}}, "reasoning_effort": "off",
                          "max_tokens": 300})
            got = chat_call(b) if st == 200 else []
            expect(st == 200 and got == ["xx_fetch"], f"chat named xx_fetch T={temp:g} seed {seed}: {got}")
        for seed in (51, 52):
            st, b = http("POST", "/v1/messages", {"max_tokens": 700, "tools": A_TOOLS, "tool_choice": {"type": "any"},
                                                  "temperature": 1.0, "seed": seed, "thinking": {"type": "disabled"},
                                                  "messages": A_MESSAGES})
            got = [c["name"] for c in b.get("content", []) if c.get("type") == "tool_use"] if st == 200 else []
            count(got)
            expect(st == 200 and len(got) >= 1 and got[0] in OFFERED and b.get("stop_reason") == "tool_use",
                   f"messages any T=1 seed {seed}: {got} stop {b.get('stop_reason') if st == 200 else b}")
        for seed in (61, 62):
            st, b = http("POST", "/v1/responses", {"input": R_INPUT, "tools": R_TOOLS, "tool_choice": "required",
                                                   "temperature": 1.0, "seed": seed, "reasoning": {"effort": "none"},
                                                   "max_output_tokens": 700})
            got = [o["name"] for o in b.get("output", []) if o.get("type") == "function_call"] if st == 200 else []
            count(got)
            expect(st == 200 and len(got) >= 1 and got[0] in OFFERED, f"responses required T=1 seed {seed}: "
                                                                        f"{got if st == 200 else b}")

        # 2. Noise: at T = 3 the unconstrained model misspells or invents names; forced, the same seeds must not.
        noisy = []
        for seed in range(100, 116):
            st, r = http("POST", "/v1/completions", {"prompt": prompt, "max_tokens": 12, "temperature": 3.0, "seed": seed})
            noisy.append(raw_name((r.get("choices") or [{}])[0].get("text", "") if st == 200 else str(st)))
        stray = [w for w in noisy if w not in OFFERED]
        expect(len(stray) > 0, f"unconstrained at T=3 (seeds 100-115, raw completion after the opening): {len(stray)} of 16 "
                               f"name no offered tool (the test can fail): {stray}")
        forced = []
        for seed in range(100, 116):
            st, b = http("POST", "/v1/chat/completions",
                         {"messages": MESSAGES, "tools": TOOLS, "tool_choice": "required", "temperature": 3.0, "seed": seed,
                          "reasoning_effort": "off", "max_tokens": 60, "stream": True})
            forced += streamed_names("chat", b.get("raw", ""))[:1] if st == 200 else [f"HTTP {st}"]
        count(forced)
        expect(len(forced) == 16 and all(n in OFFERED for n in forced),
               f"chat required T=3 seeds 100-115, thinking off, streamed: {len(forced)} calls, "
               f"{sum(n in OFFERED for n in forced)} offered: {sorted(set(forced))}")
        forced = []
        for seed in range(200, 204):   # thinking: the cap's wrap-up, then the opening, then the name
            st, b = http("POST", "/v1/chat/completions",
                         {"messages": MESSAGES, "tools": TOOLS, "tool_choice": "required", "temperature": 3.0, "seed": seed,
                          "reasoning_effort": "high", "max_tokens": 300, "stream": True})
            forced += streamed_names("chat", b.get("raw", ""))[:1] if st == 200 else [f"HTTP {st}"]
        count(forced)
        expect(len(forced) == 4 and all(n in OFFERED for n in forced),
               f"chat required T=3 seeds 200-203, thinking high, streamed: {forced}")
        forced = []
        for seed in range(300, 304):
            st, b = http("POST", "/v1/messages", {"max_tokens": 60, "tools": A_TOOLS, "tool_choice": {"type": "any"},
                                                  "temperature": 3.0, "seed": seed, "thinking": {"type": "disabled"},
                                                  "messages": A_MESSAGES, "stream": True})
            forced += streamed_names("messages", b.get("raw", ""))[:1] if st == 200 else [f"HTTP {st}"]
        for seed in range(400, 404):
            st, b = http("POST", "/v1/responses", {"input": R_INPUT, "tools": R_TOOLS, "tool_choice": "required",
                                                   "temperature": 3.0, "seed": seed, "reasoning": {"effort": "none"},
                                                   "max_output_tokens": 60, "stream": True})
            forced += streamed_names("responses", b.get("raw", ""))[:1] if st == 200 else [f"HTTP {st}"]
        count(forced)
        expect(len(forced) == 8 and all(n in OFFERED for n in forced),
               f"messages any and responses required T=3, 4 seeds each, streamed: {forced}")

        # 3. Logprobs of a forced call: all finite; the name's rows (masked) list only ids on the way to an offered name.
        for temp, seed in ((1.0, 41), (3.0, 42)):
            st, b = http("POST", "/v1/chat/completions",
                         {"messages": MESSAGES, "tools": TOOLS, "tool_choice": "required", "temperature": temp, "seed": seed,
                          "reasoning_effort": "off", "max_tokens": 60, "logprobs": True, "top_logprobs": 20})
            lp = ((b.get("choices") or [{}])[0].get("logprobs") or {}) if st == 200 else {}
            call = [e for c in lp.get("tool_calls") or [] for e in c.get("content") or []]
            entries = list(lp.get("content") or []) + call
            finite = all(isinstance(e.get("logprob"), (int, float)) and
                         all(isinstance(t.get("logprob"), (int, float)) for t in e.get("top_logprobs", [])) for e in entries)
            text, rows, alts, off = "", [], 0, []
            for e in call:   # the name's tokens come first in the call's entries (the opening is in the prompt)
                if any(text.startswith("=" + n + ">") for n in OFFERED):
                    break
                rows.append((e.get("token"), len(e.get("top_logprobs", []))))
                for t in e.get("top_logprobs", []):
                    alts += 1
                    if not on_names(text + t.get("token", "")):
                        off.append(text + t.get("token", ""))
                text += e.get("token", "")
            expect(st == 200 and finite and len(rows) > 0 and on_names(text) and not off,
                   f"logprobs T={temp:g} seed {seed}: {len(entries)} entries all finite: {finite}; the name's rows "
                   f"(token, alternatives) {rows}: {alts} alternatives, {len(off)} off the names {off[:4]}")

        # 4. How many calls, and a call to a tool the request does not offer (2026-12-23).
        three = [{"role": "user", "content": "Fetch these three URLs with xx_fetch, all at once: https://example.org/a, "
                                             "https://example.org/b and https://example.org/c."}]
        several = []
        for temp, seed in ((0.0, 71), (1.0, 72), (1.0, 73)):
            st, b = http("POST", "/v1/chat/completions", {"messages": three, "tools": TOOLS, "tool_choice": "required",
                                                          "temperature": temp, "seed": seed, "reasoning_effort": "off",
                                                          "max_tokens": 400})
            got = chat_call(b) if st == 200 else []
            several.append(len(got))
            expect(st == 200 and len(got) >= 1 and got[0] in OFFERED and b["choices"][0]["finish_reason"] == "tool_calls",
                   f"three URLs, required T={temp:g} seed {seed}: {got}")
        print(f"  info three URLs under required: {several} calls per reply (1 until 2026-12-23)", flush=True)
        for what, body in (("chat parallel_tool_calls false", {"tool_choice": "required", "parallel_tool_calls": False}),
                           ("chat named", {"tool_choice": {"type": "function", "function": {"name": "xx_fetch"}}}),
                           ("chat auto, parallel_tool_calls false", {"parallel_tool_calls": False})):
            st, b = http("POST", "/v1/chat/completions", dict({"messages": three, "tools": TOOLS, "temperature": 0.0,
                                                               "reasoning_effort": "off", "max_tokens": 400}, **body))
            got = chat_call(b) if st == 200 else []
            fin = b["choices"][0]["finish_reason"] if st == 200 else b
            expect(st == 200 and len(got) <= 1 and (len(got) == 0 or fin == "tool_calls") and
                   (len(got) == 1 or "auto" in what), f"three URLs, {what}: {got} finish {fin}")
        st, b = http("POST", "/v1/messages", {"max_tokens": 400, "tools": A_TOOLS, "temperature": 0.0,
                                              "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
                                              "thinking": {"type": "disabled"}, "messages": three})
        got = [c["name"] for c in b.get("content", []) if c.get("type") == "tool_use"] if st == 200 else []
        expect(st == 200 and len(got) == 1 and b.get("stop_reason") == "tool_use",
               f"three URLs, messages any with disable_parallel_tool_use: {got}")
        # auto, the conversation that called read_file (not offered) before: whatever the model does, no call as text
        for temp, seed, effort in ((0.0, 81, "off"), (1.0, 82, "off"), (0.0, 83, "high")):
            st, b = http("POST", "/v1/chat/completions", {"messages": MESSAGES, "tools": TOOLS, "temperature": temp,
                                                          "seed": seed, "reasoning_effort": effort, "max_tokens": 1500})
            msg = (b.get("choices") or [{}])[0].get("message", {}) if st == 200 else {}
            got = chat_call(b) if st == 200 else []
            content = msg.get("content") or ""
            expect(st == 200 and "<tool_call>" not in content and
                   (not got or b["choices"][0]["finish_reason"] == "tool_calls"),
                   f"auto T={temp:g} seed {seed} thinking {effort}: calls {got} (read_file is not offered), "
                   f"content {content[:80]!r}")

        next_turn_section()
    finally:
        server.kill()
        server.wait()
    print(f"{mode}: names returned under required/any: {names}; {time.perf_counter() - t_start:.1f} s of requests", flush=True)


def main():
    global EXE
    args = sys.argv[1:]
    if not args:
        print("usage: toolmask_real.py nibbler.exe default|bv|cache [model dir]")
        return 2
    EXE = args[0]
    mode = args[1] if len(args) > 1 else "default"
    run(mode, args[2] if len(args) > 2 else "")
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
