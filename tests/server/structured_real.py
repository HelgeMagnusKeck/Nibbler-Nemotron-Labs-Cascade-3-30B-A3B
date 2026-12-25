# structured_real.py - structured output (docs/LEVERS.md 45, src/server/README.md "Structured output") on the REAL
# engine: response_format json_object and json_schema (nested, enum and const, anyOf, recursive $defs, array bounds,
# formats), strict tools (required, named, auto, parallel_tool_calls false), a format with tools, thinking off and on,
# plain and streamed, Responses text.format and Messages output_config.format / output_format, a raw completion, the
# cap cutting JSON, sampling at T = 1 and T = 3; every reply checked by the small JSON-schema checker below (no
# jsonschema package here). It starts nibbler (port 8093, never 8085), refuses a port that already answers, waits for
# /health, runs, and stops only that process. GPU: through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 400 python.exe -Is tests\server\structured_real.py
#        build\<name>\bin\nibbler.exe default|bv [model dir]
# default: the server's defaults (the engine's ThinkControl). bv: --ultra (block verification is always on) and
#   NIBBLER_THINK_CONTROL=0 (the server ends the thinking with a second pass, whose grammar starts at once).
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time

PORT = 8093
EXE = ""
FAILS = []
LOG = os.path.join(tempfile.gettempdir(), "structured_real_stderr.txt")


# ---- a small JSON-schema checker: the keywords the cases use -----------------------------------------------------

def _ref(root, ref):
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


FORMATS = {
    "date": r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])",
    "time": r"([01]\d|2[0-3]):[0-5]\d:([0-5]\d|60)(\.\d+)?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)?",
    "date-time": r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[Tt ]([01]\d|2[0-3]):[0-5]\d:([0-5]\d|60)(\.\d+)?"
                 r"(Z|z|[+-]([01]\d|2[0-3]):[0-5]\d)",
    "uuid": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    "email": r"[^@\s\"]+@[^@\s\"]+\.[^@\s\"]+",
    "ipv4": r"((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)",
}


def _type_ok(v, t):
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
            "null": v is None}[t]


def check(v, s, root=None, path="$"):
    """The first way v breaks schema s, or None."""
    root = root if root is not None else s
    if s is True or s == {}:
        return None
    if s is False:
        return f"{path}: no value allowed"
    if "$ref" in s:
        return check(v, _ref(root, s["$ref"]), root, path)
    if "type" in s:
        ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(_type_ok(v, t) for t in ts):
            return f"{path}: {json.dumps(v)[:40]} is not {ts}"
    if "enum" in s and v not in s["enum"]:
        return f"{path}: {json.dumps(v)[:40]} not in enum"
    if "const" in s and v != s["const"]:
        return f"{path}: {json.dumps(v)[:40]} is not the const"
    for key in ("anyOf", "oneOf"):
        if key in s:
            ok = [check(v, sub, root, path) is None for sub in s[key]]
            if (key == "anyOf" and not any(ok)) or (key == "oneOf" and sum(ok) != 1):
                return f"{path}: {key} {sum(ok)} of {len(ok)} match"
    for sub in s.get("allOf", []):
        e = check(v, sub, root, path)
        if e:
            return e
    if isinstance(v, dict):
        props = s.get("properties", {})
        for k in s.get("required", []):
            if k not in v:
                return f"{path}: missing {k}"
        for k, x in v.items():
            if k in props:
                e = check(x, props[k], root, f"{path}.{k}")
                if e:
                    return e
            elif s.get("additionalProperties") is False:
                return f"{path}: extra key {k}"
            elif isinstance(s.get("additionalProperties"), dict):
                e = check(x, s["additionalProperties"], root, f"{path}.{k}")
                if e:
                    return e
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 30):
            return f"{path}: {len(v)} items, not {s.get('minItems', 0)}..{s.get('maxItems', 'any')}"
        for i, x in enumerate(v):
            if "items" in s:
                e = check(x, s["items"], root, f"{path}[{i}]")
                if e:
                    return e
    if isinstance(v, str):
        if len(v) < s.get("minLength", 0) or len(v) > s.get("maxLength", 1 << 30):
            return f"{path}: length {len(v)}"
        if "pattern" in s and not re.search(s["pattern"], v):
            return f"{path}: {v!r} does not match {s['pattern']}"
        if s.get("format") in FORMATS and not re.fullmatch(FORMATS[s["format"]], v):
            return f"{path}: {v!r} is not a {s['format']}"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in s and v < s["minimum"] or "maximum" in s and v > s["maximum"]:
            return f"{path}: {v} out of [{s.get('minimum')}, {s.get('maximum')}]"
        if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"] or "exclusiveMaximum" in s and v >= s["exclusiveMaximum"]:
            return f"{path}: {v} out of the exclusive bounds"
    return None


def valid(text, schema):
    """(None, value) when text is one JSON value that schema allows, else (why, None)."""
    try:
        v = json.loads(text)
    except ValueError as e:
        return f"not JSON ({e}): {text[:80]!r}", None
    return check(v, schema), v


# ---- schemas -----------------------------------------------------------------------------------------------------

S_WEATHER = {"type": "object", "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer"},
                                              "sky": {"type": "string", "enum": ["clear", "cloudy", "rain", "snow"]}},
             "required": ["city", "temp_c", "sky"], "additionalProperties": False}
S_NESTED = {"type": "object", "properties": {
    "project": {"type": "string"},
    "owner": {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string", "format": "email"}},
              "required": ["name", "email"], "additionalProperties": False},
    "files": {"type": "array", "items": {"type": "object", "properties": {
        "path": {"type": "string"}, "lines": {"type": "integer", "minimum": 0}, "language": {"type": "string",
                                                                                              "enum": ["cpp", "cuda", "python", "cmake"]}},
        "required": ["path", "lines", "language"], "additionalProperties": False}, "minItems": 2, "maxItems": 4},
    "kind": {"const": "repository"}},
    "required": ["project", "owner", "files", "kind"], "additionalProperties": False}
S_ANYOF = {"type": "object", "properties": {
    "answer": {"anyOf": [{"type": "integer"}, {"type": "string", "enum": ["unknown"]}]},
    "note": {"type": ["string", "null"]}}, "required": ["answer", "note"], "additionalProperties": False}
S_TREE = {"$defs": {"node": {"type": "object", "properties": {
    "name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 3}},
    "required": ["name", "children"], "additionalProperties": False}},
    "$ref": "#/$defs/node"}
S_BOUNDS = {"type": "object", "properties": {"primes": {"type": "array", "items": {"type": "integer"}, "minItems": 3,
                                                        "maxItems": 5}},
            "required": ["primes"], "additionalProperties": False}
S_FORMATS = {"type": "object", "properties": {"day": {"type": "string", "format": "date"},
                                              "at": {"type": "string", "format": "date-time"},
                                              "id": {"type": "string", "format": "uuid"},
                                              "host": {"type": "string", "format": "ipv4"}},
             "required": ["day", "at", "id", "host"], "additionalProperties": False}
S_CHOICES = {"type": "object", "properties": {"color": {"enum": ["red", "green", "blue"]},
                                              "size": {"enum": ["s", "m", "l", "xl"]}, "ok": {"type": "boolean"}},
             "required": ["color", "size", "ok"], "additionalProperties": False}

READ_PARAMS = {"type": "object", "properties": {"path": {"type": "string"},
                                                "mode": {"type": "string", "enum": ["text", "binary"]}},
               "required": ["path", "mode"], "additionalProperties": False}
RUN_PARAMS = {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}},
              "required": ["command", "timeout_s"], "additionalProperties": False}
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the project", "strict": True,
                                           "parameters": READ_PARAMS}},
         {"type": "function", "function": {"name": "run_command", "description": "Run a shell command", "strict": True,
                                           "parameters": RUN_PARAMS}}]
PARAMS = {"read_file": READ_PARAMS, "run_command": RUN_PARAMS}
A_TOOLS = [{"name": t["function"]["name"], "description": t["function"]["description"], "strict": True,
            "input_schema": t["function"]["parameters"]} for t in TOOLS]
R_TOOLS = [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"], "strict": True,
            "parameters": t["function"]["parameters"]} for t in TOOLS]
ASK_READ = "Read the file src/main.cpp as text, please."


# ---- the server ----------------------------------------------------------------------------------------------------

def http(method, path, body=None, timeout=180):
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
    env = dict(os.environ, **env_extra)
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


def sse(raw):
    return [json.loads(line[6:]) for line in raw.split("\n") if line.startswith("data: ") and line[6:].strip().startswith("{")]


# ---- one reply of any family: (content, reasoning, calls [(name, args text)], stop) --------------------------------

def reply(api, st, b, stream):
    if st != 200:
        return None
    if api == "chat" and not stream:
        m = b["choices"][0]["message"]
        return (m.get("content") or "", m.get("reasoning_content") or "",
                [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []],
                b["choices"][0]["finish_reason"])
    if api == "chat":
        content, reasoning, calls, stop = "", "", {}, None
        for e in sse(b.get("raw", "")):
            ch = (e.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for c in d.get("tool_calls") or []:
                slot = calls.setdefault(c.get("index", 0), ["", ""])
                slot[0] += (c.get("function") or {}).get("name") or ""
                slot[1] += (c.get("function") or {}).get("arguments") or ""
            stop = ch.get("finish_reason") or stop
        return content, reasoning, [tuple(v) for _, v in sorted(calls.items())], stop
    if api == "messages" and not stream:
        text = "".join(c.get("text", "") for c in b["content"] if c["type"] == "text")
        think = "".join(c.get("thinking", "") for c in b["content"] if c["type"] == "thinking")
        calls = [(c["name"], json.dumps(c["input"])) for c in b["content"] if c["type"] == "tool_use"]
        return text, think, calls, b.get("stop_reason")
    if api == "messages":
        text, think, calls, stop, cur = "", "", [], None, None
        for e in sse(b.get("raw", "")):
            if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use":
                cur = [e["content_block"]["name"], ""]
                calls.append(cur)
            elif e.get("type") == "content_block_delta":
                d = e["delta"]
                text += d.get("text", "") if d["type"] == "text_delta" else ""
                think += d.get("thinking", "") if d["type"] == "thinking_delta" else ""
                if d["type"] == "input_json_delta" and cur:
                    cur[1] += d.get("partial_json", "")
            elif e.get("type") == "message_delta":
                stop = e["delta"].get("stop_reason") or stop
        return text, think, [tuple(c) for c in calls], stop
    if not stream:   # responses
        text = "".join(p.get("text", "") for o in b["output"] if o["type"] == "message" for p in o["content"]
                       if p["type"] == "output_text")
        calls = [(o["name"], o["arguments"]) for o in b["output"] if o["type"] == "function_call"]
        return text, "", calls, b["status"]
    text, calls, stop = "", [], None
    for e in sse(b.get("raw", "")):
        if e.get("type") == "response.output_text.delta":
            text += e.get("delta", "")
        elif e.get("type") == "response.output_item.done" and e["item"]["type"] == "function_call":
            calls.append((e["item"]["name"], e["item"]["arguments"]))
        elif e.get("type") in ("response.completed", "response.incomplete"):
            stop = e["response"]["status"]
    return text, "", calls, stop


def ask(api, body, stream=False):
    path = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}[api]
    if stream:
        body = dict(body, stream=True)
    t0 = time.perf_counter()
    st, b = http("POST", path, body)
    return reply(api, st, b, stream), st, b, (time.perf_counter() - t0) * 1000


def json_case(what, api, body, schema, stream=False, done=("stop", "end_turn", "completed")):
    r, st, b, ms = ask(api, body, stream)
    if r is None:
        expect(False, f"{what}: HTTP {st} {json.dumps(b)[:300]}")
        return None
    why, v = valid(r[0], schema)
    expect(why is None and r[3] in done and not r[2],
           f"{what}: {ms:.0f} ms, stop {r[3]}, {len(r[1])} chars of thinking: {why or json.dumps(v)[:160]}")
    return r


def call_case(what, api, body, stream=False, max_calls=None, names=None):
    r, st, b, ms = ask(api, body, stream)
    if r is None:
        expect(False, f"{what}: HTTP {st} {json.dumps(b)[:300]}")
        return None
    errs = []
    for name, args in r[2]:
        if name not in PARAMS or (names and name not in names):
            errs.append(f"name {name}")
            continue
        why, _ = valid(args, PARAMS[name])
        if why:
            errs.append(f"{name}: {why}")
    ok = len(r[2]) >= 1 and not errs and (max_calls is None or len(r[2]) <= max_calls) and \
        r[3] in ("tool_calls", "tool_use", "completed")
    expect(ok, f"{what}: {ms:.0f} ms, stop {r[3]}, calls {r[2]} {errs or ''}")
    return r


def chat(user, schema=None, name="answer", strict=True, effort="off", extra=None, fmt=None):
    body = {"messages": [{"role": "user", "content": user}], "reasoning_effort": effort, "max_tokens": 1500,
            "temperature": 0}
    if fmt is not None:
        body["response_format"] = fmt
    elif schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": strict, "schema": schema}}
    body.update(extra or {})
    return body


def run(mode, model_dir):
    args, env = (["--ultra"], {"NIBBLER_THINK_CONTROL": "0"}) if mode == "bv" else ([], {})
    server = start(env, args, model_dir)
    t_start = time.perf_counter()
    try:
        print("1. answer formats (chat, thinking off, T = 0)", flush=True)
        json_case("json_object", "chat", chat("Describe the planet Mars as a JSON object with three fields.",
                                              fmt={"type": "json_object"}), {"type": "object"})
        json_case("json_schema weather", "chat", chat("What is the weather like in Oslo in winter? Answer as JSON.", S_WEATHER),
                  S_WEATHER)
        json_case("json_schema nested (object, array of objects, enum, const, email)", "chat",
                  chat("Describe a small C++ and CUDA project with a few files as JSON.", S_NESTED), S_NESTED)
        json_case("json_schema anyOf and a nullable field", "chat",
                  chat("How many moons does Mars have? Answer as JSON.", S_ANYOF), S_ANYOF)
        json_case("json_schema recursive ($defs, $ref)", "chat",
                  chat("Give the folder tree of a small project (src with two files, tests with one) as JSON.", S_TREE), S_TREE)
        json_case("json_schema array bounds (3 to 5 items)", "chat",
                  chat("List the first ten prime numbers as JSON.", S_BOUNDS), S_BOUNDS)
        json_case("json_schema formats (date, date-time, uuid, ipv4)", "chat",
                  chat("Make up a log entry for a server start as JSON.", S_FORMATS), S_FORMATS)
        json_case("json_schema not strict", "chat", chat("What is the weather like in Rome? Answer as JSON.", S_WEATHER,
                                                         strict=False), S_WEATHER)
        st, b = http("POST", "/v1/completions", {"prompt": "A JSON object describing a cat:", "max_tokens": 300,
                                                 "temperature": 0, "response_format": {"type": "json_object"}})
        text = (b.get("choices") or [{}])[0].get("text", "") if st == 200 else ""
        why, _ = valid(text, {"type": "object"}) if st == 200 else (f"HTTP {st} {b}", None)
        expect(why is None, f"json_object on /v1/completions: {why or text[:120]!r}")

        print("2. thinking and streaming", flush=True)
        r = json_case("json_schema, thinking high", "chat",
                      chat("Think briefly, then: the weather in Cairo in summer, as JSON.", S_WEATHER, effort="high"), S_WEATHER)
        expect(r is not None and len(r[1]) > 0, "  thinking came before the JSON")
        json_case("json_schema, thinking high, budget 64 (the wrap-up, then the grammar)", "chat",
                  chat("Think about it, then: the weather in Lima, as JSON.", S_WEATHER, effort="high",
                       extra={"reasoning_budget_tokens": 64}), S_WEATHER)
        json_case("json_schema nested, streamed", "chat", chat("Describe a small CMake project as JSON.", S_NESTED), S_NESTED,
                  stream=True)
        json_case("json_schema, thinking high, streamed", "chat",
                  chat("Think briefly, then: the weather in Tokyo in spring, as JSON.", S_WEATHER, effort="high"), S_WEATHER,
                  stream=True)
        r, st, b, ms = ask("chat", chat("Describe a big project with many files as JSON.", S_NESTED, extra={"max_tokens": 24}))
        expect(r is not None and r[3] == "length" and r[0].lstrip().startswith("{") and valid(r[0], S_NESTED)[0] is not None,
               f"the cap cuts the JSON: stop {r and r[3]}, {r and r[0]!r}")

        print("3. sampling: the grammar holds at any temperature", flush=True)
        for seed in (1, 2, 3, 4):
            json_case(f"json_schema weather T=1 seed {seed}", "chat",
                      chat("The weather in Paris, as JSON.", S_WEATHER, extra={"temperature": 1.0, "seed": seed}), S_WEATHER)
        for seed in (11, 12, 13, 14, 15, 16):
            json_case(f"enums and a boolean at T=3 seed {seed}", "chat",
                      chat("Pick a color and a size, as JSON.", S_CHOICES, extra={"temperature": 3.0, "seed": seed}), S_CHOICES)

        print("4. strict tools", flush=True)
        call_case("chat required, thinking off", "chat", chat(ASK_READ, extra={"tools": TOOLS, "tool_choice": "required"}))
        call_case("chat required, parallel_tool_calls false", "chat",
                  chat("Read src/a.cpp and src/b.cpp.", extra={"tools": TOOLS, "tool_choice": "required",
                                                                "parallel_tool_calls": False}), max_calls=1)
        call_case("chat named run_command", "chat",
                  chat(ASK_READ, extra={"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "run_command"}}}),
                  names={"run_command"})
        call_case("chat auto (the model opens the call, the grammar holds its body)", "chat", chat(ASK_READ, extra={"tools": TOOLS}))
        call_case("chat auto, thinking high", "chat", chat(ASK_READ, effort="high", extra={"tools": TOOLS}))
        call_case("chat required, thinking high", "chat", chat(ASK_READ, effort="high", extra={"tools": TOOLS, "tool_choice": "required"}))
        call_case("chat required, streamed", "chat", chat(ASK_READ, extra={"tools": TOOLS, "tool_choice": "required"}), stream=True)
        for seed in (21, 22):
            call_case(f"chat required T=1 seed {seed}", "chat",
                      chat(ASK_READ, extra={"tools": TOOLS, "tool_choice": "required", "temperature": 1.0, "seed": seed}))

        print("5. a format with tools (answer or call)", flush=True)
        r, st, b, ms = ask("chat", chat("What is the weather like in Oslo? Answer as JSON; no tools needed.", S_WEATHER,
                                        extra={"tools": TOOLS}))
        ok = r is not None and ((not r[2] and valid(r[0], S_WEATHER)[0] is None) or
                                (r[2] and all(valid(a, PARAMS.get(n, {}))[0] is None for n, a in r[2])))
        expect(ok, f"format with tools, a question: {ms:.0f} ms, {'calls ' + str(r[2]) if r and r[2] else repr(r and r[0])}")
        r, st, b, ms = ask("chat", chat(ASK_READ, S_WEATHER, extra={"tools": TOOLS}))
        ok = r is not None and ((r[2] and all(valid(a, PARAMS.get(n, {}))[0] is None for n, a in r[2])) or
                                (not r[2] and valid(r[0], S_WEATHER)[0] is None))
        expect(ok, f"format with tools, a request to read: {ms:.0f} ms, {'calls ' + str(r[2]) if r and r[2] else repr(r and r[0])}")

        print("6. Responses and Messages", flush=True)
        rb = {"input": "The weather in Madrid, as JSON.", "reasoning": {"effort": "none"}, "max_output_tokens": 800,
              "temperature": 0, "text": {"format": {"type": "json_schema", "name": "weather", "strict": True, "schema": S_WEATHER}}}
        json_case("responses text.format", "responses", rb, S_WEATHER)
        json_case("responses text.format, streamed", "responses", rb, S_WEATHER, stream=True)
        call_case("responses strict tool, required", "responses",
                  {"input": ASK_READ, "reasoning": {"effort": "none"}, "max_output_tokens": 800, "temperature": 0,
                   "tools": R_TOOLS, "tool_choice": "required"})
        mb = {"max_tokens": 800, "temperature": 0, "thinking": {"type": "disabled"},
              "messages": [{"role": "user", "content": "The weather in Berlin, as JSON."}],
              "output_config": {"format": {"type": "json_schema", "schema": S_WEATHER}}}
        json_case("messages output_config.format", "messages", mb, S_WEATHER)
        json_case("messages output_config.format, streamed", "messages", mb, S_WEATHER, stream=True)
        old = {k: v for k, v in mb.items() if k != "output_config"}
        old["output_format"] = {"type": "json_schema", "schema": S_WEATHER}
        json_case("messages output_format (the beta's field)", "messages", old, S_WEATHER)
        call_case("messages strict tool, any", "messages",
                  {"max_tokens": 800, "temperature": 0, "thinking": {"type": "disabled"}, "tools": A_TOOLS,
                   "tool_choice": {"type": "any"}, "messages": [{"role": "user", "content": ASK_READ}]})
        call_case("messages strict tool, any, thinking on, streamed", "messages",
                  {"max_tokens": 2000, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 256},
                   "tools": A_TOOLS, "tool_choice": {"type": "any"}, "messages": [{"role": "user", "content": ASK_READ}]},
                  stream=True)

        print("7. refusals", flush=True)
        bad = {"type": "object", "properties": {"a": {"type": "banana"}}}
        st, b = http("POST", "/v1/chat/completions", chat("hi", bad))
        err = b.get("error") or {}
        expect(st == 400 and err.get("param") == "response_format" and "#/properties/a" in err.get("message", ""),
               f"an invalid schema: {st} {err.get('param')} {err.get('message', '')[:120]}")

        st, b = http("GET", "/metrics")
        g = (b.get("engine") or {}).get("grammar") if st == 200 else None
        print(f"  info /metrics engine.grammar: {g}", flush=True)
    finally:
        server.kill()
        server.wait()
    lines = [l.rstrip() for l in open(LOG, encoding="utf-8", errors="replace") if "nibbler: grammar" in l]
    for l in lines[:12]:
        print(f"  log {l}")
    print(f"{mode}: {len(lines)} grammars compiled; {time.perf_counter() - t_start:.1f} s of requests", flush=True)


def main():
    global EXE
    args = sys.argv[1:]
    if not args:
        print("usage: structured_real.py nibbler.exe default|bv [model dir]")
        return 2
    EXE = args[0]
    mode = args[1] if len(args) > 1 else "default"
    run(mode, args[2] if len(args) > 2 else "")
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
