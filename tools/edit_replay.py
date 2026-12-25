# edit_replay.py - lever 44 (docs/LEVERS.md, src/engine/README.md "Edit copy"): rename-everywhere edits and ordinary
# edits of a file shown in the prompt, each asked once, against nibbler on port 8096 (never 8085) started twice: with
# edit copy off (NIBBLER_EDIT_COPY=0) and on (the default). Prints per case the tokens, rounds, tokens per round, drafts
# kept / offered, the kept drafts of rounds that drafted from edit copy's proposals and the replacements it learnt
# (NIBBLER_TRACE's request lines), tok/s as a by-product, and whether the greedy texts are the same both times.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <basalt>\.venv\Scripts\python.exe -Is tools\edit_replay.py
#        build\<name>\bin\nibbler.exe [quick] [on] [off]
# quick: the four rename cases and two ordinary edits, greedy only; on / off: only that server. REPLAY_ARGS: nibbler's
# arguments (an environment variable, since gpu.ps1 would take arguments that start with - for its own); default
# "--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536 --slots 8". REPLAY_JSON=<path>: each server's results
# are kept in <path>.off.json / <path>.on.json, and a run of one server compares with the other's file when it exists.
# The C++ file is src/engine/policy.cpp as of master 7ba1965 (read with git show, so later edits do not change the
# cases, the same file as tools/numbered_replay.py); the JSONL, SQL and Python files are made here (fixed seeds).
import json
import os
import random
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


def http(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def start(exe, extra, trace, env_extra):
    env = dict(os.environ, NIBBLER_TRACE=trace, **env_extra)
    log_path = trace + ".log"
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            log.close()
            with open(log_path, encoding="utf-8", errors="replace") as f:
                tail = f.read()[-2000:]
            raise SystemExit("nibbler exited:\n" + tail)
        try:
            if http("/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 180:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 180 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(extra)}; {env_extra or 'defaults'})", flush=True)
    return server


def stop(server):
    server.terminate()
    try:
        server.wait(10)
    except subprocess.TimeoutExpired:
        server.kill()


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


# ------------------------------------------------------------------------------------------------ the files

def policy_cpp():
    return subprocess.run(["git", "-C", ROOT, "show", "7ba1965:src/engine/policy.cpp"], capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout.rstrip("\n")


def jsonl_file():
    rnd = random.Random(44)
    names = ["bolt", "nut", "washer", "screw", "bracket", "hinge", "spring", "clamp", "gasket", "rivet", "pin", "valve"]
    lines = []
    for i in range(1, 61):
        rec = {"id": i, "sku": f"{rnd.choice('ABCDEFG')}-{rnd.randint(1000, 9999)}",
               "name": f"{rnd.choice(names)} {rnd.choice(['M3', 'M4', 'M5', 'M6', 'M8', 'M10'])}",
               "qty": rnd.randint(0, 500), "price": round(rnd.uniform(0.05, 25.0), 2),
               "bin": f"{rnd.choice('RSTUV')}{rnd.randint(1, 40):02d}"}
        lines.append(json.dumps(rec))
    return "\n".join(lines)


def sql_file():
    rnd = random.Random(12)
    out = ["CREATE TABLE customers (\n    cust_id INTEGER PRIMARY KEY,\n    name TEXT NOT NULL,\n    city TEXT\n);",
           "CREATE TABLE orders (\n    order_id INTEGER PRIMARY KEY,\n    cust_id INTEGER NOT NULL REFERENCES customers(cust_id),\n"
           "    placed_at TEXT NOT NULL,\n    total_cents INTEGER NOT NULL\n);",
           "CREATE INDEX orders_by_cust ON orders(cust_id);"]
    cities = ["Berlin", "Hamburg", "Munich", "Cologne", "Leipzig", "Dresden", "Bremen", "Kiel"]
    for q in range(18):
        kind = q % 4
        if kind == 0:
            out.append(f"-- orders of customer {rnd.randint(1, 900)}\nSELECT o.order_id, o.placed_at, o.total_cents\n"
                       f"FROM orders o\nWHERE o.cust_id = {rnd.randint(1, 900)}\nORDER BY o.placed_at DESC;")
        elif kind == 1:
            out.append(f"-- revenue per customer in {rnd.choice(cities)}\nSELECT c.cust_id, c.name, SUM(o.total_cents) AS cents\n"
                       f"FROM customers c\nJOIN orders o ON o.cust_id = c.cust_id\nWHERE c.city = '{rnd.choice(cities)}'\n"
                       f"GROUP BY c.cust_id, c.name\nHAVING SUM(o.total_cents) > {rnd.randint(1000, 90000)};")
        elif kind == 2:
            out.append(f"-- customers without orders since {2020 + rnd.randint(0, 5)}\nSELECT c.cust_id, c.name\nFROM customers c\n"
                       f"WHERE NOT EXISTS (\n    SELECT 1 FROM orders o\n    WHERE o.cust_id = c.cust_id AND o.placed_at >= "
                       f"'{2020 + rnd.randint(0, 5)}-01-01'\n);")
        else:
            out.append(f"-- move orders from customer {rnd.randint(1, 900)}\nUPDATE orders SET cust_id = {rnd.randint(1, 900)}\n"
                       f"WHERE cust_id = {rnd.randint(1, 900)} AND total_cents < {rnd.randint(100, 5000)};")
    return "\n\n".join(out)


def py_file():
    return '''"""settings.py - a small typed settings store with defaults, overrides from the environment and a JSON file."""
import json
import os

DEFAULTS = {"port": 8085, "ctx": 65536, "slots": 8, "host": "127.0.0.1", "log": "info", "cache_mib": 512}


class Settings:
    def __init__(self, path=None):
        self._values = dict(DEFAULTS)
        self._path = path
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self._values.update(json.load(f))

    def get_value(self, key, default=None):
        """The value of key: the environment first (NIBBLER_<KEY>), then the file, then the default."""
        env = os.environ.get("NIBBLER_" + key.upper())
        if env is not None:
            return type(DEFAULTS.get(key, ""))(env) if key in DEFAULTS else env
        return self._values.get(key, default)

    def port(self):
        return int(self.get_value("port"))

    def ctx(self):
        return int(self.get_value("ctx"))

    def slots(self):
        return max(1, int(self.get_value("slots")))

    def host(self):
        return str(self.get_value("host"))

    def log_level(self):
        level = str(self.get_value("log", "info")).lower()
        return level if level in ("debug", "info", "warn", "error") else "info"

    def cache_bytes(self):
        return int(self.get_value("cache_mib")) << 20

    def describe(self):
        keys = sorted(DEFAULTS)
        return "\\n".join(f"{k} = {self.get_value(k)!r}" for k in keys)

    def save(self):
        if not self._path:
            raise ValueError("no path to save to")
        data = {k: self.get_value(k) for k in DEFAULTS}
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def load(path=None):
    s = Settings(path)
    if s.get_value("slots") is None or s.get_value("ctx") is None:
        raise ValueError("incomplete settings")
    return s


def main():
    s = load(os.environ.get("NIBBLER_SETTINGS"))
    print(s.describe())
    print("listening on", s.get_value("host"), s.get_value("port"))


if __name__ == "__main__":
    main()'''


# ------------------------------------------------------------------------------------------------ the cases

def ask(fname, lang, text, task, temperature=0.0, seed=42):
    user = f"This is {fname}:\n\n```{lang}\n{text}\n```\n\n{task}"
    return {"messages": [{"role": "user", "content": user}], "max_tokens": 7000, "seed": seed,
            "temperature": temperature, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}


def cases(quick):
    pol, jl, sql, py = policy_cpp(), jsonl_file(), sql_file(), py_file()
    whole = " Reply with the whole new file in one ```{} block, and nothing else."
    c = [
        ("rename, C++ (max_drafts, 13x)", ask("src/engine/policy.cpp", "cpp", pol,
                                              "Rename `max_drafts` to `draft_cap` everywhere in this file." + whole.format("cpp"))),
        ("rename, JSONL key (qty, 60x)", ask("stock.jsonl", "json", jl,
                                             "Rename the key \"qty\" to \"quantity\" in every record." + whole.format("json"))),
        ("rename, SQL column (cust_id)", ask("queries.sql", "sql", sql,
                                             "Rename the column `cust_id` to `customer_id` everywhere." + whole.format("sql"))),
        ("rename, Python method (get_value)", ask("settings.py", "python", py,
                                                  "Rename the method `get_value` to `lookup` everywhere." + whole.format("python"))),
        ("edit, C++ functions (2 changes)", ask("src/engine/policy.cpp", "cpp", pol,
                                                "Rename `kOffsetWeight` to `kBlend` in the functions from `RoundCost::ms` through "
                                                "`DraftCalibration::update`, and make `RoundCost::observe` also return early when "
                                                "`ms` is not finite (std::isfinite). Reply with only those functions as changed, in "
                                                "one ```cpp block, and nothing else.")),
        ("edit, JSONL one record", ask("stock.jsonl", "json", jl,
                                       "Set the price of the record with id 17 to 9.99 and its bin to \"Z01\"." + whole.format("json"))),
    ]
    if not quick:
        c += [
            ("edit, C++ whole file (1 check)", ask("src/engine/policy.cpp", "cpp", pol,
                                                   "Make `RoundCost::observe` return early when `ms` is not finite (std::isfinite)."
                                                   + whole.format("cpp"))),
            ("edit, Python (1 function)", ask("settings.py", "python", py,
                                              "Make `slots()` also cap the value at 64." + whole.format("python"))),
            ("rename, C++ (max_drafts), T 1", ask("src/engine/policy.cpp", "cpp", pol,
                                                  "Rename `max_drafts` to `draft_cap` everywhere in this file." + whole.format("cpp"),
                                                  temperature=1.0, seed=43)),
            ("rename, JSONL key (qty), T 1", ask("stock.jsonl", "json", jl,
                                                 "Rename the key \"qty\" to \"quantity\" in every record." + whole.format("json"),
                                                 temperature=1.0, seed=44)),
        ]
    return c


def run_all(exe, extra, env_extra, the_cases):
    trace = os.path.join(tempfile.gettempdir(), f"edit_replay_{os.getpid()}_{len(env_extra)}.trace")
    server = start(exe, extra, trace, env_extra)
    res = []
    try:
        for name, b in the_cases:
            seen = len(trace_requests(trace))
            _, r = http("/v1/chat/completions", b)
            t = r.get("timings", {})
            req = {}
            for _ in range(50):   # the trace is written when the batch falls idle, right after the reply
                reqs = trace_requests(trace)
                if len(reqs) > seen:
                    req = reqs[-1]
                    break
                time.sleep(0.1)
            n = t.get("predicted_n", 0)
            rounds = int(req.get("rounds", 0)) or None
            res.append({"name": name, "n": n, "rounds": rounds, "tpr": n / rounds if rounds else None,
                        "offered": t.get("draft_n", 0), "kept": t.get("draft_n_accepted", 0),
                        "edit_kept": int(req.get("edit_kept", 0)), "learnt": int(req.get("edit_learnt", 0)),
                        "tok_s": t.get("predicted_per_second", 0.0),
                        "text": r["choices"][0]["message"].get("content") or ""})
            x = res[-1]
            print(f"  {name:36} {x['n']:6} {x['rounds'] or '?':>6} {x['tpr'] or 0:9.2f} {x['kept']:>7} / {x['offered']:<7} "
                  f"{x['edit_kept']:>9} {x['learnt']:>7} {x['tok_s']:8.1f}", flush=True)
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
    quick = "quick" in args[1:]
    want_on, want_off = "on" in args[1:], "off" in args[1:]
    if not want_on and not want_off:
        want_on = want_off = True
    extra = os.environ.get("REPLAY_ARGS", DEFAULT_ARGS).split()
    the_cases = cases(quick)
    head = f"  {'case':36} {'tokens':>6} {'rounds':>6} {'tok/round':>9} {'kept / offered':>17} {'edit kept':>9} {'learnt':>7} {'tok/s':>8}"
    off = on = None
    keep = os.environ.get("REPLAY_JSON")

    def saved(side):
        if keep and os.path.exists(f"{keep}.{side}.json"):
            with open(f"{keep}.{side}.json", encoding="utf-8") as f:
                return json.load(f)
        return None

    def save(side, res):
        if keep:
            with open(f"{keep}.{side}.json", "w", encoding="utf-8") as f:
                json.dump(res, f)
    if want_off:
        print("edit copy off (NIBBLER_EDIT_COPY=0)")
        print(head)
        off = run_all(exe, extra, {"NIBBLER_EDIT_COPY": "0"}, the_cases)
        save("off", off)
    if want_on:
        print("edit copy on (the default)")
        print(head)
        on = run_all(exe, extra, {}, the_cases)
        save("on", on)
    off = off or saved("off")
    on = on or saved("on")
    if off and on:
        print("\ncase                                  tok/round off -> on    rounds off -> on   same text")
        for a, b in zip(off, on):
            same = "yes" if a["text"] == b["text"] else ("no (sampled)" if "T 1" in a["name"] else "NO")
            print(f"  {a['name']:36} {a['tpr'] or 0:8.2f} -> {b['tpr'] or 0:<8.2f} {a['rounds'] or 0:>6} -> {b['rounds'] or 0:<6} {same}")


if __name__ == "__main__":
    main()
