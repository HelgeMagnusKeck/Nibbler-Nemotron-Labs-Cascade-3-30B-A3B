# Replays decode rounds recorded with NIBBLER_SOURCE_TRACE (src/engine/README.md "Both draft sources in one round",
# docs/LEVERS.md 11): per round the draft source taken and both sources' offers, so it can tell what the source not
# taken would have kept. The first emitted token of a round is the target's own choice for row 0 whatever the drafts
# were, and the later rounds continue the text: exact for greedy rows and the match rule, an estimate for speculative
# sampling's rows (each emitted token is still a draw from the target).
#   leaves   the lever's leaves: how often the other source's first draft was right where the chain kept nothing, the
#            gain with free rows and with the A13 rule (chance x T(W) >= E x (T(W+1) - T(W)), the chance = the hit rate
#            of its bin, as online calibration would learn it)
#   choice   a perfect choice of the source per round (the other source sized as the policy sized it, taken when it
#            writes more and more tokens per ms): an upper bound for any choice rule
#   judge N  the lookup's class learning (lookup.cpp WindowPolicy) replayed, with matches of N+ tokens also judged
#            against the rounds they did not draft (N = 0: off, the policy as recorded). A round where the replay
#            chooses otherwise takes its outcome from the text; the round after a broken lookup round without the
#            drafter block has no DFlash drafts. Wide rounds (> 32 rows) are taken as they ran.
# Each request is named by the replies file the driver wrote (a JSON list of objects with "name"), else req<i>.
# usage: python -I tools\source_replay.py leaves|choice|judge N <trace.tsv>[=<replies.json>] ...
import collections, json, sys


def parse(path):
    reqs = []
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "B":
            reqs.append({"prompt": int(f[2]), "sampled": int(f[3]), "rs": int(f[4]), "rounds": []})
        elif f[0] == "R" and reqs:
            ints = lambda s: [int(x) for x in s.split(",")] if s else []
            flts = lambda s: [float(x) for x in s.split(",")] if s else []
            reqs[-1]["rounds"].append(dict(
                pos=int(f[2]), sampled=int(f[3]), rs=int(f[4]), forced=int(f[5]), src=int(f[6]), d=int(f[7]),
                leaves=int(f[8]), taken=int(f[9]), acc=int(f[10]), finish=int(f[11]), ms=float(f[12]), rows=int(f[13]),
                drafter=int(f[14]), dflash=int(f[15]), vflash=float(f[16]), dlook=int(f[17]), vlook=float(f[18]),
                match=int(f[19]), avail=int(f[20]), la=float(f[21]), c1=float(f[22]), E=float(f[23]), T=float(f[24]),
                T1=float(f[25]), tokens=ints(f[26]), D=ints(f[27]), q=flts(f[28]), alt=ints(f[29]), altq=flts(f[30]),
                L=ints(f[31])))
    return reqs


def lcp(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


# policy.cpp kRound (one slot, ms by rows) and kDrafterMs
KR = [(1, 19.1), (8, 26.9), (9, 30.0), (32, 48.4)]


def prior(w, drafter):
    w = max(1, min(32, w))
    for (a, x), (b, y) in zip(KR, KR[1:]):
        if w <= b:
            return (x + (y - x) * (w - a) / (b - a) if w > a else x) + (1.5 if drafter else 0.0)


# lookup.cpp kPrior, kPriorWeight, kMemory, length classes
KP = [0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.95, 0.99]


class Policy:
    def __init__(self):
        self.ok = [p * 4.0 for p in KP]
        self.bad = [(1 - p) * 4.0 for p in KP]

    @staticmethod
    def cls(L, conf):
        if conf and L >= 16:
            return 7
        return max(L, 1) - 1 if L <= 3 else 3 if L <= 5 else 4 if L <= 8 else 5 if L <= 15 else 6

    def acc(self, L, conf):
        c = self.cls(L, conf)
        return self.ok[c] / (self.ok[c] + self.bad[c])

    def update(self, L, offered, accepted, rejected, conf):
        if offered <= 0:
            return
        c = self.cls(L, conf)
        self.ok[c] += accepted
        self.bad[c] += 1.0 if rejected else 0.0
        t = self.ok[c] + self.bad[c]
        if t > 64.0:
            self.ok[c] *= 64.0 / t
            self.bad[c] *= 64.0 / t

    def drafts(self, L, maxd, cost, conf):
        best, bd = 1.0 / cost(1, True), 0
        if L > 0 and maxd > 0:
            a, e, term = self.acc(L, conf), 1.0, 1.0
            for d in range(1, maxd + 1):
                term *= a
                e += term
                v = e / cost(1 + d, True)
                if v > best:
                    best, bd = v, d
        return bd, best


def group(name):
    for k in ("new code", "rewrite", "edit", "tests", "think"):
        if k in name:
            return k
    return name


def load(args):
    out = []
    for a in args:
        tr, _, rj = a.partition("=")
        names = [o["name"] for o in json.load(open(rj, encoding="utf-8"))] if rj else []
        for i, req in enumerate(parse(tr)):
            req["name"] = names[i] if i < len(names) else "req%d" % i
            out.append(req)
    return out


def leaves(reqs):
    G = collections.defaultdict(collections.Counter)
    cand = collections.defaultdict(list)
    for req in reqs:
        key = (group(req["name"]), "sampled" if req["sampled"] else "greedy")
        S = G[key]
        for r in req["rounds"]:
            if r["forced"]:
                continue
            S["rounds"] += 1; S["tokens"] += len(r["tokens"]); S["ms"] += r["ms"]
            t0, D, L = r["tokens"][0], r["D"], r["L"][:r["avail"]]
            stop0 = r["finish"] != 0 and len(r["tokens"]) == 1
            if r["src"] == 2 and D:   # lookup drafted, DFlash drafts at hand
                miss = r["acc"] == 0 and not stop0
                hit = miss and D[0] == t0
                S["l_miss"] += miss; S["l_hit"] += hit
                if (not L or D[0] != L[0]) and r["rows"] <= 32:
                    cand[key].append((r["c1"], hit, r["E"], r["T"], r["T1"]))
            elif r["src"] == 1 and L:   # DFlash drafted beside a lookup proposal
                offered = r["alt"][:r["leaves"]]
                miss = r["acc"] == 0 and r["taken"] == 0 and not stop0
                hit = miss and L[0] == t0 and L[0] not in offered
                S["d_miss"] += miss; S["d_hit"] += hit
                if L[0] != D[0] and L[0] not in offered:
                    cand[key].append((r["la"], hit, r["E"], r["T"], r["T1"]))
    print("| group | sampling | rounds | tokens / round | lookup kept 0 / DFlash d1 right | DFlash kept 0 / lookup L1 right"
          " | every hit, rows free | A13 rule |")
    print("| --- | --- | ---: | ---: | --- | --- | ---: | ---: |")
    tot = collections.Counter()
    for key in sorted(G):
        S = G[key]
        bins = collections.defaultdict(lambda: [0, 0])
        for x in cand[key]:
            b = bins[min(9, int(x[0] * 10))]; b[0] += 1; b[1] += x[1]
        g, dms = 0, 0.0
        for x in cand[key]:
            n, h = bins[min(9, int(x[0] * 10))]
            if h / n * x[3] >= x[2] * (x[4] - x[3]):
                g += x[1]; dms += x[4] - x[3]
        S["g"], S["dms"] = g, dms
        tot.update(S)
    for key in sorted(G) + [("all", "")]:
        S = G[key] if key in G else tot
        free = S["l_hit"] + S["d_hit"]
        rule = (S["tokens"] + S["g"]) / (S["ms"] + S["dms"]) / (S["tokens"] / S["ms"]) - 1
        print("| %s | %s | %d | %.2f | %d / %d | %d / %d | +%.2f %% | %+.2f %% |" % (
            key[0], key[1], S["rounds"], S["tokens"] / S["rounds"], S["l_miss"], S["l_hit"], S["d_miss"], S["d_hit"],
            100.0 * free / S["tokens"], 100.0 * rule))


def replay(reqs, step):
    # step(r, cont, state) -> (reach, ms) for each round the replay runs; it lands where it lands and pays a later
    # round's span pro rata
    tot = collections.defaultdict(collections.Counter)
    for req in reqs:
        R = req["rounds"]
        cat, starts = [], []
        for r in R:
            starts.append(len(cat)); cat += r["tokens"]
        t = tot[req["name"] + (" (sampled)" if req["sampled"] else " (greedy)")]
        t["tokens"] += len(cat); t["ms"] += sum(r["ms"] for r in R)
        state = {"pol": Policy(), "conf": False, "haveD": True}
        i = pos = 0
        sim = 0.0
        while i < len(R):
            if starts[i] != pos:
                j = i - 1
                sim += (starts[i] - pos) / len(R[j]["tokens"]) * R[j]["ms"]; pos = starts[i]
                continue
            reach, ms, switched = step(R[i], cat[starts[i]:starts[i] + 200], state)
            t["switched"] += switched
            sim += ms; pos += min(reach, len(cat) - pos)
            while i < len(R) and starts[i] < pos:
                i += 1
            if i == len(R) and pos < len(cat):
                sim += (len(cat) - pos) / len(R[-1]["tokens"]) * R[-1]["ms"]; pos = len(cat)
        t["sim"] += sim
    a = collections.Counter()
    for n, t in tot.items():
        print("%-32s switched %4d  tokens per ms %+6.1f %%" % (n, t["switched"], 100 * (t["ms"] / t["sim"] - 1)))
        a.update(t)
    print("%-32s switched %4d  tokens per ms %+6.1f %%" % ("all", a["switched"], 100 * (a["ms"] / a["sim"] - 1)))


def choice_step(r, cont, state):
    off = r["ms"] - prior(r["rows"], r["drafter"])
    reach, ms = len(r["tokens"]), r["ms"]
    if r["forced"] or r["rows"] > 32:
        return reach, ms, 0
    alt = None
    if r["src"] == 1 and r["L"]:
        d = r["dlook"] if r["dlook"] > 0 else min(r["avail"], 7)
        L = r["L"][:min(r["avail"], d, 32)]
        alt = (min(lcp(L, cont), len(L)) + 1, len(L))
    elif r["src"] == 2 and r["D"]:
        d = r["dflash"] if r["dflash"] > 0 else 7
        alt = (min(lcp(r["D"][:d], cont), d) + 1, d)
    if alt:
        reach2, d = alt
        ms2 = prior(1 + d, True) + off
        if reach2 > reach and reach2 / ms2 > reach / ms:
            return reach2, ms2, 1
    return reach, ms, 0


def judge_step(n_min):
    def step(r, cont, st):
        pol = st["pol"]
        if r["forced"] or r["rows"] > 32:   # as it ran
            if r["src"] == 2:
                pol.update(r["match"], r["d"], r["acc"], r["finish"] == 0 and r["acc"] < r["d"], st["conf"])
                st["conf"] = r["d"] >= 15 and r["acc"] == r["d"]
            else:
                st["conf"] = False
            st["haveD"] = bool(r["drafter"])
            return len(r["tokens"]), r["ms"], 0
        offp = r["T"] - prior(r["rows"], r["drafter"])   # the policy's learnt offset at the time
        cost = lambda w, dr: max(1.0, prior(w, dr) + offp)
        L = r["L"][:r["avail"]]
        conf = st["conf"] and r["match"] >= 16
        dl, vl = pol.drafts(r["match"], min(r["avail"], 31), cost, conf) if L else (0, 0.0)
        vf = r["vflash"] if (st["haveD"] and r["D"] and r["dflash"] > 0) else 0.0
        src = 1 if vf > 0 and (dl == 0 or vf >= vl) else 2 if dl > 0 else 0
        switched = 0
        if src == r["src"] and (src != 2 or dl == r["d"]):
            reach, ms, d, acc, drafter = len(r["tokens"]), r["ms"], r["d"], r["acc"], bool(r["drafter"])
            rej = r["finish"] == 0 and acc < d
        else:
            switched = 1
            off = r["ms"] - prior(r["rows"], r["drafter"])
            if src == 2:
                d = min(dl, len(L)); g = lcp(L[:d], cont); acc = min(g, d); rej = g < d
                drafter = not (d + 1 >= 8 and pol.acc(r["match"], conf) >= 0.8)
                reach, ms = acc + 1, prior(1 + d, drafter) + off
            elif src == 1:
                d = r["dflash"]; g = lcp(r["D"][:d], cont); acc = min(g, d); rej = g < d; drafter = True
                reach, ms = acc + 1, prior(1 + d, True) + off
            else:
                d = acc = 0; rej = False; drafter = True; reach, ms = 1, prior(1, True) + off
        if src == 2:
            pol.update(r["match"], d, acc, rej, conf)
            st["conf"] = d >= 15 and acc == d
        else:
            st["conf"] = False
            if n_min > 0 and L and r["match"] >= n_min:   # generate.cpp kPassiveMatch: judged against the round
                k = lcp(L, cont[:reach])
                pol.update(r["match"], k + 1 if k < reach else k, k, k < reach, False)
        st["haveD"] = drafter
        return reach, ms, switched
    return step


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: source_replay.py leaves|choice|judge N <trace.tsv>[=<replies.json>] ...")
    what = sys.argv[1]
    if what == "leaves":
        leaves(load(sys.argv[2:]))
    elif what == "choice":
        replay(load(sys.argv[2:]), choice_step)
    elif what == "judge":
        replay(load(sys.argv[3:]), judge_step(int(sys.argv[2])))
    else:
        sys.exit("leaves, choice or judge N")
