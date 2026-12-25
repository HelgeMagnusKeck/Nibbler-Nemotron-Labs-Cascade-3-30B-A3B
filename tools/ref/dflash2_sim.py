# dflash2_sim.py - the speed a drafter would reach, from dflash2_eval.py --save files made with stride 1: walks each
# reply round by round, picks the number of drafts from the drafter's confidence (calibrated on the other replies) and
# the cost of a verify step, and prints tokens per plain step's time.
# Usage: python -I tools/ref/dflash2_sim.py <file.npz> <drafter cost in plain steps> <cost of 1..8 rows, commas> [reply ...]
import sys
import numpy as np


def fit(prob, kept):   # share of kept drafts by confidence, slot j only where j - 1 was kept: monotone bins
    x, y = [], []
    for j in range(7):
        m = kept >= j
        x.append(prob[m, j]); y.append((kept[m] > j).astype(float))
    x, y = np.concatenate(x), np.concatenate(y)
    o = np.argsort(x)
    x, y = x[o], y[o]
    n = min(24, max(2, len(x) // 60))
    e = [a for a in np.array_split(np.arange(len(x)), n) if len(a)]
    cx, cy, w = [x[a].mean() for a in e], [y[a].mean() for a in e], [len(a) for a in e]
    i = 0
    st = []   # pool adjacent violators
    for a, b, c in zip(cx, cy, w):
        st.append([a, b, c])
        while len(st) > 1 and st[-2][1] > st[-1][1]:
            p, q = st.pop(), st.pop()
            t = p[2] + q[2]
            st.append([(p[0] * p[2] + q[0] * q[2]) / t, (p[1] * p[2] + q[1] * q[2]) / t, t])
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def run(prob, kept, cal, D, V, adapt=True):
    n = len(kept)
    i = tok = 0
    t = 0.0
    rounds = plain = rows = drafts = keep = 0
    lam = 1.0                      # tokens per plain step, running estimate: a round's time is worth lam tokens
    gain, pause, wait = 0.0, 0, 1  # does drafting pay at the moment? if not, plain steps with a probe now and then
    while i < n:
        if adapt and pause > 0:
            pause -= 1
            t += 1; tok += 1; i += 1; plain += 1
            continue
        p = np.interp(prob[i], cal[0], cal[1])
        c = np.cumprod(p)
        val = [1 + c[:k].sum() - lam * V[k] for k in range(8)]
        k = int(np.argmax(val))
        a = min(int(kept[i]), k)
        cost = V[k] + D
        t += cost; tok += a + 1; i += a + 1
        rounds += 1; rows += k + 1; drafts += k; keep += a
        gain = 0.8 * gain + 0.2 * ((a + 1) - cost)
        lam = 0.98 * lam + 0.02 * max(1.0, tok / t)
        if adapt and rounds > 4 and gain < -0.05:
            pause, wait, gain = 8 * wait, min(wait * 2, 4), 0.0
        elif gain > 0:
            wait = 1
    return tok / t, tok / max(1, rounds + plain), rows / max(1, rounds), keep, drafts, plain


def main():
    z = np.load(sys.argv[1])
    D = float(sys.argv[2])
    V = [float(x) for x in sys.argv[3].split(',')]
    names = [k[:-5] for k in z.files if k.endswith('_kept')]
    show = sys.argv[4:] or names
    print('%-10s %8s %8s %8s %8s %8s %8s   fixed k: 1..7 (tokens per plain step, drafter always on)' %
          ('reply', 'gated', 'no pause', 'tok/rnd', 'rows', 'kept/dr', 'plain'))
    for r in show:
        oth = [x for x in names if x != r] or names
        cal = fit(np.concatenate([z[x + '_prob'] for x in oth]), np.concatenate([z[x + '_kept'] for x in oth]))
        pr, ke = z[r + '_prob'], z[r + '_kept']
        g = run(pr, ke, cal, D, V)
        h = run(pr, ke, cal, D, V, adapt=False)
        fx = []
        for k in range(1, 8):
            i = t = 0
            while i < len(ke):
                i += min(int(ke[i]), k) + 1
                t += V[k] + D
            fx.append(i / t)
        print('%-10s %8.3f %8.3f %8.2f %8.2f %4d/%-5d %6d   %s' % (r, g[0], h[0], g[1], g[2], g[3], g[4], g[5],
                                                                ' '.join('%.2f' % f for f in fx)))


if __name__ == '__main__':
    main()
