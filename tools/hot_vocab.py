"""The drafter's hot-vocabulary order (src/kern/draft README "Hot vocabulary", "Hot ids from the model's own output").

draft_screen_build takes the 33 added tokens, then the order in src/kern/draft/hot_vocab.inc, then the merge ranks
(0, 1, 2, ...) until the hot set is full. Only drafts depend on it: the target verifies every token.

  text   python -I tools/hot_vocab.py text <model dir> <out .inc> <root> [root ...] [--max-bytes N]
         The first order (2026-12-09, the .inc up to commit ca0a8a8): tokenizes the text files under each root (code,
         Markdown, JSON, ...; at most --max-bytes per root, files sorted by name; folders named tests, docs, lab,
         probe, build, golden, research and the like are skipped, so test prompts and outputs never shape the set)
         with the model's tiktoken.model ranks and a pre-split close to the tokenizer's (Python's re instead of
         \\p{L}: letters = [^\\W\\d_]), and writes the ids seen at least twice by count (ties: id). It counted the
         Python 3.14 standard library (25 MB) and the owner's Privat repositories (25 MB).
  gen    python -I tools/hot_vocab.py gen --port P --prompts tools/hot_vocab_prompts.txt --out answers.jsonl
             [--modes greedy,sampled,think] [--max-tokens 800] [--think-tokens 1200] [--conc 8] [--seconds S]
         Sends every prompt of the file to a running server once per mode and stores the answer's thinking, text and
         token ids (the server's /tokenize of each) as JSON lines. greedy: T 0, effort off; sampled: the server's
         default sampling, seed 1000 + line, effort off; think: the same sampling with thinking on (effort low),
         --think-tokens. A prompt line starting with "think: " runs with thinking on in every mode. Jobs already in
         --out are skipped (it appends), so short server sessions add up; --seconds stops sending new jobs.
  rank   python -I tools/hot_vocab.py rank answers.jsonl [...] --base <old .inc> [--min-count 1] [--inc out] [--bin out]
         The ids the model wrote by count (ties: id), then the base order's other ids. --inc: the C list for
         src/kern/draft/hot_vocab.inc; --bin: int32 ids for NIBBLER_DRAFT_VOCAB_ORDER (A B runs with one binary).
  cover  python -I tools/hot_vocab.py cover eval.jsonl [...] --orders a.inc b.bin [--sizes 65536,98304,131072]
         The share of the tokens in gen files (answers to held-out prompts) that lie in the engine's hot set of N
         rows for each order (the set draft_screen_build makes).
"""

import argparse
import array
import base64
import collections
import concurrent.futures
import json
import os
import re
import struct
import time
import urllib.request

SKIP = {'.git', 'build', 'node_modules', 'golden', '__pycache__', 'bin', 'obj', '.vs', 'site-packages', 'research',
        'dist', 'tests', 'docs', 'lab', 'probe'}
EXTS = {'.py', '.md', '.cpp', '.h', '.hpp', '.cu', '.cuh', '.cs', '.ts', '.js', '.ps1', '.json', '.txt', '.rs', '.c',
        '.go', '.java', '.html', '.css', '.yaml', '.yml', '.toml', '.cmake', '.sh', '.xml'}
SPLIT = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:[^\r\n\w]|_)?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+"
                   r"|\s+(?!\S)|\s+")
VOCAB, ADDED0, ADDED = 248320, 248044, 33


def write_inc(path, order, header):
    with open(path, 'w', encoding='ascii', newline='\n') as f:
        f.write('// ' + header + '\n')
        for k in range(0, len(order), 16):
            f.write(','.join(str(i) for i in order[k:k + 16]) + ',\n')


def text(a) -> None:
    ranks = {}
    with open(os.path.join(a.model, 'tiktoken.model'), 'rb') as f:
        for line in f:
            b64, r = line.split()
            ranks[base64.b64decode(b64)] = int(r)

    def bpe(piece: bytes) -> list:
        r = ranks.get(piece)
        if r is not None:
            return [r]
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                rr = ranks.get(parts[i] + parts[i + 1])
                if rr is not None and (best is None or rr < best):
                    best, bi = rr, i
            if bi < 0:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        return [ranks[p] for p in parts]

    counts = array.array('q', [0]) * VOCAB
    cache, total = {}, 0
    for root in a.roots:
        budget = a.max_bytes
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in SKIP and not d.startswith('Nibbler-pr'))
            for fn in sorted(fns):
                if os.path.splitext(fn)[1].lower() not in EXTS:
                    continue
                p = os.path.join(dp, fn)
                try:
                    if os.path.getsize(p) > 400_000:
                        continue
                    with open(p, encoding='utf-8') as f:
                        t = f.read()
                except (OSError, UnicodeDecodeError):
                    continue
                budget -= len(t)
                if budget < 0:
                    break
                for m in SPLIT.finditer(t):
                    s = m.group().encode('utf-8')
                    ids = cache.get(s)
                    if ids is None:
                        ids = bpe(s)
                        if len(cache) < 2_000_000:
                            cache[s] = ids
                    for i in ids:
                        counts[i] += 1
                    total += len(ids)
            if budget < 0:
                break
    order = sorted((i for i in range(ADDED0) if counts[i] >= 2), key=lambda i: (-counts[i], i))
    write_inc(a.out, order, 'generated by tools/hot_vocab.py text: token ids seen at least twice in %d tokens of local '
              'text, by count (%d ids)' % (total, len(order)))
    print('tokens', total, 'ids', len(order))


def read_prompts(path):
    with open(path, encoding='utf-8') as f:
        return [ln.rstrip('\r\n') for ln in f if ln.strip() and not ln.startswith('#')]


def post(port, path, body, timeout=600):
    req = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(a) -> None:
    prompts = read_prompts(a.prompts)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            for ln in f:
                r = json.loads(ln)
                done.add((r['prompt'], r['mode']))
    jobs = [(i, p, m) for m in a.modes.split(',') for i, p in enumerate(prompts) if (i, m) not in done]
    stop = time.monotonic() + a.seconds if a.seconds else None

    def one(job):
        i, p, m = job
        if stop and time.monotonic() > stop:
            return None
        think = m == 'think' or p.startswith('think: ')
        p = p.removeprefix('think: ')
        body = {'messages': [{'role': 'user', 'content': p}], 'seed': 1000 + i, 'cache_prompt': False,
                'max_tokens': a.think_tokens if think else a.max_tokens,
                'reasoning_effort': 'low' if think else 'off'}
        if m == 'greedy':
            body['temperature'] = 0
        msg = post(a.port, '/v1/chat/completions', body)['choices'][0]['message']
        th, tx = msg.get('reasoning_content') or '', msg.get('content') or ''
        ids = []
        for t in (th, tx):   # the thinking the server splits off is the model's writing too
            if t:
                ids += post(a.port, '/tokenize', {'content': t, 'parse_special': False})['tokens']
        return {'prompt': i, 'mode': m, 'think': th, 'text': tx, 'ids': ids}

    n = k = 0
    with open(a.out, 'a', encoding='utf-8', newline='\n') as out, \
            concurrent.futures.ThreadPoolExecutor(a.conc) as ex:
        for rec in ex.map(one, jobs):
            if rec is None:
                continue
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out.flush()
            n += len(rec['ids'])
            k += 1
    print('%d of %d answers (%d were there), %d tokens -> %s' % (k, len(jobs), len(done), n, a.out))


def load_ids(paths):
    for p in paths:
        with open(p, encoding='utf-8') as f:
            for ln in f:
                yield json.loads(ln)['ids']


def read_order(path):
    if path.endswith('.bin'):
        with open(path, 'rb') as f:
            b = f.read()
        return list(struct.unpack('<%di' % (len(b) // 4), b))
    with open(path, encoding='utf-8') as f:
        return [int(x) for ln in f if not ln.startswith('//') for x in re.findall(r'-?\d+', ln)]


def hot_set(order, n):
    """draft_screen_build's set: n rounded up to 128 rows; the added tokens, the order, then ascending ids."""
    t = (n + 127) // 128 * 128 - ADDED
    seen = set()
    for i in order:
        if len(seen) == t:
            break
        if 0 <= i < ADDED0:
            seen.add(i)
    i = 0
    while len(seen) < t:
        seen.add(i)
        i += 1
    return seen | set(range(ADDED0, ADDED0 + ADDED))


def rank(a) -> None:
    counts = collections.Counter()
    total = 0
    for ids in load_ids(a.files):
        counts.update(i for i in ids if 0 <= i < ADDED0)
        total += len(ids)
    base = read_order(a.base)
    ranked = sorted((i for i, c in counts.items() if c >= a.min_count), key=lambda i: (-counts[i], i))
    seen = set(ranked)
    order = ranked + [i for i in base if i not in seen and 0 <= i < ADDED0]
    print('%d tokens, %d distinct ids, %d seen at least %d times; then %d of the base order -> %d ids'
          % (total, len(counts), len(ranked), a.min_count, len(order) - len(ranked), len(order)))
    if a.bin:
        with open(a.bin, 'wb') as f:
            f.write(struct.pack('<%di' % len(order), *order))
    if a.inc:
        write_inc(a.inc, order, 'generated by tools/hot_vocab.py rank: token ids by count in %d tokens the model wrote '
                  'for tools/hot_vocab_prompts.txt (%d ids seen %d times or more), then the local-text order of tools/'
                  'hot_vocab.py text (%d ids)' % (total, len(ranked), a.min_count, len(order)))


def cover(a) -> None:
    data = list(load_ids(a.files))
    total = sum(len(x) for x in data)
    sizes = [int(s) for s in a.sizes.split(',')]
    print('%d tokens in %d answers' % (total, len(data)))
    print('%-40s' % 'order' + ''.join('%10d' % k for k in sizes))
    for o in a.orders:
        order = read_order(o)
        row = []
        for k in sizes:
            s = hot_set(order, k)
            row.append(100.0 * sum(1 for ids in data for i in ids if i in s) / total)
        print('%-40s' % os.path.basename(o)[:40] + ''.join('%9.2f%%' % c for c in row))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('text')
    p.add_argument('model')
    p.add_argument('out')
    p.add_argument('roots', nargs='+')
    p.add_argument('--max-bytes', type=int, default=25_000_000)
    p = sub.add_parser('gen')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--prompts', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--modes', default='greedy,sampled,think')
    p.add_argument('--max-tokens', type=int, default=800)
    p.add_argument('--think-tokens', type=int, default=1200)
    p.add_argument('--conc', type=int, default=8)
    p.add_argument('--seconds', type=float, default=0)
    p = sub.add_parser('rank')
    p.add_argument('files', nargs='+')
    p.add_argument('--base', required=True)
    p.add_argument('--min-count', type=int, default=1)
    p.add_argument('--inc')
    p.add_argument('--bin')
    p = sub.add_parser('cover')
    p.add_argument('files', nargs='+')
    p.add_argument('--orders', nargs='+', required=True)
    p.add_argument('--sizes', default='65536,81920,98304,131072')
    a = ap.parse_args()
    {'text': text, 'gen': gen, 'rank': rank, 'cover': cover}[a.cmd](a)


if __name__ == '__main__':
    main()
