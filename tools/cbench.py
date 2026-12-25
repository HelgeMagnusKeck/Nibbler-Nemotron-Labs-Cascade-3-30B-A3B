# cbench.py - the Cascade fork's server benchmark (BENCHMARKS.md): writing tests (greedy; new code, a file rewritten,
# a file edited, prose, and a task with thinking on), cold reads cut to 2K-60K tokens, a rewrite inside a 40K context,
# an agent's six turns (cache on, a tool's 3 s pause between turns) and the time to the first token. Speeds are the
# server's own timings; the prompts are built from this repository's src/ files, so they change when those change
# (each result records its prompt's size).
# Usage: python -I tools\cbench.py <port> [out.json] [groups: write,read,long,agent,ttft]
import glob, json, os, sys, time, urllib.request

port = int(sys.argv[1])
out_path = sys.argv[2] if len(sys.argv) > 2 else None
groups = sys.argv[3].split(',') if len(sys.argv) > 3 else ['write', 'read', 'long', 'agent', 'ttft']
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = 'http://127.0.0.1:%d' % port


def text_of(rel):
    return open(os.path.join(repo, rel), encoding='utf-8').read()


def post(path, body, timeout=900):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def chat(messages, max_tokens, think=False, cache=False):
    return post('/v1/chat/completions', {'messages': messages, 'max_tokens': max_tokens, 'temperature': 0,
                                         'stream': False, 'chat_template_kwargs': {'enable_thinking': think},
                                         'cache_prompt': cache})


deadline = time.time() + 900   # the server may still be loading, or queued behind another GPU program
while True:
    try:
        if json.loads(urllib.request.urlopen(base + '/health', timeout=2).read()).get('loaded'):
            break
    except Exception:
        pass
    if time.time() > deadline:
        sys.exit('cbench: no loaded server on port %d' % port)
    time.sleep(1)

results = []


def record(row):
    results.append(row)
    print(json.dumps(row), flush=True)
    if out_path:
        json.dump(results, open(out_path, 'w', encoding='utf-8'), indent=1)


def run(name, prompt, max_tokens, think=False):
    t0 = time.time()
    r = chat([{'role': 'user', 'content': prompt}], max_tokens, think)
    wall = time.time() - t0
    t, u = r.get('timings', {}), r.get('usage', {})
    record({'group': group, 'test': name, 'prompt': u.get('prompt_tokens'), 'written': u.get('completion_tokens'),
            'write_tok_s': round(t.get('predicted_per_second', 0), 1), 'read_tok_s': round(t.get('prompt_per_second', 0), 1),
            'read_s': round((t.get('prompt_ms') or 0) / 1000, 3), 'drafts': t.get('draft_n'),
            'kept': t.get('draft_n_accepted'), 'finish': r['choices'][0].get('finish_reason'), 'wall_s': round(wall, 2)})
    time.sleep(2)


def cut(text, n):
    """The first n tokens of `text`, as text (through the server's own tokenizer)."""
    ids = post('/tokenize', {'content': text})['tokens'][:n]
    return post('/detokenize', {'tokens': ids})['content']


# Source text for the reads: every C++ and CUDA file under src/, in a fixed order, repeated if short.
src = ''
for f in sorted(glob.glob(os.path.join(repo, 'src', '**', '*.*'), recursive=True)):
    if f.endswith(('.cpp', '.h', '.cu', '.cuh')):
        src += open(f, encoding='utf-8', errors='replace').read()

for group in groups:
    if group == 'write':
        hdr, cpu = text_of('src/nh/prefill_run.h'), text_of('src/nh/cpu_moe.h')
        run('new code', 'Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire '
            'after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.', 1024)
        run('rewrite', 'In the following C++ header, rename the class PrefillRunner to PromptRunner and the struct '
            'PrefillCtx to PromptCtx everywhere. Output the complete changed file in one code block and nothing else.'
            '\n\n```cpp\n' + hdr + '```', 2048)
        run('edit', 'Add a method `void reset_stats();` to the class CpuMoe in this header, with a one-line comment, '
            'and output the complete file in one code block, nothing else.\n\n```cpp\n' + cpu + '```', 2048)
        run('prose', 'Write a short essay (about 400 words) on why memory bandwidth, not compute, limits how fast a '
            'laptop can run a large language model.', 600)
        run('think then code', 'Write a C++20 function that parses an ISO 8601 date-time string (with an optional '
            'UTC offset) into std::chrono::sys_seconds, returning std::nullopt for invalid input. Think it through '
            'first, then give the code with a few tests.', 3072, think=True)
    elif group == 'read':
        for k in (2, 4, 8, 16, 32, 60):
            run('read %dK' % k, cut(src, k * 1024) + '\n\nSay OK.', 4)
    elif group == 'long':
        parts = ''
        for rel in ('src/nh/model.cpp', 'src/nh/prefill_run.cpp', 'src/nh/cpu_moe.cpp', 'src/nh/prefill.cu'):
            parts += '=== %s ===\n%s\n' % (rel, text_of(rel))
        parts = cut(parts, 37 * 1024)
        run('rewrite in 40K', parts + '\n=== src/nh/draft.h ===\n' + text_of('src/nh/draft.h') +
            '\n\nRepeat the file src/nh/draft.h exactly as it is, but rename DraftPolicy to SpecPolicy everywhere. '
            'Output only the file, in one code block.', 2048)
    elif group == 'agent':
        files = ['src/nh/prefill_run.h', 'src/nh/cpu_moe.h', 'src/nh/draft.h', 'src/nh/prefill.h', 'src/nh/model.h',
                 'src/nh/gemm/gemm.h']
        m, reads = [], []
        for i, f in enumerate(files):
            if i:
                time.sleep(3)   # the tool's run time
            m.append({'role': 'user', 'content': 'Tool result: contents of %s\n\n```cpp\n%s```\n\nIn one sentence: '
                      'what is this file for?' % (f, text_of(f))})
            r = chat(m, 80, cache=True)
            t = r.get('timings', {})
            reads.append((t.get('prompt_ms') or 0) / 1000)
            m.append({'role': 'assistant', 'content': r['choices'][0]['message']['content']})
            record({'group': group, 'test': 'agent turn %d' % (i + 1), 'prompt': t.get('prompt_n'),
                    'cached': t.get('cache_n'), 'read_tok_s': round(t.get('prompt_per_second', 0), 1),
                    'read_s': round(reads[-1], 3), 'written': t.get('predicted_n'),
                    'write_tok_s': round(t.get('predicted_per_second', 0), 1)})
        record({'group': group, 'test': 'agent turns 2-6', 'read_s': round(sum(reads[1:]), 2),
                'turn1_read_s': round(reads[0], 2)})
    elif group == 'ttft':
        for name, prompt in (('first token, 30-token prompt', 'Name three uses of a ring buffer.'),
                             ('first token, 8K prompt', cut(src[len(src) // 2:], 8192) + '\n\nSay OK.')):
            body = {'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 16, 'temperature': 0,
                    'stream': True, 'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': False}
            req = urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            t0 = time.time()
            first = None
            with urllib.request.urlopen(req, timeout=300) as resp:
                for line in resp:
                    line = line.strip()
                    if not line.startswith(b'data: ') or line == b'data: [DONE]':
                        continue
                    d = json.loads(line[6:])
                    ch = d.get('choices') or [{}]
                    delta = ch[0].get('delta') or {}
                    if first is None and (delta.get('content') or delta.get('reasoning_content')):
                        first = time.time() - t0
            record({'group': group, 'test': name, 'ttft_s': round(first or -1, 3)})
            time.sleep(2)
