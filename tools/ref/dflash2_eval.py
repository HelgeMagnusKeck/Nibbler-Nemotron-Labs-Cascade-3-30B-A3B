# dflash2_eval.py - the acceptance of a public DFlash 2 drafter for Cascade-3 on this engine's own greedy replies.
# A float32 numpy forward of the drafter (docs/spec/08-dflash2.md 4.2-4.6), every size from its config.json, all
# anchors of a reply in one batch, over the taps nh-run --taps-out wrote for prompt + reply. Prints the drafts kept
# per block, how the drafter's confidence (the walk's softmax over a slot's 16 candidates) predicts them, and the
# tokens per second a policy that picks the count by confidence and the verify costs would reach.
# Usage: python -I tools/ref/dflash2_eval.py <drafter folder> <checkpoint folder> <taps.bin:prompt length> ...
#        [--vocab n: the head's first n rows only] [--offset d,d,..] [--causal 0|1|0,1] [--stride n] [--save <file.npz>] [--quant q8|nvfp4|r8]
import json, os, struct, sys, time
import numpy as np

HEAD_CACHE = {}


class St:
    def __init__(self, path):
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode='r')

    def raw(self, name):
        t = self.h[name]
        a, b = t['data_offsets']
        assert t['dtype'] == 'BF16', (name, t['dtype'])
        return self.mm[self.base + a:self.base + b].view(np.uint16).reshape(t['shape'])

    def f32(self, name):
        return bf16(self.raw(name))


def bf16(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def mm(x, w):   # x [..., k] times w' [k, n]: one flat product (numpy runs a stack of small ones without BLAS)
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])


def rms(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


# ------------------------------------------------------------------------------------ weight formats (--quant)
E4M3 = None


def e4m3_round(s):
    global E4M3
    if E4M3 is None:
        v = []
        for e in range(16):
            for m in range(8):
                if e == 15 and m == 7:
                    continue
                v.append((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
        E4M3 = np.array(v, np.float32)
    i = np.searchsorted(E4M3, s)
    i = np.clip(i, 1, len(E4M3) - 1)
    lo, hi = E4M3[i - 1], E4M3[i]
    r = np.where(s - lo <= hi - s, lo, hi)
    return np.maximum(r, E4M3[1])


def quant_nvfp4(w):   # e2m1 values, one e4m3 scale per 16 inputs, one f32 scale per matrix
    n, k = w.shape
    b = w.reshape(n, k // 16, 16)
    amax = np.abs(b).max(axis=2)
    gs = np.abs(w).max() / (6.0 * 448.0)
    s = e4m3_round(amax / 6.0 / gs) * gs
    lv = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    q = np.abs(b) / s[:, :, None]
    i = np.clip(np.searchsorted((lv[1:] + lv[:-1]) / 2, q), 0, 7)
    return (lv[i] * np.sign(b) * s[:, :, None]).reshape(n, k).astype(np.float32)


def quant_q8(w, g=32):   # int8, one scale per g inputs
    n, k = w.shape
    b = w.reshape(n, k // g, g)
    s = np.maximum(np.abs(b).max(axis=2, keepdims=True) / 127.0, 1e-30)
    return (np.rint(b / s) * s).reshape(n, k).astype(np.float32)


class Drafter:
    def __init__(self, folder, ckpt, causal=None, quant=None, head_quant=None):
        c = json.load(open(os.path.join(folder, 'config.json')))
        d = c['dflash_config']
        self.N, self.F, self.L = c['hidden_size'], c['intermediate_size'], c['num_hidden_layers']
        self.HQ, self.HKV, self.D = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.eps, self.win = c['rms_norm_eps'], c['sliding_window']
        self.slide = [t == 'sliding_attention' for t in c['layer_types']]
        self.taps, self.mask = d['target_layer_ids'], d['mask_token_id']
        self.B, self.C = c['block_size'], d['selector_top_k']
        self.G = self.N // d['conv_group_size']
        self.gs = d['conv_group_size']
        self.causal = bool(c.get('is_causal', True)) if causal is None else causal
        f = St(os.path.join(folder, 'model.safetensors'))
        self.W = {k: f.f32(k) for k in f.h if k != '__metadata__' and 'codebook' not in k}
        self.quant = quant
        if quant:
            fn = {'q8': quant_q8, 'nvfp4': quant_nvfp4}[quant.split('+')[0]]
            keep = quant.split('+')[1:]   # e.g. nvfp4+conv8: the kernel projections at 8 bits
            for k in self.W:
                if self.W[k].ndim == 2:
                    self.W[k] = quant_q8(self.W[k]) if any(x[:-1] in k for x in keep if x.endswith('8')) else fn(self.W[k])
        self.A = f.raw('candidate_selector.predecessor_codebook')
        self.Bc = f.raw('candidate_selector.successor_codebook')
        idx = json.load(open(os.path.join(ckpt, 'model.safetensors.index.json')))['weight_map']
        self.E = St(os.path.join(ckpt, idx['backbone.embeddings.weight'])).raw('backbone.embeddings.weight')
        if 'h' not in HEAD_CACHE:
            HEAD_CACHE['h'] = St(os.path.join(ckpt, idx['lm_head.weight'])).f32('lm_head.weight')
            HEAD_CACHE['h'] = quant_nvfp4(HEAD_CACHE['h'])   # the engine's own head is NVFP4
        self.head = HEAD_CACHE['h']
        th = 1.0 / (float(c['rope_theta']) ** (2 * np.arange(self.D // 2, dtype=np.float64) / self.D))
        self.theta = th

    def rope(self, x, pos):   # x [..., D], pos broadcast to x.shape[:-1]
        ang = (np.asarray(pos, np.float64)[..., None] * self.theta).astype(np.float32)
        cs, sn = np.cos(ang), np.sin(ang)
        h = self.D // 2
        a, b = x[..., :h], x[..., h:]
        return np.concatenate([a * cs - b * sn, b * cs + a * sn], axis=-1)

    def commit(self, taps):   # [n][taps * N] -> per layer K, V [n][HKV][D]
        c = rms(taps @ self.W['fc.weight'].T, self.W['hidden_norm.weight'], self.eps)
        n = len(c)
        K, V = [], []
        for l in range(self.L):
            p = f'layers.{l}.self_attn.'
            k = rms((c @ self.W[p + 'k_proj.weight'].T).reshape(n, self.HKV, self.D), self.W[p + 'k_norm.weight'], self.eps)
            K.append(self.rope(k, np.arange(n)[:, None]))
            V.append((c @ self.W[p + 'v_proj.weight'].T).reshape(n, self.HKV, self.D))
        return K, V

    def conv(self, x, base, delta):   # x [P][B][N], base [2][N], delta [P][B][2][G]
        k0 = base[0] + np.repeat(delta[:, :, 0], self.gs, axis=-1)
        k1 = base[1] + np.repeat(delta[:, :, 1], self.gs, axis=-1)
        y = k0 * x
        y[:, 1:] += k1[:, 1:] * x[:, :-1]
        return y

    def blocks(self, a, p, K, V):   # anchors a [P] at positions p [P] -> h [P][B][N]
        W, P, B, N = self.W, len(a), self.B, self.N
        x = np.empty((P, B, N), np.float32)
        x[:, 0] = bf16(self.E[a])
        x[:, 1:] = bf16(self.E[self.mask])
        bpos = p[:, None] + np.arange(B)
        r = z = None
        nctx = int(p.max())
        for l in range(self.L):
            q_ = f'layers.{l}.'
            r = x if l == 0 else z + r
            a_ = rms(r, W[q_ + 'input_layernorm.weight'], self.eps)
            dA = mm(a_, W[q_ + 'attention_conv.kernel_projection.weight']).reshape(P, B, 2, 2, self.G)
            bA = W[q_ + 'attention_conv.base_kernel']
            a2 = self.conv(a_, bA[0], dA[:, :, 0])
            q = rms(mm(a2, W[q_ + 'self_attn.q_proj.weight']).reshape(P, B, self.HQ, self.D), W[q_ + 'self_attn.q_norm.weight'], self.eps)
            k = rms(mm(a2, W[q_ + 'self_attn.k_proj.weight']).reshape(P, B, self.HKV, self.D), W[q_ + 'self_attn.k_norm.weight'], self.eps)
            v = mm(a2, W[q_ + 'self_attn.v_proj.weight']).reshape(P, B, self.HKV, self.D)
            Q = self.rope(q, bpos[:, :, None])
            Kb = self.rope(k, bpos[:, :, None])
            att = np.zeros((P, B, self.HQ, self.D), np.float32)
            per = self.HQ // self.HKV
            # masks: context positions j < p (and in the row's window), block rows
            j = np.arange(nctx)
            lo = bpos - (self.win - 1) if self.slide[l] else np.zeros_like(bpos)
            mctx = (j[None, None, :] < p[:, None, None]) & (j[None, None, :] >= lo[:, :, None])   # [P][B][nctx]
            blk = np.tril(np.ones((B, B), bool)) if self.causal else np.ones((B, B), bool)
            sc = 1.0 / np.sqrt(self.D)
            for g in range(self.HKV):
                Qg = Q[:, :, g * per:(g + 1) * per].reshape(P * B * per, self.D)
                s1 = (Qg @ K[l][:nctx, g].T).reshape(P, B, per, nctx) * sc
                s2 = np.einsum('pihd,pjd->pihj', Q[:, :, g * per:(g + 1) * per], Kb[:, :, g], optimize=True) * sc
                s1 = np.where(mctx[:, :, None, :], s1, -np.inf)
                s2 = np.where(blk[None, :, None, :], s2, -np.inf)
                m = np.maximum(s1.max(axis=-1, initial=-np.inf), s2.max(axis=-1))[..., None]
                w1, w2 = np.exp(s1 - m), np.exp(s2 - m)
                t = w1.sum(-1, keepdims=True) + w2.sum(-1, keepdims=True)
                o1 = (w1.reshape(-1, nctx) @ V[l][:nctx, g]).reshape(P, B, per, self.D)
                o2 = np.einsum('pihj,pjd->pihd', w2, v[:, :, g], optimize=True)
                att[:, :, g * per:(g + 1) * per] = (o1 + o2) / t
            o = mm(att.reshape(P, B, self.HQ * self.D), W[q_ + 'self_attn.o_proj.weight'])
            r = self.conv(o, bA[1], dA[:, :, 1]) + r
            m_ = rms(r, W[q_ + 'post_attention_layernorm.weight'], self.eps)
            dM = mm(m_, W[q_ + 'mlp_conv.kernel_projection.weight']).reshape(P, B, 2, 2, self.G)
            bM = W[q_ + 'mlp_conv.base_kernel']
            m2 = self.conv(m_, bM[0], dM[:, :, 0])
            gt = mm(m2, W[q_ + 'mlp.gate_proj.weight'])
            up = mm(m2, W[q_ + 'mlp.up_proj.weight'])
            f = mm(gt / (1 + np.exp(-np.clip(gt, -80, 80))) * up, W[q_ + 'mlp.down_proj.weight'])
            z = self.conv(f, bM[1], dM[:, :, 1])
        return rms(r + z, W['norm.weight'], self.eps)

    def walk(self, a, h):   # -> drafts [P][B-1], prob [P][B-1] (softmax of the path row), top1 of the plain head
        P, S = len(a), self.B - 1
        hs = h[:, 1:].reshape(P * S, self.N)
        C = self.C
        cand = np.empty((P * S, C), np.int64)
        un = np.empty((P * S, C), np.float32)
        lse = np.empty(P * S, np.float64)
        for i in range(0, P * S, 256):
            lg = hs[i:i + 256] @ self.head.T
            t = np.argpartition(-lg, C, axis=1)[:, :C]
            v = np.take_along_axis(lg, t, 1)
            o = np.argsort(-v, axis=1, kind='stable')
            cand[i:i + 256] = np.take_along_axis(t, o, 1)
            un[i:i + 256] = np.take_along_axis(v, o, 1)
            m = lg.max(axis=1, keepdims=True)
            lse[i:i + 256] = m[:, 0] + np.log(np.exp((lg - m).astype(np.float64)).sum(axis=1))
        cand, un = cand.reshape(P, S, C), un.reshape(P, S, C)
        lse = lse.reshape(P, S)
        gg = (hs @ self.W['candidate_selector.hidden_projection.weight'].T).reshape(P, S, -1)
        out = np.empty((P, S), np.int64)
        prob = np.empty((P, S), np.float32)
        fprob = np.empty((P, S), np.float32)
        prev = a.copy()
        for e in range(S):
            sc = un[:, e] + np.einsum('pr,pcr->pc', bf16(self.A[prev]) * gg[:, e], bf16(self.Bc[cand[:, e]]))
            ci = sc.argmax(axis=1)
            w = np.exp(sc - sc.max(axis=1, keepdims=True))
            prob[:, e] = 1.0 / w.sum(axis=1)
            # share against the whole head: the 16 candidates' unary mass
            cov = np.exp(un[:, e].astype(np.float64) - lse[:, e:e + 1]).sum(axis=1)
            fprob[:, e] = prob[:, e] * cov
            out[:, e] = cand[np.arange(P), e, ci]
            prev = out[:, e].copy()
        return out, prob, fprob, cand


def read_taps(path):
    with open(path, 'rb') as f:
        n, nl = struct.unpack('<ii', f.read(8))
        lids = list(struct.unpack('<%di' % nl, f.read(4 * nl)))
        off = f.tell()
    res = np.memmap(path, np.float32, 'r', off, (n, nl, 2688))
    tail = np.fromfile(path, np.int32, 2 * n, offset=off + n * nl * 2688 * 4)
    return n, lids, res, tail[:n], tail[n:]


COST = {1: 1.0, 2: 1.44, 3: 1.76, 4: 2.04, 5: 2.45, 6: 2.85, 7: 3.2, 8: 3.55}   # verify rows, plain steps (the brief)


def main():
    args = sys.argv[1:]
    folder, ckpt = args[0], args[1]
    files, offs, causals, save, quant, stride, vocab = [], [0], [None], None, None, 1, 131072
    i = 2
    while i < len(args):
        if args[i] == '--offset': offs = [int(x) for x in args[i + 1].split(',')]; i += 2
        elif args[i] == '--causal': causals = [x == '1' for x in args[i + 1].split(',')]; i += 2
        elif args[i] == '--stride': stride = int(args[i + 1]); i += 2
        elif args[i] == '--save': save = args[i + 1]; i += 2
        elif args[i] == '--vocab': vocab = int(args[i + 1]); i += 2
        elif args[i] == '--quant': quant = args[i + 1]; i += 2
        else: files.append(args[i]); i += 1
    t0 = time.time()
    d = Drafter(folder, ckpt, None, quant)
    base_causal = d.causal
    d.head = d.head[:vocab]
    print(f'{os.path.basename(folder.rstrip(chr(92) + "/"))}: taps {d.taps}, causal {d.causal}, window {d.win}, quant {quant}, vocab {vocab}; '
          f'weights in {time.time() - t0:.1f} s', flush=True)
    print('%-10s %6s %6s %4s  %-42s %s' % ('reply', 'blocks', 'kept/7', 'src1', 'slot j right given the ones before', 'P(kept >= j)'))
    saved = {}
    for fa, off, causal in [(f, o, c) for f in files for o in offs for c in causals]:
        d.causal = base_causal if causal is None else causal
        path, plen = fa.rsplit(':', 1)
        plen = int(plen)
        n, lids, res, choice, ids = read_taps(path)
        want = [t + off for t in d.taps]
        taps = np.concatenate([np.asarray(res[:, lids.index(t)]) for t in want], axis=1)
        K, V = d.commit(taps)
        ps = np.arange(plen, n - 7, stride)
        outs, probs, fprobs = [], [], []
        step = 32 if n < 700 else 8
        for b in range(0, len(ps), step):
            p = ps[b:b + step]
            h = d.blocks(ids[p].astype(np.int64), p, K, V)
            o, pr, fp, _ = d.walk(ids[p].astype(np.int64), h)
            outs.append(o); probs.append(pr); fprobs.append(fp)
        o, pr, fp = np.concatenate(outs), np.concatenate(probs), np.concatenate(fprobs)
        ref = np.stack([ids[ps + j + 1] for j in range(7)], axis=1)
        ok = np.cumprod(o == ref, axis=1)
        kept = ok.sum(axis=1)
        surv = ok.mean(axis=0)
        cond = [surv[0]] + [surv[j] / max(surv[j - 1], 1e-9) for j in range(1, 7)]
        name = os.path.splitext(os.path.basename(path))[0]
        tag = name if len(offs) * len(causals) == 1 else f'{name} o{off} c{int(d.causal)}'
        src1 = (o[:, 0] == choice[ps]).mean()   # the first draft against the taps' own model
        print('%-10s %6d %6.2f %4.2f  %-42s %s' % (tag, len(ps), kept.mean(), src1, ' '.join('%.2f' % c for c in cond),
                                            ' '.join('%.2f' % s for s in surv)), flush=True)
        saved[name + '_kept'], saved[name + '_prob'], saved[name + '_fprob'] = kept, pr, fp
        saved[name + '_out'], saved[name + '_ref'] = o, ref
    if save:
        np.savez(save, **saved)
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
