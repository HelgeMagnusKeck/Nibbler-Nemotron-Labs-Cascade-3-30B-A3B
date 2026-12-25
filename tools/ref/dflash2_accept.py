# dflash2_accept.py - how many of the Cascade-3 DFlash 2 drafter's 7 drafts the engine's own greedy reply keeps.
# A float32 numpy forward of the drafter (docs/spec/08-dflash2.md 4.2-4.6, with Cascade's sizes: width 2688, 32 query
# heads over 2 KV heads, MLP 7168, eps 1e-5, mask id 18, 168 kernel groups, vocabulary 131072) over the taps that
# nh-run --taps-out wrote for prompt + reply.
# Usage: python -I tools/ref/dflash2_accept.py <taps.bin> <ids file: prompt + reply> <prompt length> [tap offset]
import json, os, struct, sys, time
import numpy as np

CKPT = r'%USERPROFILE%\models\cascade3-nvfp4'
DRAFT = r'%USERPROFILE%\models\cascade3-dflash2\model.safetensors'
N, B, L, HQ, HKV, D, F, G, R, C, V, WIN, EPS, MASK = 2688, 8, 5, 32, 2, 128, 7168, 168, 256, 16, 131072, 2048, 1e-5, 18
TAPS = [20, 27, 34, 43, 49]


class St:
    """One safetensors file: tensors as numpy arrays (BF16 widened to float32 on request)."""
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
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


def ckpt_tensor(name):
    idx = json.load(open(CKPT + r'\model.safetensors.index.json'))
    return St(CKPT + '\\' + idx['weight_map'][name]), name


def rms(x, w, eps=EPS):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos):
    # x [..., n, 128] at positions pos [n]; neox pairs (d, d + 64), theta 1e7
    d = np.arange(64, dtype=np.float64)
    theta = 1.0 / (1e7 ** (2 * d / 128))
    ang = (np.asarray(pos, dtype=np.float64)[:, None] * theta[None, :]).astype(np.float32)
    cs, sn = np.cos(ang), np.sin(ang)
    a, b = x[..., :64], x[..., 64:]
    shp = [1] * (x.ndim - 2) + [len(pos), 64]
    cs, sn = cs.reshape(shp), sn.reshape(shp)
    return np.concatenate([a * cs - b * sn, b * cs + a * sn], axis=-1)


def conv(x, base, delta):
    # x [8][N], base [2 taps][N], delta [8][2 taps][G]
    k0 = base[0][None, :] + np.repeat(delta[:, 0, :], 16, axis=1)
    k1 = base[1][None, :] + np.repeat(delta[:, 1, :], 16, axis=1)
    y = k0 * x
    y[1:] += k1[1:] * x[:-1]
    return y


def main():
    taps_path, ids_path, plen = sys.argv[1], sys.argv[2], int(sys.argv[3])
    off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    ids = [int(t) for t in open(ids_path).read().split()]   # 0: residual after layer T; -1: after layer T-1
    with open(taps_path, 'rb') as f:
        n, nl = struct.unpack('<ii', f.read(8))
        lids = list(struct.unpack('<%di' % nl, f.read(4 * nl)))
        res = np.frombuffer(f.read(n * nl * N * 4), dtype=np.float32).reshape(n, nl, N)
        choice = np.frombuffer(f.read(n * 4), dtype=np.int32)
    ids_next = choice   # the engine's own greedy choice after each position
    taps = np.concatenate([res[:, lids.index(t + off), :] for t in TAPS], axis=1)   # [n][5 * N]
    t0 = time.time()
    d = St(DRAFT)
    W = {k: d.f32(k) for k in d.h if k != '__metadata__' and 'codebook' not in k}
    A, Bc = d.raw('candidate_selector.predecessor_codebook'), d.raw('candidate_selector.successor_codebook')
    se, en = ckpt_tensor('backbone.embeddings.weight')
    sh, hn = ckpt_tensor('lm_head.weight')
    E = se.raw(en)
    head = sh.f32(hn)
    print(f'weights in {time.time() - t0:.1f} s; {n} positions, prompt {plen}, taps {[t + off for t in TAPS]}')

    # commit (4.2) for every position: K/V per layer
    c = rms(taps @ W['fc.weight'].T, W['hidden_norm.weight'])
    pos = np.arange(n)
    Kc, Vc = [], []
    for l in range(L):
        p = f'layers.{l}.self_attn.'
        k = (c @ W[p + 'k_proj.weight'].T).reshape(n, HKV, D)
        k = rms(k, W[p + 'k_norm.weight'])
        Kc.append(rope(k.transpose(1, 0, 2), pos))             # [HKV][n][D]
        Vc.append((c @ W[p + 'v_proj.weight'].T).reshape(n, HKV, D).transpose(1, 0, 2))

    def draft(a, p):
        x = np.stack([bf16(E[a])] + [bf16(E[MASK])] * 7)        # [8][N]
        r = z = None
        bpos = p + np.arange(B)
        for l in range(L):
            q_ = f'layers.{l}.'
            if l == 0:
                r = x
                a_ = rms(x, W[q_ + 'input_layernorm.weight'])
            else:
                r = z + r
                a_ = rms(r, W[q_ + 'input_layernorm.weight'])
            dA = (a_ @ W[q_ + 'attention_conv.kernel_projection.weight'].T).reshape(B, 2, 2, G)
            bA = W[q_ + 'attention_conv.base_kernel']
            a2 = conv(a_, bA[0], dA[:, 0])
            q = rms((a2 @ W[q_ + 'self_attn.q_proj.weight'].T).reshape(B, HQ, D), W[q_ + 'self_attn.q_norm.weight'])
            k = rms((a2 @ W[q_ + 'self_attn.k_proj.weight'].T).reshape(B, HKV, D), W[q_ + 'self_attn.k_norm.weight'])
            v = (a2 @ W[q_ + 'self_attn.v_proj.weight'].T).reshape(B, HKV, D)
            Q = rope(q.transpose(1, 0, 2), bpos)                 # [HQ][B][D]
            Kb = rope(k.transpose(1, 0, 2), bpos)                # [HKV][B][D]
            Vb = v.transpose(1, 0, 2)
            lo = max(0, p - (WIN - 1))
            Kctx, Vctx = Kc[l][:, lo:p], Vc[l][:, lo:p]          # [HKV][m][D]
            att = np.zeros((B, HQ, D), np.float32)
            for h in range(HQ):
                g = h // (HQ // HKV)
                keys = np.concatenate([Kctx[g], Kb[g]], axis=0)  # [m + B][D]
                vals = np.concatenate([Vctx[g], Vb[g]], axis=0)
                s = (Q[h] @ keys.T) / np.sqrt(D)                 # [B][m + B]
                m = Kctx.shape[1]
                for i in range(B):
                    lo_i = max(lo, p + i - (WIN - 1)) - lo       # each row's own window
                    s[i, :lo_i] = -np.inf
                    s[i, m + i + 1:] = -np.inf                   # causal inside the block
                s = s - s.max(axis=1, keepdims=True)
                w = np.exp(s)
                w /= w.sum(axis=1, keepdims=True)
                att[:, h, :] = w @ vals
            o = att.reshape(B, HQ * D) @ W[q_ + 'self_attn.o_proj.weight'].T
            y = conv(o, bA[1], dA[:, 1])
            r = y + r
            m_ = rms(r, W[q_ + 'post_attention_layernorm.weight'])
            dM = (m_ @ W[q_ + 'mlp_conv.kernel_projection.weight'].T).reshape(B, 2, 2, G)
            bM = W[q_ + 'mlp_conv.base_kernel']
            m2 = conv(m_, bM[0], dM[:, 0])
            gt = m2 @ W[q_ + 'mlp.gate_proj.weight'].T
            up = m2 @ W[q_ + 'mlp.up_proj.weight'].T
            f = (gt / (1 + np.exp(-gt)) * up) @ W[q_ + 'mlp.down_proj.weight'].T
            z = conv(f, bM[1], dM[:, 1])
        hfin = rms(r + z, W['norm.weight'])
        hs = hfin[1:]                                            # [7][N]
        lg = hs @ head.T                                         # [7][V]
        cand = np.argsort(-lg, axis=1)[:, :C]
        un = np.take_along_axis(lg, cand, axis=1)
        gg = hs @ W['candidate_selector.hidden_projection.weight'].T   # [7][R]
        out, prev, ptok = [], 0, a
        top1 = []
        for e in range(7):
            pt = a if e == 0 else int(cand[e - 1][prev])
            sc = un[e] + (bf16(A[pt]) * gg[e]) @ bf16(Bc[cand[e]]).T
            ci = int(np.argmax(sc))
            out.append(int(cand[e][ci]))
            top1.append(int(cand[e][0]))
            prev = ci
        return out, top1

    kept_hist = np.zeros(8, int)
    slot_ok = np.zeros(7)
    blocks = 0
    t0 = time.time()
    # the reply's path: the token at p + 1 is the engine's choice after position p
    assert len(ids) == n
    for p in range(plen, n - 8):
        a = ids[p]                                               # the anchor: the token at position p
        ds, t1 = draft(a, p)
        # tokens at p+1 .. p+7: the reply, or (CHOICE=1) the tap source's own next token after each position
        ref = [int(choice[p + j]) for j in range(7)] if os.environ.get('CHOICE') == '1' else ids[p + 1:p + 8]
        m = 0
        while m < 7 and ds[m] == ref[m]:
            m += 1
        kept_hist[m] += 1
        for j in range(7):
            slot_ok[j] += ds[j] == ref[j]
        blocks += 1
    print(f'{blocks} blocks in {time.time() - t0:.1f} s')
    mean_kept = (kept_hist * np.arange(8)).sum() / blocks
    print('drafts kept per block of 7: %.2f; histogram 0..7: %s' % (mean_kept, kept_hist.tolist()))
    print('slot j equals the reply: ' + ' '.join('%.2f' % (s / blocks) for s in slot_ok))
    # expected tokens per round with k drafts verified (the loop), from the per-block kept counts
    cum = np.cumsum(kept_hist[::-1])[::-1] / blocks               # P(kept >= j)
    for k in range(1, 8):
        print('k=%d: tokens per round %.2f' % (k, 1 + sum(cum[j] for j in range(1, k + 1))))


if __name__ == '__main__':
    main()
