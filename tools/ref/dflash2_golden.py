# dflash2_golden.py - the reference file of nh_dflash_tests: a stretch of a real reply (its ids and the target's hidden
# states after the drafter's 6 layers, rounded to 8 bits a row to keep the file small), taken as positions 0 .. count,
# and what the numpy drafter (dflash2_eval.py, 4-bit weights as the engine holds them) makes of it: 7 drafts with their
# confidences for every position from `first` on, and the last block's final hidden states.
# Usage: python -I tools/ref/dflash2_golden.py <drafter folder> <checkpoint folder> <taps.bin> <from> <count> <first> <out>
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash2_eval import Drafter, read_taps


def main():
    folder, ckpt, path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[7]
    a, n, first = (int(x) for x in sys.argv[4:7])
    d = Drafter(folder, ckpt, None, 'nvfp4')
    _, lids, res, _, ids = read_taps(path)
    x = np.stack([np.asarray(res[a:a + n, lids.index(t)]) for t in d.taps], axis=1)   # [n][6][2688]
    scale = np.abs(x).max(axis=2) / 127.0
    q = np.rint(x / scale[:, :, None]).astype(np.int8)
    ids = ids[a:a + n + 1].astype(np.int32)
    K, V = d.commit((q * scale[:, :, None]).astype(np.float32).reshape(n, -1))
    p = np.arange(first, n + 1)
    h = d.blocks(ids[p].astype(np.int64), p, K, V)
    tok, prob, _, _ = d.walk(ids[p].astype(np.int64), h)
    with open(out, 'wb') as f:
        np.array([n, len(d.taps), first, *d.taps], np.int32).tofile(f)
        ids.tofile(f)
        scale.astype(np.float32).tofile(f)
        q.tofile(f)
        tok.astype(np.int32).tofile(f)
        prob.astype(np.float32).tofile(f)
        h[-1].astype(np.float16).tofile(f)
    kept = [int(np.cumprod(tok[i, :n - p[i]] == ids[p[i] + 1:p[i] + 8]).sum()) for i in range(len(p) - 7)]
    print(f'{len(p)} positions; drafts kept of the reply {np.mean(kept):.2f}; mean confidence {prob.mean():.2f}; {os.path.getsize(out)} bytes')


main()
