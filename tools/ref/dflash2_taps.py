# dflash2_taps.py - a drafter's taps for the ids of nh-run --taps-out files, from the numpy reference instead of the
# engine: what the engine's 4-bit dense weights cost the drafter. Writes the same file format, with the reference's own
# next-token choice per position.
# Usage (CASCADE_MODEL_DIR = the checkpoint): python -I tools/ref/dflash2_taps.py <bf16|int8_row|nvfp4|class:scheme,..>
#        <out folder> <taps.bin> ...
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_ref as cr
from dflash2_eval import read_taps

LAYERS = [1, 5, 19, 20, 27, 29, 34, 41, 43, 49, 51]


def main():
    scheme, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    if scheme == 'bf16':
        q = {}
    elif ':' in scheme:
        q = dict(x.split(':') for x in scheme.split(','))
    else:
        q = {c: scheme for c in cr.DENSE_CLASSES}
    m = cr.Model(expert_cache_gb=0.0, dense_quant=q, keep_quantised=False)
    seqs = [read_taps(f)[4].astype(np.int64) for f in files]
    keep = [np.empty((len(s), len(LAYERS), 2688), np.float32) for s in seqs]
    t0 = time.time()

    def hook(i, kind, us, outs, xs, routing):
        if i in LAYERS:
            for k, x in zip(keep, xs):
                k[:, LAYERS.index(i)] = x
        print(f'layer {i} {time.time() - t0:.0f} s', end='\r', flush=True)

    hs = m.forward(seqs, [cr.State(m.cfg) for _ in seqs], hook, scan='chunked')
    os.makedirs(out, exist_ok=True)
    for f, s, k, h in zip(files, seqs, keep, hs):
        choice = np.concatenate([m.logits(h[i:i + 256]).argmax(axis=1) for i in range(0, len(h), 256)]).astype(np.int32)
        with open(os.path.join(out, os.path.basename(f)), 'wb') as o:
            o.write(struct.pack('<ii', len(s), len(LAYERS)))
            o.write(np.array(LAYERS, np.int32).tobytes())
            o.write(k.tobytes())
            o.write(choice.tobytes())
            o.write(s.astype(np.int32).tobytes())
        n, lids, res, ch, ids = read_taps(f)
        e = [float(np.sqrt(np.square(res[:, lids.index(l)] - k[:, j]).sum() / np.square(k[:, j]).sum())) for j, l in enumerate(LAYERS)]
        print(f'{os.path.basename(f)}: choice equals the next id at {(choice[:-1] == s[1:]).sum()} of {n - 1}; '
              f'equal to the engine\'s choice {(choice == ch).mean():.3f}; engine taps differ by (rel. RMS) '
              + ' '.join(f'{l}:{x:.3f}' for l, x in zip(LAYERS, e)))
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
