#!/usr/bin/env python3
"""CPU differential test of tile indexing, signed byte gather, clip and modulo folding.
This does NOT execute CUDA, test consensus end-to-end or measure GPU speed.
"""
import numpy as np
rng = np.random.default_rng(20261227)
MOD = 0xffffffff
def fold(g, layer):
    f = np.arange(g.size, dtype=np.uint32)
    v = np.clip(g.reshape(-1), -256, 256).astype(np.uint32) ^ (f + np.uint32(7919*layer))
    return (v.astype(np.uint64).reshape(-1, 8).sum(axis=0) & MOD).astype(np.uint32)
def tiled(d, x, layer):
    cout, cin = len(d), len(x)
    result = np.zeros((8, 32, 8), dtype=np.uint32)
    g = np.zeros((cout, cin), dtype=np.int32)
    t=0
    for o in range(0, cout, 16):
        for q in range(0, cin, 16):
            # WMMA semantics: A row-major, B column-major, same 16 samples.
            A = d[o:o+16].astype(np.int32)
            B = x[q:q+16].astype(np.int32).T
            c = A @ B
            g[o:o+16,q:q+16] = c
            j = np.arange(256)
            f = ((o + j//16)*cin + q + j%16).astype(np.uint32)
            v = np.clip(c.ravel(), -256, 256).astype(np.uint32) ^ (f + np.uint32(7919*layer))
            vals = (v.reshape(8,32).astype(np.uint64).sum(axis=0) & MOD).astype(np.uint32)
            warp=t%8
            for lane in range(32):
                result[warp,lane,lane%8] = np.uint32((int(result[warp,lane,lane%8])+int(vals[lane])) & MOD)
            t+=1
    return g, (result.astype(np.uint64).sum(axis=(0,1)) & MOD).astype(np.uint32)
def factors(rows, indices):
    # Match upstream byte packing into 4 x u32 (16 samples), including negatives.
    a = np.ascontiguousarray(rows[indices].T, dtype=np.int8)
    b = a.view(np.uint8).reshape(-1,4,4).astype(np.uint32)
    words = (b[:,:,0] | (b[:,:,1]<<8) | (b[:,:,2]<<16) | (b[:,:,3]<<24)).astype('<u4')
    return words.view(np.int8).reshape(-1,16)
checks=0
for cin, layer in [(768,5),(512,4)]:
    for case in range(96):
        rows = rng.integers(-8,8,(37,32+cin),dtype=np.int8)
        if case==0: rows.fill(-8)
        if case==1: rows[:,:32]=-8; rows[:,32:]=7
        if case==2: rows.fill(0)
        if case==3: rows[:,::2]=0
        if case>=4 and case%7==0: rows[:,:24]=0
        idx = rng.integers(0,len(rows),16)
        if case%8==0: idx.fill(idx[0])
        de, xx = rows[idx,:32].T, rows[idx,32:].T
        d, x = factors(rows[:,:32],idx), factors(rows[:,32:],idx)
        assert np.array_equal(d,de) and np.array_equal(x,xx)
        expected = de.astype(np.int32) @ xx.astype(np.int32).T
        actual, digest = tiled(d,x,layer)
        assert np.array_equal(expected,actual)
        assert np.array_equal(fold(expected,layer),digest)
        checks+=1
print(f'PASS {checks} differential cases; both 32x768 and 32x512, signed packing, duplicate samples, saturation, modulo folding.')
print('CPU algebra only; CUDA neither built nor executed.')
