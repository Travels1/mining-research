#!/usr/bin/env python3
"""Exact row-overlap prototype for NEB KEP1's 32x768 layer.
Not a miner: computes the linear-layer digest for fixed synthetic or imported
signed factors. No nonce screening, no networking or CUDA.
"""
import numpy as np
MASK = (1<<32)-1
CLIP = 256
def fold_rows(g, layer=5):
    g=np.asarray(g,dtype=np.int32)
    rows,cols=g.shape
    assert cols%8==0
    f=np.arange(rows*cols,dtype=np.uint32).reshape(rows,cols)
    h=np.clip(g,-CLIP,CLIP).astype(np.uint32)^(f+np.uint32(7919*layer))
    return (h.astype(np.uint64).reshape(rows,-1,8).sum(axis=1)&MASK).astype(np.uint32)
def baseline(errors,inputs,idx,layer=5):
    g=errors[idx].astype(np.int32).T@inputs[idx].astype(np.int32)
    return (fold_rows(g,layer).astype(np.uint64).sum(axis=0)&MASK).astype(np.uint32)
class Table:
    def __init__(self, errors, inputs, layer=5):
        assert errors.ndim==2 and inputs.ndim==2 and len(errors)==len(inputs)
        assert inputs.shape[1]%8==0
        self.e=errors.astype(np.int8)
        self.x=inputs.astype(np.int8)
        self.layer=layer
        n,c=self.e.shape
        width=self.x.shape[1]
        self.zero=fold_rows(np.zeros((c,width),np.int32),layer)
        self.delta=np.zeros((n,c,8),np.uint32)
        # A sample cannot affect a row if error=0 or its whole input vector is zero.
        self.live=(self.e!=0)&np.any(self.x!=0,axis=1)[:,None]
        for i in range(n):
            g=self.e[i].astype(np.int32)[:,None]*self.x[i].astype(np.int32)[None,:]
            r=fold_rows(g,layer)
            self.delta[i]=((r.astype(np.uint64)-self.zero.astype(np.uint64))&MASK).astype(np.uint32)
    def digest(self, idx):
        # Every sampled occurrence counts separately, including repeated indices.
        live=self.live[idx]
        counts=live.sum(axis=0)
        collisions=np.flatnonzero(counts>1)
        singles=np.flatnonzero(counts==1)
        # All zero rows contribute the precomputed zero digest; single-source
        # rows contribute their cached delta. For overlap, recompute exact sum
        # and clipping only for those row IDs (do not add their cached delta).
        accum=self.zero.astype(np.uint64).sum(axis=0)
        if len(singles):
            which=live[:,singles].argmax(axis=0)
            accum+=self.delta[idx[which],singles].astype(np.uint64).sum(axis=0)
        if len(collisions):
            width=self.x.shape[1]
            for o in collisions:
                used=np.flatnonzero(live[:,o])
                g=self.e[idx[used],o].astype(np.int32)@self.x[idx[used]].astype(np.int32)
                f=np.arange(o*width,(o+1)*width,dtype=np.uint32)
                h=np.clip(g,-CLIP,CLIP).astype(np.uint32)^(f+np.uint32(self.layer*7919))
                r=h.astype(np.uint64).reshape(-1,8).sum(axis=0)&MASK
                accum += (r-self.zero[o].astype(np.uint64))&MASK
        return (accum&MASK).astype(np.uint32),len(collisions)
def run():
    rng=np.random.default_rng(20261227)
    print("synthetic live-error probability, overlap rows / 32, recomputed fraction")
    checks=0
    for p in (0,.01,.025,.05,.10,.2,.5,1):
        e=rng.integers(-8,8,(48,32),dtype=np.int8)
        e[rng.random(e.shape)>=p]=0
        x=rng.integers(-8,8,(48,768),dtype=np.int8)
        # zero vector, extreme and saturation cases
        x[0]=0
        if p==1: e[1]=-8; x[1]=-8; e[2]=7; x[2]=-8
        table=Table(e,x)
        rows=0
        for i in range(80):
            idx=rng.integers(0,len(e),16)
            if i%13==0: idx.fill(i%len(e))
            if i==1: idx.fill(1)
            expected=baseline(e,x,idx)
            actual,c=table.digest(idx)
            assert np.array_equal(expected,actual),(p,i,expected,actual)
            rows+=c; checks+=1
        mean=rows/80
        print(f"{p:6.3f} {mean:8.3f} {mean/32:8.3%}")
    print(f"PASS: {checks} deterministic equality cases (only linear-layer digest, synthetic factors).")
if __name__=="__main__": run()
