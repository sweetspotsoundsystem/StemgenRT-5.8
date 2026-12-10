"""Causal four-stem exchanges weighted by recent, stereo-linked source activity."""
from itertools import combinations

import numpy as np

ARMS=("ungated","gated")
PAIRS=tuple(combinations(range(4),2))
LAGS=(0,1,2,4,8)
HOP=128
HISTORY=8


class Exchange:
    """Apply a trained 60-coefficient bank to any sequence of aligned stereo chunks."""
    def __init__(self,arm,coefficients):
        w=np.asarray(coefficients,dtype=np.float64)
        if arm not in ARMS or w.shape!=(60,) or not np.all(np.isfinite(w)):
            raise ValueError("Expected a finite pair-exchange coefficient bank")
        self.arm=arm
        self.weights=w.reshape(6,2,5).copy()
        self.reset()

    def reset(self):
        self.history=np.zeros((4,2,8),np.float32)
        self.recent=np.zeros((HISTORY,4),np.float64)
        self.frame=np.zeros((4,2,HOP),np.float32)
        self.count=0
        self.previous=np.zeros(6,np.float64)
        self.current=np.zeros(6,np.float64)

    def envelope(self,y):
        n=y.shape[-1]
        if self.arm=="ungated":
            return np.ones((6,n),np.float64)
        gains=np.empty((6,n),np.float64)
        at=0
        while at<n:
            take=min(n-at,HOP-self.count)
            idx=slice(at,at+take)
            dest=slice(self.count,self.count+take)
            fraction=np.arange(self.count,self.count+take,dtype=np.float64)/HOP
            gains[:,idx]=self.previous[:,None]+(self.current-self.previous)[:,None]*fraction
            self.frame[...,dest]=y[...,idx]
            self.count+=take
            at+=take
            if self.count==HOP:
                self.recent[:-1]=self.recent[1:].copy()
                self.recent[-1]=np.square(self.frame,dtype=np.float64).sum(axis=(1,2))
                power=self.recent.sum(axis=0)
                ratio=power/max(1e-12*2*HOP*HISTORY,power.sum())
                v=np.clip((ratio-.005)/.045,0.,1.)
                v=v*v*(3.-2.*v)
                self.previous=self.current
                self.current=np.array([v[a]*v[b] for a,b in PAIRS])
                self.count=0
        return gains

    def process(self,mixture,stems):
        x=np.asarray(mixture);y=np.asarray(stems)
        if (x.ndim!=2 or x.shape[0]!=2 or y.shape!=(4,*x.shape) or x.dtype!=np.float32 or y.dtype!=np.float32
                or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.array_equal(y[3],x-((y[0]+y[1])+y[2]))):
            raise ValueError("Expected aligned additive stereo float32 estimates")
        n=x.shape[-1]
        if not n:return y.copy()
        history=np.concatenate((self.history,y),axis=-1)
        gains=self.envelope(y);out=np.empty_like(y)
        for left in range(0,n,4096):
            right=min(left+4096,n);delta=np.zeros((4,2,right-left),np.float64)
            for i,(a,b) in enumerate(PAIRS):
                move=np.zeros((2,right-left),np.float64)
                for j,source in enumerate((a,b)):
                    for k,lag in enumerate(LAGS):
                        move+=history[source,:,8+left-lag:8+right-lag].astype(np.float64)*self.weights[i,j,k]
                move*=gains[i,None,left:right]
                delta[a]+=move;delta[b]-=move
            out[:3,:,left:right]=(y[:3,:,left:right].astype(np.float64)+delta[:3]).astype(np.float32)
        self.history=history[...,-8:].copy()
        out[3]=x-((out[0]+out[1])+out[2])
        return out
