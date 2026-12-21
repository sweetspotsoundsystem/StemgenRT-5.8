"""Portable causal FIR corrections for a frozen, four-stem separator."""
import numpy as np

HOP=128
ARMS=("stationary","periodic")
TAPS={"stationary":tuple(range(35)),"periodic":(0,1,2,4,8)}


def basis(arm):
    if arm not in ARMS:
        raise ValueError("Unknown correction bank")
    phase=np.arange(HOP,dtype=np.float64)*(2*np.pi/HOP)
    cols=[np.ones_like(phase)]
    if arm=="periodic":
        for n in (1,2,3):
            cols.extend((np.sqrt(2)*np.cos(n*phase),np.sqrt(2)*np.sin(n*phase)))
    return np.stack(cols,axis=1)


class Correction:
    """Process aligned stereo stems in any chunk size after a stream reset."""
    def __init__(self,arm,coefficients):
        values=np.asarray(coefficients,np.float64)
        if arm not in ARMS or values.shape!=(140,3) or not np.isfinite(values).all():
            raise ValueError("Expected 420 finite calibrated FIR coefficients")
        self.taps=TAPS[arm]
        table=basis(arm)
        self.kernels=np.einsum("ph,lfhs->plfs",table,values.reshape(len(self.taps),4,table.shape[1],3),optimize=False)
        self.reset()

    def reset(self):
        self.previous=np.zeros((4,2,34),np.float32)
        self.position=0

    def process(self,mixture,stems):
        x=np.asarray(mixture)
        y=np.asarray(stems)
        if (x.ndim!=2 or x.shape[0]!=2 or y.shape!=(4,*x.shape) or x.dtype!=np.float32 or y.dtype!=np.float32
                or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.array_equal(y[3],x-((y[0]+y[1])+y[2]))):
            raise ValueError("Expected aligned additive stereo float32 estimates")
        n=x.shape[-1]
        if n==0:
            return y.copy()
        history=np.concatenate((self.previous,np.concatenate((x[None],y[:3]),axis=0)),axis=-1)
        result=np.empty_like(y)
        for left in range(0,n,4096):
            right=min(n,left+4096)
            phases=(self.position+np.arange(left,right))%HOP
            delta=np.zeros((2,right-left,3),np.float64)
            for i,lag in enumerate(self.taps):
                inputs=history[...,34+left-lag:34+right-lag].transpose(1,2,0)
                delta+=np.einsum("ctf,tfs->cts",inputs,self.kernels[phases,i],optimize=False)
            result[:3,:,left:right]=(y[:3,:,left:right].astype(np.float64)+delta.transpose(2,0,1)).astype(np.float32)
        result[3]=x-((result[0]+result[1])+result[2])
        self.previous=history[...,-34:].copy()
        self.position=(self.position+n)%HOP
        return result
