"""Use distant, spectrally matched backing passages to adjust Vocal and Other without copying donor phase."""
import math
import numpy as np
import torch
from torch.nn import functional as F

ARMS=("energy","matched")
NFFT,HOP,GRID=1024,256,8
BLOCK_GRIDS=16
HALF=NFFT//2


def smooth(x,low,high):
    z=((x-low)/(high-low)).clamp(0,1)
    return z*z*(3-2*z)


class Passages:
    """Analyze one separated stereo track and retrieve alternative backing passages."""
    def __init__(self,base):
        if base.ndim!=3 or base.shape[:2]!=(4,2) or base.dtype!=torch.float32 or not base.shape[-1]:
            raise ValueError("Expected four aligned stereo source estimates")
        self.base=base;self.n=base.shape[-1];self.device=base.device
        self.frames=1+self.n//HOP;self.grids=(self.frames+GRID-1)//GRID
        self.window=torch.hann_window(NFFT,periodic=True,device=base.device,dtype=torch.float64)
        self.windows=F.pad(base,(HALF,HALF)).unfold(-1,NFFT,HOP)
        hz=torch.arange(HALF+1,device=base.device,dtype=torch.float64)*44100/NFFT
        edges=torch.from_numpy(np.geomspace(50,12000,13)).to(base.device)
        m=((hz[:,None]>=edges[:-1])&(hz[:,None]<edges[1:])).double()
        self.bandmeans=m/m.sum(0,keepdim=True).clamp_min(1.)
        self.roles=torch.bucketize(hz,torch.tensor([300.,3000.],device=base.device,dtype=torch.float64),right=True)
        self.power,self.fingerprint=self.descriptors()
        self.rms=self.power[:,[0,1,3]].sum(1).sqrt()
        self.positions=torch.arange(self.grids,device=base.device)
        self.normalizer=None

    def spectrum(self,roles,frames):
        return torch.fft.rfft(self.windows[roles][:,:,frames,:].double()*self.window,n=NFFT)

    def descriptors(self):
        summaries=[];energies=[]
        for start in range(0,self.frames,BLOCK_GRIDS*GRID):
            end=min(start+BLOCK_GRIDS*GRID,self.frames)
            spec=self.spectrum(slice(None),slice(start,end))
            power=(spec.real.square()+spec.imag.square()).mean(1)
            levels=power.sum(-1);bands=power[[0,1,3]]@self.bandmeans
            pad=-(end-start)%GRID
            count=torch.ones(end-start,device=self.device,dtype=torch.float64)
            count=F.pad(count,(0,pad)).reshape(-1,GRID).sum(1)
            energies.append(F.pad(levels,(0,pad)).reshape(4,-1,GRID).sum(-1).T/count[:,None])
            means=F.pad(bands,(0,0,0,pad)).reshape(3,-1,GRID,12).sum(2).permute(1,0,2)/count[:,None,None]
            summaries.append(torch.log1p(100*means/means.sum((1,2),keepdim=True).clamp_min(1e-12)).reshape(-1,36))
        core=torch.cat(summaries)
        sequence=torch.cat((torch.cat((core[:1],core[:-1])),core,torch.cat((core[1:],core[-1:]))),dim=1)
        return torch.cat(energies),F.normalize(sequence,dim=1,eps=1e-12)

    def donors(self,arm):
        if arm not in ARMS:raise ValueError("Unknown backing match")
        all_idx=[];all_scales=[];all_gates=[];all_valid=[]
        log=self.rms.clamp_min(1e-12).log();allp=self.positions
        share=self.power/self.power.sum(1,keepdim=True).clamp_min(1e-12)
        activity=smooth(share[:,0]+share[:,1],.03,.15)*smooth(share[:,2],.005,.05)*smooth(share[:,3],.005,.05)
        for at in range(0,self.grids,64):
            pos=allp[at:at+64];sim=self.fingerprint[pos]@self.fingerprint.T
            ratio=log[pos,None]-log[None,:]
            mask=((pos[:,None]-allp).abs()>=54)&(ratio.abs()<=math.log(2.))&(self.rms[pos,None]>1e-9)&(self.rms[None,:]>1e-9)
            rank=torch.round((sim if arm=="matched" else -ratio.abs())*100000).long()
            indices=[];valid=torch.ones_like(pos,dtype=torch.bool)
            for _ in range(3):
                valid=valid&mask.any(1)
                index=rank.masked_fill(~mask,-10**12).argmax(1);indices.append(index)
                mask=mask&((index[:,None]-allp).abs()>=11)
            idx=torch.stack(indices,dim=1);cos=sim.gather(1,idx).mean(1).clamp(-1,1)
            gains=ratio.gather(1,idx).exp().clamp(.5,2.)
            all_idx.append(idx);all_scales.append(gains);all_gates.append(activity[pos]*smooth(cos,.65,.90)*valid);all_valid.append(valid)
        idx,scales,gates,valid=map(torch.cat,(all_idx,all_scales,all_gates,all_valid))
        count=int(valid.sum().item())
        distance=(idx-self.positions[:,None]).abs()[valid].double().mean().item()*GRID*HOP/44100 if count else None
        return idx,scales,gates,dict(grids=self.grids,three_donors=count,active_grids=int((gates>0).sum().item()),mean_donor_distance_seconds=distance)

    def normalization(self):
        if self.normalizer is None:
            n=(self.frames-1)*HOP+NFFT
            den=self.window.new_zeros(n)
            for phase in range(4):
                count=len(range(phase,self.frames,4))
                if count:den[phase*HOP:phase*HOP+count*NFFT].view(count,NFFT).add_(self.window.square())
            self.normalizer=den[HALF:HALF+self.n].clamp_min(1e-12)
        return self.normalizer

    def corrections(self,arm,coefficients=None):
        """Construct six physical basis signals or directly synthesize the weighted Vocal correction."""
        if coefficients is not None and (coefficients.shape!=(6,) or not torch.isfinite(coefficients).all() or torch.any((coefficients<0)|(coefficients>1))):
            raise ValueError("Expected six finite gains in the registered bounds")
        ids,scale,gate,diagnostics=self.donors(arm)
        padded=(self.frames-1)*HOP+NFFT;count=6 if coefficients is None else 1
        output=self.window.new_zeros((count,2,padded))
        for at in range(0,self.frames,BLOCK_GRIDS*GRID):
            end=min(at+BLOCK_GRIDS*GRID,self.frames);frame=torch.arange(at,end,device=self.device);group=frame//GRID
            current=self.spectrum(slice(2,4),slice(at,end))
            mag=(current.real.square()+current.imag.square()).mean(1).sqrt()
            donors=[]
            for j in range(3):
                indices=(ids[group,j]*GRID+frame%GRID).clamp_max(self.frames-1)
                other=self.spectrum(slice(3,4),indices)[0]
                donors.append((other.real.square()+other.imag.square()).mean(0).sqrt()*scale[group,j,None])
            first,second,third=donors
            # Only the median value is needed. CUDA's indexed median disallows deterministic execution.
            predicted=torch.maximum(torch.minimum(first,second),torch.minimum(torch.maximum(first,second),third))
            limit=.25*torch.minimum(mag[0],mag[1])
            difference=(mag[1]-predicted).clamp(-limit,limit)*gate[group,None]
            residual=current.sum(0);rmag=(residual.real.square()+residual.imag.square()).mean(0).sqrt()
            unit=residual/rmag.clamp_min(1e-12)
            if coefficients is None:
                basis=torch.stack([difference.clamp_min(0)*(self.roles==k) for k in range(3)]+[difference.clamp_max(0)*(self.roles==k) for k in range(3)])
            else:
                basis=(difference.clamp_min(0)*coefficients[:3][self.roles]+difference.clamp_max(0)*coefficients[3:][self.roles])[None]
            segments=torch.fft.irfft(basis[:,None]*unit[None],n=NFFT)*self.window
            for phase in range(min(4,end-at)):
                frames=segments[:,:,phase::4,:].reshape(count,2,-1);start=(at+phase)*HOP
                output[...,start:start+frames.shape[-1]].add_(frames)
        return output[...,HALF:HALF+self.n]/self.normalization(),diagnostics


def render(mix,base,arm,coefficients):
    x=torch.from_numpy(np.asarray(mix));y=torch.from_numpy(np.asarray(base));weights=torch.as_tensor(coefficients,dtype=torch.float64)
    if y.shape!=(4,*x.shape) or not torch.equal(y[3],x-((y[0]+y[1])+y[2])):
        raise ValueError("Expected additive real stereo stems")
    change,_=Passages(y).corrections(arm,weights)
    d,b,v=y[0],y[1],(y[2].double()+change[0]).float()
    return torch.stack((d,b,v,x-((d+b)+v))).numpy()
