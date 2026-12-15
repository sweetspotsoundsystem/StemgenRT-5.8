"""Short, causal stereo waveform continuation for each frozen specialist and the residual."""
import torch

H = 128
GROUP = 16
BINS = H//GROUP
PAST = 5*BINS
FIRST = 2*BINS
LAST = 14*BINS
KEEP = LAST+PAST
STEP = 2
POINTS = PAST//STEP
COUNT = (LAST-FIRST)//2+1
BETA = 32.
EPS = 1.e-12
CAP = 1.25


def offsets():
    """The final candidate value always precedes the current hop."""
    lags = torch.arange(FIRST,LAST+1,2,dtype=torch.long)
    span = torch.cat((torch.arange(0,PAST,STEP),torch.arange(PAST-1,PAST+BINS+1)))
    return (KEEP-PAST-lags[:,None]+span).flatten()


def reconstruction():
    j = torch.arange(H,dtype=torch.float32)
    center = (j+.5)/GROUP+.5
    row = torch.arange(BINS+2,dtype=torch.float32)
    return (1.-(row[:,None]-center).abs()).clamp_min(0.)


def compress(stems):
    return stems.reshape(stems.size(0),4,2,-1,GROUP).mean(-1)


def block_power(x):
    return x.square().mean((-1,-2))


def predict(stems,history,indices,basis):
    """Look up 49 earlier periods. Share one distribution over both ears per stem."""
    b = stems.size(0)
    if not torch.jit.is_tracing():
        if (stems.ndim!=4 or min(stems.shape)<=0 or stems.shape[1:3]!=(4,2) or stems.size(-1)%H
                or history.shape!=(b,4,2,KEEP) or history.device!=stems.device
                or history.dtype!=stems.dtype or history.requires_grad or stems.requires_grad):
            raise ValueError("Expected complete frozen estimates and compressed history")
    packed = compress(stems)
    both = torch.cat((history,packed),dim=-1)
    if torch.jit.is_tracing():
        # A file deck can group several successive hops into one ONNX call.
        left = torch.arange(stems.size(-1)//H,device=both.device)[:,None]*BINS
        index = left+torch.arange(KEEP+BINS,device=both.device)
        windows = both.index_select(-1,index.flatten()).reshape(b,4,2,-1,KEEP+BINS)
        rows = windows.permute(0,3,1,2,4).reshape(-1,4,2,KEEP+BINS).contiguous()
    else:
        rows = both.unfold(-1,KEEP+BINS,BINS).permute(0,3,1,2,4).reshape(-1,4,2,KEEP+BINS).contiguous()
    gathered = rows.permute(0,3,1,2).contiguous().index_select(1,indices)
    search = gathered.reshape(-1,COUNT,POINTS+BINS+2,4,2).permute(0,3,1,4,2)
    recent = rows[...,KEEP-PAST:KEEP:STEP].unsqueeze(2)
    old = search[...,:POINTS]
    similarity = 2.*(old*recent).mean((-1,-2))/(block_power(old)+block_power(recent)+EPS)
    probability = torch.softmax(BETA*similarity,dim=-1)
    score = (probability*similarity).sum(-1).clamp(0.,1.)
    signal = (probability[...,None,None]*search[...,POINTS:]).sum(dim=2)
    forecast = torch.matmul(signal,basis)
    return forecast.reshape(b,-1,4,2,H),score.reshape(b,-1,4),both[...,-KEEP:].contiguous()


def current(base,basis):
    """A low pass of only the current estimate with constant extension at either end."""
    means = base.reshape(*base.shape[:-1],BINS,GROUP).mean(-1)
    padded = torch.cat((means[...,:1],means,means[...,-1:]),dim=-1)
    return torch.matmul(padded,basis)


def restrict(y,score,base,dry):
    """The common modulation is zero on silence or nonpositive current agreement."""
    old = block_power(y)
    energy = block_power(base)
    ratio = (CAP*CAP*energy/(old+EPS)).clamp(0.,1.).sqrt()
    match = 2.*(y*base).mean((-1,-2))/(energy+old+EPS)
    level = (old-energy)/(old+energy+EPS)
    mixture = 2.*(y*dry).mean((-1,-2))/(old+block_power(dry)+EPS)
    cues = torch.cat((score,match,level,mixture),dim=-1)
    return (ratio*score.square()*match.clamp(0.,1.))[...,None,None],cues


def dense(smooth):
    """Count comparisons, weighted continuations, reconstruction and signal measurements."""
    # Two products per query sample per lag, plus the norm of the query.
    search = 4*(2*POINTS*(2*COUNT+1)+COUNT*(1+2*(BINS+2)))
    inverse = 4*2*H*(BINS+2)*(2 if smooth else 1)
    # Norms of forecast, base and dry. Two inner products per stem.
    observations = (4*4+1)*2*H
    return search+inverse+observations
