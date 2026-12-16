"""Keep the paired file schedule with 19 full blocks before the first training sample."""
import torch

from . import sideband_remix as model, window_remix_data as parent

H, DEVICE = model.H,parent.DEVICE
RELEASE, LENGTH = parent.RELEASE,parent.LENGTH
require_cuda,verify_parents,load_peers = parent.require_cuda,parent.verify_parents,parent.load_peers
SHARDS, BATCHES, PER_SHARD = parent.SHARDS,parent.BATCHES,parent.PER_SHARD
SEED, ARTISTS = parent.SEED,parent.ARTISTS
WARM, SAMPLES, TAIL, SPAN = parent.WARM,parent.SAMPLES,parent.TAIL,parent.SPAN
PRE, POST = 19*model.STEP,model.DELAY
original,prior,catalogue = parent.original,parent.prior,parent.catalogue


def geometry():
    if (PRE>WARM or (WARM-PRE)%model.STEP or POST+H>TAIL or model.STEP!=parent.model.STEP
            or PRE!=model.SHAPES[-1][0]*model.STEP or POST!=parent.POST):
        raise ValueError("Inconsistent temporal analysis")


def protocol(first,frozen):
    geometry()
    return parent.protocol(first,frozen)


def validate(p):
    geometry()
    parent.validate(p)


def crop(estimates,dry,truth,start,size):
    b,n = dry.size(0),dry.size(-1)
    if (b<1 or dry.shape!=(b,2,n) or truth.shape!=(b,4,2,n) or estimates.shape!=truth.shape
            or type(start) is not int or type(size) is not int or start<PRE or start%model.STEP
            or size<=0 or size%model.STEP or start+size+POST>n
            or any(x.requires_grad or x.dtype!=torch.float32 or x.device!=dry.device
                   for x in (dry,truth,estimates))):
        raise ValueError("Insufficient history or misaligned data")
    analyzed = slice(start-PRE,start+size+POST)
    scored = slice(start,start+size)
    return tuple(x.clone(memory_format=torch.contiguous_format) for x in (
                estimates[...,analyzed],dry[...,analyzed],dry[...,scored],truth[...,scored]))


def check(rows,batch,samples):
    length = samples+PRE+POST
    shapes = ((batch,4,2,length),(batch,2,length),(batch,2,samples),(batch,4,2,samples))
    if (batch<1 or samples<=0 or samples%model.STEP or len(rows)!=4 or any(
            t.shape!=shape or t.dtype!=torch.float32 or t.device!=DEVICE or not t.is_contiguous()
            or t.is_inference() or t.requires_grad or not torch.isfinite(t).all()
            for t,shape in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid CUDA estimates")
    if not torch.equal(rows[1][...,PRE:-POST],rows[2]):
        raise ArithmeticError("Incorrect training interval")
    a,b,v,r = rows[0].unbind(1)
    if not torch.equal(r,rows[1]-((a+b)+v)):
        raise ArithmeticError("Incorrect reference residual")


@torch.no_grad()
def capture(p,peers,dry,truth):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,SPAN)
            or truth.shape!=(2,4,2,SPAN) or dry.device!=DEVICE or truth.device!=DEVICE):
        raise ValueError("Two full CUDA inputs required")
    rows = crop(original(peers,dry,lambda:require_cuda(p)),dry,truth,WARM,SAMPLES)
    check(rows,2,SAMPLES)
    return rows


def predict(peers,rows,adapter=None):
    if adapter is None:
        return rows[0][...,PRE:-POST]
    y,_ = adapter(rows[1],rows[0])
    return y[...,PRE+POST:]


def prepare(p,peers,shard):
    require_cuda(p)
    geometry()
    return parent.prepare(p,peers,shard,capture_fn=capture)
