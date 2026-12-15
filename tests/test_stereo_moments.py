"""Synthetic analysis, transfer and overlap tests for the short and long paths."""
import math
import pytest
import torch

from stemgenrt import stereo_moments as m


@pytest.fixture(scope="module")
def tables():
    return m.constants()


@pytest.mark.parametrize("n,k",[(256,64),(32,32),(1,1),(7,3)])
def test_orthogonal_rows(n,k):
    rows=m.cosine(n,k).double()
    torch.testing.assert_close(rows@rows.T,torch.eye(k,dtype=rows.dtype),atol=1.e-7,rtol=1.e-7)


@pytest.mark.parametrize("n,k",[(1,2),(0,1),(1,0),(-3,2),(6.,1),(True,1),(2,False)])
def test_invalid_basis(n,k):
    with pytest.raises(ValueError):
        m.cosine(n,k)


@pytest.mark.parametrize("p",range(128))
def test_short_path_reconstructs_every_impulse(p,tables):
    current=torch.zeros(1,4,2,128)
    current[0,p%4,(p//4)%2,p]=1.
    long,short=tables["long_basis"],tables["short_basis"]
    z=m.analysis(torch.ones_like(current),current,long,short)
    assert z.shape==(1,352,4,2)
    fast=z[:,64:].reshape(1,9,32,4,2)
    seen=fast[0].square().sum((1,2,3)).nonzero().flatten()
    assert seen.tolist()==[p//16,p//16+1]
    z[:,:64]=0.
    y=m.synthesis(z,long,short)
    torch.testing.assert_close(y,current,rtol=1.e-6,atol=1.e-7)


@pytest.mark.parametrize("j",range(64))
def test_long_path_returns_the_current_half(j,tables):
    x=torch.arange(256,dtype=torch.float64)
    wave=torch.cos((x+.5)*(j*math.pi/256))*math.sqrt((1 if j==0 else 2)/256)
    samples=wave.float().reshape(1,1,1,256).expand(-1,4,2,-1)
    long,short=tables["long_basis"],tables["short_basis"]
    z=m.analysis(samples[...,:128],samples[...,128:],long,short)
    expected=torch.zeros(1,64,4,2)
    expected[:,j]=1.
    torch.testing.assert_close(z[:,:64],expected,rtol=1.e-6,atol=5.e-7)
    z[:,64:]=0.
    torch.testing.assert_close(m.synthesis(z,long,short),samples[...,128:],atol=1.e-7,rtol=1.e-5)


@pytest.mark.parametrize("pooled",[True,False])
@pytest.mark.parametrize("scale",[0.,1.e-11,1.e-5,.2,1.,7.,1.e3])
@pytest.mark.parametrize("seed",range(5))
def test_local_relationships_match_gram_matrix(tables,seed,pooled,scale):
    rng=torch.Generator().manual_seed(seed)
    x=torch.randn(2,352,4,2,generator=rng)*scale
    dry=torch.randn(2,2,128,generator=rng)*scale
    actual=m.moments(x,dry,tables["triangle"],pooled)
    gram=x.double()@x.double().transpose(-1,-2)
    total=gram.diagonal(dim1=2,dim2=3).sum(-1,keepdim=True)
    ref=dry.double().square().mean((1,2),keepdim=True)+1.e-12
    i,j=torch.triu_indices(4,4)
    expected=torch.cat((gram[:,:,i,j]/(total+.01*ref),torch.log1p(total/ref)),-1)
    if pooled:
        for chunk in (expected[:,:64],expected[:,64:]):
            chunk.copy_(chunk.mean(1,keepdim=True).expand_as(chunk))
    torch.testing.assert_close(actual.double(),expected,atol=2.e-6,rtol=1.e-6)


def example(n,seed):
    rng=torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net=m.Exchange(96).eval().requires_grad_(False)
    for layer in net.out:
        layer.weight.normal_(std=.08,generator=rng)
    prev,x=torch.randn(2,n,4,2,128,generator=rng)
    return net,prev,x,x.sum(1),tuple(torch.randn(n,96,generator=rng) for _ in range(3))


@pytest.mark.parametrize("pooled",[False,True])
@pytest.mark.parametrize("seed",range(8))
def test_stereo_basis_and_common_level(pooled,seed):
    model,past,current,mix,h=example(4,seed)
    angle=(seed+1)*.35
    a,b=math.cos(angle),math.sin(angle)
    q=torch.tensor([[a,-b],[b,a]],dtype=torch.float32)
    gate=torch.ones(4,3)
    y=model(past,current,mix,h,gate,pooled)
    assert torch.isfinite(y).all() and torch.count_nonzero(y)>0
    assert not torch.count_nonzero(y[...,0]) and not torch.count_nonzero(y[...,-1])
    r=model(q@past,q@current,q@mix,h,gate,pooled)
    torch.testing.assert_close(r,q@y,atol=2.e-6,rtol=2.e-5)
    scaled=model(-2*past,-2*current,-2*mix,h,gate,pooled)
    torch.testing.assert_close(scaled,-2*y,atol=2.e-6,rtol=1.e-5)


@pytest.mark.parametrize("pooled",[False,True])
@pytest.mark.parametrize("j",range(3))
def test_individual_gates(pooled,j):
    model,past,current,mix,h=example(3,29+j)
    gate=torch.ones(3,3)
    y=model(past,current,mix,h,gate,pooled)
    gate[:,j]=0.
    other=model(past,current,mix,h,gate,pooled)
    y[:,j]=0.
    assert torch.equal(y,other)


@pytest.mark.parametrize("key",["long_basis","short_basis","triangle","bins","envelope"])
def test_changed_constants(key):
    model=m.Exchange(96)
    model.inspect(96)
    getattr(model,key).view(-1)[0]+=1
    with pytest.raises(ValueError):
        model.inspect(96)


def test_cost_and_size():
    model=m.Exchange(96)
    assert m.dense(96)==458880
    assert sum(p.numel() for p in model.parameters())==6588
    assert m.dense(96)+281344<13252672*.06
    assert m.LIMIT==.2
