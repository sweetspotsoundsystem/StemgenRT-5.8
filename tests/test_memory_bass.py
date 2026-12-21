import pytest
import torch

from stemgenrt import memory_bass as head


def test_context_and_bands_preserve_the_static_endpoint_and_hop_boundaries():
    gen=torch.Generator().manual_seed(82)
    m,b,d=[torch.randn(2,2,128*5,generator=gen) for _ in range(3)]
    mb=torch.randn(2,5,7,generator=gen);md=torch.randn(2,5,11,generator=gen)
    x=torch.randn(2,2,150,128*5,generator=gen)
    net=head.MemoryBassHead((7,11));ctx=head.context(mb,md,m,b,d)
    assert ctx.shape==(2,5,22)
    basis=head.bands(x);assert basis.shape==(2,2,30,5,128)
    assert torch.count_nonzero(head.dynamic(net(ctx),basis))==0
    with torch.no_grad():net.decoder.bias.fill_(.2)
    z=head.dynamic(net(ctx),basis).unflatten(-1,(-1,128))
    assert z[...,0].count_nonzero()==0 and z[...,-1].count_nonzero()==0 and z[...,64].abs().max()>0
    assert net(ctx).abs().max()<=.75


def test_short_final_block_retains_memory_at_the_same_physical_hop():
    from types import SimpleNamespace
    class Echo:
        def render(self,w,state=None,return_memory=False):
            if state is None:state=torch.zeros_like(w[...,:128])
            tape=torch.cat((state,w),-1);valid=tape[...,:-128]
            result=SimpleNamespace(state=w[...,-128:],deployed=valid[:,None],delayed_mixture=valid)
            memory=valid.unflatten(-1,(-1,128)).mean((1,3))[:,:,None]
            return (result,memory) if return_memory else result
    waves=torch.randn(2,2,128*6-19)
    est,mem=head.with_memory(Echo(),waves,"cpu",block=256)
    expected=torch.nn.functional.pad(waves,(0,19)).unflatten(-1,(-1,128)).mean((1,3))
    torch.testing.assert_close(est,waves);torch.testing.assert_close(mem[...,0],expected)
