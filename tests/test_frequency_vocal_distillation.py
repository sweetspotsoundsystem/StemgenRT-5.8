import torch

from stemgenrt import frequency_vocal_distillation as model


def test_broadband_control_matches_each_frequency_teachers_time_window_but_sends_distinct_gradients():
    window = 4096
    ticks = torch.arange(window, dtype=torch.float64)*(2.*torch.pi/window)
    low, high = torch.cos(5*ticks), torch.sin(470*ticks)
    direction = torch.cat((low+high,low-high,torch.zeros_like(low))).repeat(3,2,1)
    truth = torch.cat((.9*low+.1*high,.2*low-.8*high,torch.zeros_like(low))).repeat(3,2,1)
    mix, anchor = direction*.75, torch.zeros_like(direction)
    bank, den, trace = model.targets(mix,anchor,anchor,direction,truth,mix-truth)
    ctl, band = (bank[a] for a in model.RECIPE.arms)
    energy = lambda v: v.unflatten(-1,(-1,window)).square().sum((1,3))
    torch.testing.assert_close(energy(ctl), energy(band), atol=1e-10, rtol=1e-13)
    assert not torch.equal(ctl,band) and not ctl[...,-window:].any() and not band[...,-window:].any()
    assert trace["moved_windows"] == [2,2,2] and all(c[-1] == 0. for c in trace["window_control_fraction"])
    y = anchor.clone().requires_grad_()
    plain = model.base.distillation_loss(y,ctl,den)
    selected = model.base.distillation_loss(y,band,den)
    torch.testing.assert_close(plain,selected,rtol=1e-12,atol=1e-14)
    g1,g2 = (torch.autograd.grad(loss,y)[0] for loss in (plain,selected))
    assert g1.isfinite().all() and g2.isfinite().all() and not torch.equal(g1,g2)
