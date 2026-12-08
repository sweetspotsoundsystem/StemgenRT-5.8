import pytest
import torch

from stemgenrt import remix_vocal_layer_training as study


def example():
    names = ("vocals.backbone.local.1.weight", "vocals.backbone.global_memory.1.bias", "vocals.backbone.mask_heads.0.weight")
    return {k: torch.nn.Parameter(torch.ones(i+2)) for i, k in enumerate(names)}


@pytest.mark.parametrize("arm", study.RECIPE.arms)
def test_only_selected_gradients_survive_before_clipping(arm):
    named = example()
    for tensor in named.values():
        tensor.grad = torch.ones_like(tensor)
    study.restrict_gradients(arm, named)
    for name, tensor in named.items():
        enabled = name.startswith("vocals.backbone.mask_heads.") == (arm == "mask_only")
        assert torch.all(tensor.grad == float(enabled))


@pytest.mark.parametrize("bad", ["weight", "moment"])
def test_partition_rejects_motion_in_an_excluded_group(bad):
    original = example()
    enabled = study.active_names("recurrent_only", original)
    after = {k: v.detach().clone() + float(k in enabled) for k, v in original.items()}
    states = {i: {m: torch.zeros_like(w) for m in ("exp_avg", "exp_avg_sq")} for i, w in enumerate(original.values())}
    record = {"parameters": after, "adam": {"state": states}}
    assert study.check_partition("recurrent_only", record, original) == 5
    k = tuple(original)[-1]
    if bad == "weight":
        after[k][0] += .01
    else:
        states[2]["exp_avg_sq"][0] = .01
    with pytest.raises(ValueError, match="frozen"):
        study.check_partition("recurrent_only", record, original)
