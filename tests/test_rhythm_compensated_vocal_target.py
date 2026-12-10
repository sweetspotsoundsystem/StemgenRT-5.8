import numpy as np
import pytest

from stemgenrt import rhythm_compensated_vocal_target as study


def test_joint_target_is_the_least_squares_solution_for_fixed_rhythm():
    rng = np.random.default_rng(911)
    wave = rng.normal(0,.2,(2,801)).astype(np.float32)
    def stems():
        d,b,v = rng.normal(0,.07,(3,*wave.shape)).astype(np.float32)
        return np.stack((d,b,v,wave-((d+b)+v)))
    native, teacher = stems(), stems()
    target = study.compensated_voice(native,teacher)
    pair_midpoint = .5*(teacher[2].astype(float)+wave.astype(float)-native[0]-native[1]-teacher[3])
    np.testing.assert_allclose(target,pair_midpoint,atol=5e-8,rtol=2e-7)
    cost = lambda v: ((v-teacher[2])**2+(wave-native[0]-native[1]-v-teacher[3])**2).sum()
    assert cost(target)<cost(teacher[2])
    np.testing.assert_array_equal(study.compensated_voice(teacher,teacher),teacher[2])
    with pytest.raises(ValueError):
        study.compensated_voice(native[:3],teacher)


def test_both_feasible_targets_share_the_same_three_renders_and_first_stage():
    wave = np.random.default_rng(912).normal(0,.15,(2,702)).astype(np.float32)
    called = []
    def render(x):
        called.append(x.shape[-1])
        index = (np.arange(x.shape[-1],dtype=np.float32)%128)/128.
        d,b,v = (.15+.07*index)*x,.10*x,(.40+.08*index)*x
        return np.stack((d,b,v,x-((d+b)+v))),.4*x
    output, facts, teacher = study.waveforms(wave,render,"cpu")
    assert called==[702,745,787] and tuple(output)==study.ARMS
    assert facts["certificates"]["vocal_only"]["target_sha256"]!=facts["certificates"]["rhythm_compensated"]["target_sha256"]
    assert not np.array_equal(output["vocal_only"][2],output["rhythm_compensated"][2])
    for v in output.values():
        np.testing.assert_array_equal(v[:2],output["original"][:2])
        np.testing.assert_array_equal(v[3],wave-((v[0]+v[1])+v[2]))
    for cert in facts["certificates"].values():
        assert np.all(np.asarray(cert["worst_vocal_ratios"])<=10**(.05/10)*(1+1e-14))
    np.testing.assert_array_equal(teacher[3],wave-((teacher[0]+teacher[1])+teacher[2]))
