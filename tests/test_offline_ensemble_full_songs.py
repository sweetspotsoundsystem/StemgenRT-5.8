from stemgenrt import offline_ensemble_full_songs as evaluation


def test_catalogue_decision_uses_four_source_means_and_all_supported_guards():
    def row(v):
        return {"mean":v,"ci95":[.001,.3],"artists":{"studio_a":12,"studio_b":11}}
    metrics={k:row(.051) for k in (*evaluation.ROLES,"four_stems",*evaluation.scoring.KINDS[1:])}
    assert all(evaluation.qualifications("commercial",metrics).values())
    metrics["four_stems"]=row(.040)
    assert not evaluation.qualifications("studio",metrics)["four_stems"]
    assert evaluation.qualifications("external",metrics)["four_stems"]
    metrics["bass_absent"]=row(-.051)
    assert not evaluation.qualifications("external",metrics)["interventions"]
    metrics["bass_absent"]=row(None)
    assert evaluation.qualifications("external",metrics)["interventions"]

def test_native_offline_stream_resets_between_inputs_and_flushes_partial_tail():
    from collections import deque
    import numpy as np
    from stemgenrt.offline_ensemble_playback import stream

    class Host:
        graph_alignment_samples=256
        flush_hops=2
        def reset(self):
            self.data=deque(np.zeros((1,4,2,128),np.float32) for _ in range(2))
        def step(self,wave,length):
            value=np.zeros((1,4,2,128),np.float32)
            value[:,0,:,:length]=wave[:,:,:length]
            self.data.append(value)
            return self.data.popleft()
    host=Host()
    for n in (385,1,256,255):
        wave=np.random.default_rng(n).standard_normal((2,n)).astype(np.float32)
        out=stream(host,wave)
        np.testing.assert_array_equal(out[0],wave)
        assert out.shape==(4,2,n) and not np.any(out[1:])
