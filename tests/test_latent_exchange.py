"""Analytic state checks, no data fitting and no optimizer."""
import pytest
import torch

from stemgenrt import latent_exchange as task
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator

core,model,stream = task.core,task.model,task.stream


@pytest.fixture(scope="module")
def family():
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(181201)
        peers = {k:SpecialistSeparator(source=k).eval().requires_grad_(False) for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval().requires_grad_(False)
        seed = model.base.StemAttentionRemix("joint")
        seed.layers[-1].weight.normal_(std=.1)
        seed.projection[-1].weight.normal_(std=.02)
        return peers,seed.eval().requires_grad_(False)


def example(family,arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(181202)
        group = task.private(*family,arm)
        if active:
            for v in group["bridge"].receive:
                v.weight.normal_(std=.18)
            for v in group["head"].local:
                v.weight.normal_(std=.02)
    return group.eval().requires_grad_(False)


def noise(batch,hops):
    return .03*torch.randn(batch,2,128*hops,generator=torch.Generator().manual_seed(317))


@pytest.mark.parametrize("arm",task.ARMS)
def test_live_contract(arm):
    spec = task.geometry(arm)
    info = spec["live"]
    assert spec["trainable"]==7911012 and spec["extra_live_parameters"]==8704
    assert info["exchange_queries"]==57 and info["exchange_width"]==8
    assert info["exchange_state_indices"]==[1,6,10] and info["exchange_layer"]==0
    assert info["exchange_hop_offset"]==-1 and not info["current_worker_dependency"]
    assert info["exchange_extra_state"]==info["added_buffer_samples"]==info["lookahead_added_samples"]==0
    assert info["exchange_dense_macs_per_hop"]==218384
    assert info["parameters"]==44440 and info["added_dense_macs_per_hop"]==817168
    assert info["sample_rate"]==44100 and info["hop_samples"]==128 and info["graph_alignment_samples"]==127
    assert info["algorithmic_latency_samples"]==255 and info["embedded_inline_output"]
    assert info["exchange_cross_source"]==(arm=="cross") and not info["file_playback"]


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("hops",[1,7,19])
def test_identity_for_empty_projection(family,arm,batch,hops):
    group = example(family,arm,False)
    graph = task.assemble(group,arm)
    base = model.StreamingRemix(family[0],group["head"])
    x = noise(batch,hops)
    state = graph.initial_state(batch)
    assert len(state)==15
    for piece in (x,x*-.3):
        a,b = graph(piece,*state)
        u,v = base(piece,*state)
        assert torch.equal(a,u)
        assert all(torch.equal(l,r) for l,r in zip(b,v,strict=True))
        state = b


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("block",[128,256,640,32768])
def test_nonzero_exchange_is_chunk_invariant(family,arm,batch,block):
    net = task.assemble(example(family,arm),arm)
    x = noise(batch,26)
    guard = []
    fixed = core.context(net.peers,x,12*128,lambda:guard.append(True),exchange=net.adapter.bridge)
    expected = core.refine(fixed,net.adapter.head,"joint")
    actual = net.separate(x,block=block)[...,12*128:]
    assert len(guard)>=3 and actual.shape==(batch,4,2,14*128)
    torch.testing.assert_close(actual,expected,rtol=2.e-4,atol=2.e-5)
    torch.testing.assert_close(actual.sum(1),x[...,12*128:],rtol=2.e-5,atol=2.e-6)


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("sender",range(3))
@pytest.mark.parametrize("receiver",range(3))
def test_existing_state_is_the_only_cross_worker_dependency(family,arm,sender,receiver):
    peers = family[0]
    bridge = example(family,arm)["bridge"]
    x = noise(1,1)
    state = stream.begin(peers,1)
    control = stream.analyze(peers,x,state,exchange=bridge)[0][receiver]
    slot = model.LOCAL[sender]
    state[slot][1].fill_(.27)
    changed = stream.analyze(peers,x,state,exchange=bridge)[0][receiver]
    assert torch.equal(changed,control)==(sender!=receiver)
    state[slot][1].zero_()
    state[slot][0].fill_(.27)
    changed = stream.analyze(peers,x,state,exchange=bridge)[0][receiver]
    assert torch.equal(changed,control)==(sender!=receiver and arm=="self")


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("hops",[2,3,10,17])
def test_no_future_audio_and_no_other_batch_item(family,arm,hops):
    net = task.assemble(example(family,arm),arm)
    x = noise(2,hops)
    y = x.clone()
    y[0,...,-128:]*=-10.
    y[1].zero_()
    a,_ = net(x)
    b,_ = net(y)
    assert torch.equal(a[0,...,:-128],b[0,...,:-128])
    assert not torch.equal(a[0,...,-128:],b[0,...,-128:])


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("worker",range(3))
def test_first_layer_ignores_all_injected_messages(family,arm,worker):
    net = task.assemble(example(family,arm),arm)
    state = stream.begin(net.peers,1)
    x = noise(1,17)
    a = stream.analyze(net.peers,x,state)[3]
    b = stream.analyze(net.peers,x,state,exchange=net.adapter.bridge)[3]
    for j in (model.LOCAL[worker],model.GLOBAL[worker]):
        assert torch.equal(a[j][0],b[j][0]) and not torch.equal(a[j][1],b[j][1])


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("fault",["head","geometry","train","dtype","arm","width","worker","mask","nan"])
def test_assembly_rejects_changes(family,arm,fault):
    group = example(family,arm)
    stage = group["bridge"]
    if fault=="head":group["head"].route_0[0,0]+=1.
    if fault=="geometry":stage.offset_2[1,0]+=1.
    if fault=="mask":stage.allowed_0.logical_not_()
    if fault=="train":group["head"].train()
    if fault=="dtype":stage.double()
    if fault=="arm":stage.arm="other"
    if fault=="width":stage.query[1]=torch.nn.Linear(2,3)
    if fault=="worker":group["workers"].pop("vocals")
    if fault=="nan":stage.receive[2].weight[0,0]=float("nan")
    with pytest.raises(ValueError):task.assemble(group,arm)

@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("active",[True,False])
@pytest.mark.parametrize("quiet",[True,False])
def test_derivatives_reach_every_stage(family,arm,active,quiet):
    # Synthetic inputs only. No optimizer, parameter update or data fit.
    group = example(family,arm,active).train().requires_grad_(True)
    x = noise(2,20)
    if quiet:
        x[1].zero_()
        x[0,...,-384:].zero_()
    cache = core.context(group["workers"],x,12*128,lambda:None,exchange=group["bridge"])
    y = core.refine(cache,group["head"],"joint")
    probe = y.square().sum()+.03*y[:,1].mean()
    parts = dict(group.named_parameters())
    gradients = dict(zip(parts,torch.autograd.grad(probe,list(parts.values())),strict=True))
    assert all(t.isfinite().all() for t in gradients.values())
    for k,t in gradients.items():
        if k.startswith("bridge."):
            assert bool(torch.count_nonzero(t))==(active or k.startswith("bridge.receive."))
    for key in ("workers.drums.","workers.bass.","workers.vocals.","head.","bridge."):
        assert any(torch.count_nonzero(t) for n,t in gradients.items() if n.startswith(key))
    assert all(t.grad is None for branch in family[0].values() for t in branch.parameters())
    with torch.no_grad():
        net = task.assemble(group.eval().requires_grad_(False),arm)
        expected = net.separate(x,block=128)[...,12*128:]
        torch.testing.assert_close(y,expected,rtol=2.e-4,atol=2.e-5)


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("index",range(3))
def test_physical_frequency_prior_and_allowed_grid(arm,index):
    offset,allowed = task.coordinates(index,arm)
    assert offset.shape==(task.BANDS[index],sum(task.BANDS)) and offset.max()==0.
    assert offset.min()==-4.5 and allowed.dtype==torch.bool
    assert int(allowed.sum())==(57 if arm=="cross" else task.BANDS[index])
    first = sum(task.BANDS[:index])
    assert torch.count_nonzero(offset[:,first:first+task.BANDS[index]].diagonal())==0
    assert torch.equal(offset.amax(-1),torch.zeros(task.BANDS[index]))


@pytest.mark.parametrize("arm",task.ARMS)
@pytest.mark.parametrize("i",range(3))
def test_nonzero_gradient_uses_only_permitted_messages(arm,i):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(181203)
        bridge = task.Bridge(arm)
        with torch.no_grad():bridge.receive[i].weight.fill_(.25)
        queries = torch.randn(1,4,task.BANDS[i],task.WIDTHS[i])
        keys = torch.randn(1,4,57,8)
        values = torch.randn_like(keys,requires_grad=True)
        change = bridge.listen(i,queries,keys,values)-queries
        slope, = torch.autograd.grad(change[:,1].sum(),values)
        assert torch.count_nonzero(slope[:,(0,2,3)])==0
        active = slope[0,1].abs().sum(-1)>0.
        assert torch.equal(active,task.coordinates(i,arm)[1])


@pytest.mark.parametrize("bad",["joint","last",None,"Self",""])
def test_invalid_exchange(bad):
    with pytest.raises(ValueError):task.geometry(bad)
    with pytest.raises(ValueError):task.Bridge(bad)


def ort_session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("arm",task.ARMS)
def test_full_and_concurrent_worker_export(family,tmp_path,arm):
    from stemgenrt import latent_exchange_workers as deploy
    from stemgenrt._export.helpers import model_state_sha256,sha
    from stemgenrt.hop_remix_export import emit_inline
    net = task.assemble(example(family,arm),arm)
    identity = model_state_sha256(net)
    rng = torch.random.get_rng_state().clone()
    full = tmp_path/"combined.onnx"
    root = tmp_path/"parts"
    meta = deploy.export_fp32(net,full)
    split = deploy.export_workers(net,root)
    assert meta["model_sha256"]==split["model_sha256"]==identity==model_state_sha256(net)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert meta["architecture"]==split["architecture"]==task.geometry(arm)["live"]
    assert not split["native_host_qualified"] and meta["onnx_sha256"]==sha(full)
    assert split["transfer"]["sha256"]==sha(root/"worker.bin")
    assert [v["source"] for v in split["branches"]]==list(task.SOURCES)
    branches = []
    for i,row in enumerate(split["branches"]):
        path = root/row["path"]
        assert sha(path)==row["sha256"] and row["model_sha256"]==identity
        assert row["interface"]["peer_state_indices"]==[slot for k,slot in enumerate(model.LOCAL) if k!=i]
        branches.append(ort_session(path))
    main = ort_session(full)
    state = net.initial_state(1)
    monolithic = state
    workers = state
    def ort_call(session,items):
        feed = {entry.name:t.numpy() for entry,t in zip(session.get_inputs(),items,strict=True)}
        return tuple(map(torch.from_numpy,session.run(None,feed)))
    def check(actual,expected):
        for x,y in zip(actual,expected,strict=True):
            torch.testing.assert_close(x,y,atol=2.e-5,rtol=2.e-4)
    dry = noise(1,12)
    dry[...,128:384].zero_()
    dry[...,512:640]*=-4.
    dry[...,-128:].zero_()
    denominator = net.peers["drums"].synthesis.spectral_denominator
    for x in dry.split(128,-1):
        answer,state = net.process_inline(x,*state)
        decoded,*monolithic = ort_call(main,(x,*monolithic))
        check((decoded,*monolithic),(answer,*state))
        next_states,signals = [],[]
        for i,runner in enumerate(branches):
            left,right = deploy.SLOTS[i:i+2]
            extras = [workers[k][:1] for k in split["branches"][i]["interface"]["peer_state_indices"]]
            out,*after = ort_call(runner,(x,*workers[left:right],*extras))
            signals.append(out[:,0])
            next_states.extend(after)
        check(next_states,state[:13])
        # The final stage reads previous and returned information after
        # dispatch. No branch consumes another branch's newly written data.
        physical = workers[0][...,-128:]
        audio = stream.combine(physical,signals)
        pending = stream.combine(x,[next_states[j][:,0]/denominator for j in (3,8,12)])
        estimates = torch.cat((audio,pending),dim=1)
        memory = torch.stack((model.last_layer(workers),model.last_layer(next_states)),dim=1)
        raw,*history = net.adapter.head(physical,estimates,*workers[13:],memory)
        workers = (*next_states,*history)
        calculated = emit_inline(raw,x,workers)
        check((calculated,*workers),(answer,*state))
        check((calculated,*workers),(decoded,*monolithic))
    with pytest.raises(ValueError):deploy.export_workers(net,root)
    with pytest.raises(ValueError):deploy.export_fp32(net,full)


@pytest.mark.parametrize("index",[-1,3,None,False,"1"])
def test_bad_worker_index(index):
    from stemgenrt import latent_exchange_workers as deploy
    with pytest.raises(ValueError):deploy.neighbors(index)
