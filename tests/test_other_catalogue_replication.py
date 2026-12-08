from stemgenrt import other_catalogue_replication as study


def test_other_replication_requires_each_primary_and_noninferiority_criterion():
    def value(mean, lower):
        return dict(mean=mean,ci95=[lower,max(mean+.01,lower)])
    t={k:value(.01,-.01) for k in study.study.KINDS[1:]}
    t.update(other=value(.03,.001),vocals=value(-.01,-.025),four_stems=value(.008,.001),drums=value(0,0),bass=value(0,0))
    frozen={"other":value(.01,.001)}
    assert all(study.criteria(t,frozen).values())
    assert not study.criteria(t|{"other":value(.04,0)},frozen)["other"]
    assert not study.criteria(t|{"vocals":value(-.009,-.026)},frozen)["vocals"]
    assert not study.criteria(t|{"vocals":dict(mean=None,ci95=[None,None])},frozen)["vocals"]
    assert not study.criteria(t,{"other":value(.011,0)})["frozen_donor"]
    assert not study.criteria(t|{"drums_solo":value(-.051,-.08)},frozen)["interventions"]
