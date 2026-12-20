"""Evaluate real protected waveforms against the parent, current-hop control, and prior Haar model."""
import numpy as np
from . import bounded_readout_evaluation as bounded, context_readout as method, data
from .bass_vocal_training import parent_pair
from .peer_readout_training import allowed,read,record_lock,save,sha

PAIRS=(("context","parent"),("current","parent"),("context","current"),("context","haar"),("current","haar"))


def collect(p,digest,out,models,panel,*,method=method,extended_parents=None,previous_roles=(("subband","haar"),),parent_key="peers",outputs_for_audio=None):
    end=read(out/"endpoint.json")
    h=sha(out/"endpoint.json")
    saved=out/"paired.pt"
    if end["plan_sha256"]!=digest or sha(saved)!=end["checkpoint_sha256"]:
        raise ValueError("Require both completed contextual GPU fits")
    heads=[method.deploy(saved,end["checkpoint_sha256"],arm,p[parent_key]).cuda() for arm in method.RECIPE.arms]
    tracks=models[0]
    if panel=="development":
        ref=p["valid"]
        manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    pair=parent_pair(models)
    seen=set()
    folder=out/panel/"cuda"
    folder.mkdir(exist_ok=True,parents=True)
    for i,item in enumerate(p[panel]):
        allowed(p)
        path=folder/f"{i:03d}.json"
        previous=p["previous_rows"][panel+"/"+path.name]
        identity=dict(item,plan_sha256=digest,endpoint_sha256=h,device="cuda",prior_row_sha256=previous["sha256"])
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                if any(read(path).get(k)!=v for k,v in identity.items()):
                    raise ValueError("Contextual readout source or endpoint differs")
            else:
                old=read(previous["path"])
                if sha(previous["path"])!=previous["sha256"] or any(old[k]!=v for k,v in item.items()):
                    raise ValueError("Different prior model or artist")
                row=bounded.measure(p,models,pair,heads,tracks[item["id"]],item,seen,roles=method.RECIPE.arms,history_samples=method.HISTORY,extended_parents=extended_parents,outputs_for_audio=outputs_for_audio)
                if old["signal"]!=row["signal"] or old["active"]!=row["active"]:
                    raise ValueError("Reference waveform measurements changed")
                np.testing.assert_allclose(old["errors"][old["roles"].index("parent")],row["errors"][0],rtol=1e-12,atol=1e-12)
                for source_name,report_name in previous_roles:
                    row["roles"].append(report_name)
                    row["errors"].append(old["errors"][old["roles"].index(source_name)])
                save(path,identity|row)
        print(panel,i+1,item["artist"],flush=True)


def report(p,digest,out):
    return bounded.report(p,digest,out,pairs=PAIRS,candidate="context",control="current",prior="haar")
