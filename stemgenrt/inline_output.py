"""Write a graph whose output already includes the first finalized overlap sample."""
import argparse
from pathlib import Path
import json

from . import hop_remix, lowband_remix, worker_remix, hybrid_remix
from . import hop_remix_export, lowband_remix_export, worker_remix_export, hybrid_remix_export
from . import atom_inline, atom_remix, atom_remix_export
from . import stem_attention_remix, stem_attention_remix_export
from . import band_state_remix, band_state_remix_export
from .peer_readout_training import read,sha
from .specialist_exchange_export import export_adapter

FAMILIES = ((hop_remix,hop_remix_export),(lowband_remix,lowband_remix_export),
            (worker_remix,worker_remix_export),(hybrid_remix,hybrid_remix_export))


def export_inline(model, destination):
    """Keep the 15 state slots intact. The host must consume every returned block as-is."""
    if type(model) is band_state_remix.StreamingRemix:
        return band_state_remix_export.export_fp32(model,destination)
    if type(model) is stem_attention_remix.StreamingRemix:
        return stem_attention_remix_export.export_fp32(model,destination)
    if type(model) is atom_remix.StreamingRemix:
        return atom_inline.export_inline(model,destination)
    for family,_ in FAMILIES:
        if type(model) is family.StreamingRemix:
            break
    else:
        raise ValueError("Unsupported live model")
    if model.training:
        raise ValueError("Expected an evaluation-mode model")
    family.stream.verify(model.peers)
    formula = hop_remix_export.check_inline(model)

    def inspect(adapter, arm):
        spec = family.inspect_adapter(adapter,arm)
        if (spec["graph_alignment_samples"] != 128 or spec["algorithmic_latency_samples"] != 256
                or spec["lookahead_added_samples"] != 0 or spec["added_buffer_samples"] != 0
                or not spec["live_input"] or spec["file_playback"] or spec["sample_rate"] != 44100
                or spec["hop_samples"] != 128 or spec["flush_hops"] != 1
                or formula["signal_delay_samples"] != 255 or formula["alignment_samples"] != 127):
            raise ValueError("Mismatched hop or output alignment")
        return spec|dict(graph_alignment_samples=127,algorithmic_latency_samples=255,
                         embedded_inline_output=True,inline_function=None,extra_queue_samples=0,
                         acquisition_samples=128,discard_initial_samples=127,host_postprocessing=False)

    def render(peers, adapter, audio, states, *, export=False):
        reference,after = family.render(peers,adapter,audio,states,export=export)
        inline = hop_remix_export.emit_inline(reference,audio,after)
        return inline,after

    return export_adapter(model,destination,model_type=family.StreamingRemix,
                          inspect=inspect,render=render,schema="inline-"+family.SCHEMA)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--endpoint-sha256",required=True)
    cli.add_argument("--arm",required=True)
    cli.add_argument("--destination",required=True,type=Path)
    args = cli.parse_args()
    folder = args.plan.resolve().parent/"records"
    plan = read(args.plan)
    if (sha(args.plan) != args.sha256 or sha(folder/"endpoint.json") != args.endpoint_sha256
            or plan != read(args.plan)):
        raise ValueError("Mismatched plan or endpoint")
    for family,api in (*FAMILIES,(atom_remix,atom_remix_export),
                       (stem_attention_remix,stem_attention_remix_export),
                       (band_state_remix,band_state_remix_export)):
        if plan["schema"]==family.SCHEMA and args.arm in family.ARMS:
            model = api.load_fitted(plan,folder,args.sha256,args.arm).eval()
            break
    else:
        raise ValueError("Expected a supported live training plan")
    receipt = export_inline(model,args.destination)
    print(json.dumps(receipt, sort_keys=True))


if __name__=="__main__":
    main()
