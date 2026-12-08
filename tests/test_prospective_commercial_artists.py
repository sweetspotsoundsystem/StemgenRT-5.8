from copy import deepcopy

from stemgenrt import prospective_commercial_artists as selection


def test_artist_selection_excludes_names_versions_and_previous_audio(tmp_path,monkeypatch):
    def make(uid,artist,title):
        f=tmp_path/(uid+".stem.m4a")
        f.write_bytes(uid.encode())
        return dict(roles=["vocal_candidate"],source_path=str(f),source_size=len(uid),duration_seconds=150,
                    artist_key=artist,metadata=dict(artist=artist,title=title,isrc=uid))
    rows={k:make(k,a,t) for k,a,t in (("one","The Test Band","Mix"),("two","New Quartet","Previous"),
                                        ("three","A singer","New title"),("four","Long Bright","Track A"),("five","Long Bright Band","Track B"))}
    known={k:[] for k in ("artists","titles","isrcs","ids","fingerprints","hashes")}
    known.update(artists=["testband"],titles=["previous"],fingerprints=["previous-audio"])
    copy=deepcopy(known)
    monkeypatch.setattr(selection,"fingerprint",lambda p:"previous-audio" if p.name.startswith("three") else p.name)
    def decode(p,digest):
        assert p.name=="four.stem.m4a" and selection.sha(p)==digest
        return None,{k:44100*140 for k in ("mixture","drums","bass","vocals","other")}
    monkeypatch.setattr(selection,"decode",decode)
    cache=tmp_path/"cache"
    first=selection.select(rows,list(rows),known,cache,88064,65536,lambda:None)
    assert first["coverage"]=={"vocal_rich":1} and first["songs"][0]["id"]=="four" and set(first["skipped"])=={"one","two","three","five"}
    assert all(k%128==0 for k in first["songs"][0]["offsets"]) and known==copy
    monkeypatch.setattr(selection,"decode",lambda *_: (_ for _ in ()).throw(AssertionError("Repeated decoder")))
    assert first==selection.select(rows,list(rows),known,cache,88064,65536,lambda:None)
    assert selection.rank(rows,"seed")==selection.rank(dict(reversed(list(rows.items()))),"seed")
