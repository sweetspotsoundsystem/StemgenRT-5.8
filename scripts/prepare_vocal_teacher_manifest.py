"""Create the training manifest for an artist-disjoint vocal fine-tune."""
import argparse
import json
from pathlib import Path
import re
import unicodedata


def artist_key(name):
    text=unicodedata.normalize("NFKD", name.split(" - ",1)[0]).casefold()
    return "".join(c for c in re.sub("^the +","",text) if c.isalnum())


def training_manifest(source, excluded):
    original=json.loads(source.read_bytes())
    names={artist_key(a) for a in excluded}
    if not names or "" in names or original["split"]!="train":
        raise ValueError("Supply a training manifest and artist names")
    held_hashes={t["files"]["mixture"]["sha256"] for t in original["tracks"] if artist_key(t["name"]) in names}
    kept=[t for t in original["tracks"] if artist_key(t["name"]) not in names and t["files"]["mixture"]["sha256"] not in held_hashes]
    roots=[dict(r,path=str((source.parent/r["path"]).resolve(strict=True))) for r in original["roots"]]
    if len(kept)==len(original["tracks"]) or {t["root_id"] for t in kept}!={r["id"] for r in roots}:
        raise ValueError("Artist exclusions must select held recordings and retain every training corpus")
    return dict(original, roots=roots, tracks=kept)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--exclude-artist",action="append",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=training_manifest(args.input,args.exclude_artist)
    with args.output.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")


if __name__=="__main__":main()
