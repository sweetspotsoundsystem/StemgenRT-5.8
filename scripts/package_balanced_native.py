"""Package a verified Balanced native model without any local training records."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from stemgenrt.fused_specialists import verify_bundle

ROOT = Path(__file__).resolve().parents[1]
FILES = ("manifest.json", "network.dat", "head.dat")


def package(native, destination):
    release = json.loads((ROOT / "stemgenrt/balanced_native.json").read_bytes())
    verify_bundle(native, release["manifest"])
    for name, digest in release["headers"].items():
        if hashlib.sha256((ROOT / "stemgenrt" / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected native header " + name)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Use an unused output path")
    with destination.open("xb") as output:
        try:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
                for name in FILES:
                    entry = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    archive.writestr(entry, (native / name).read_bytes())
            output.flush()
            with destination.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            if (checksum != release["archive"]["sha256"]
                    or destination.stat().st_size != release["archive"]["bytes"]):
                raise ValueError("Unexpected archive bytes")
        except BaseException:
            output.close()
            destination.unlink()
            raise
    return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(package(args.native, args.destination))
