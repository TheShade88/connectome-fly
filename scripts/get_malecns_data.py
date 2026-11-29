"""Download the three MaleCNS v1.0 files the male fly needs (about 565 MB, public, CC BY 4.0, no login).

usage: python scripts/get_malecns_data.py

Source: gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/ (https://male-cns.janelia.org/download/).
Destination: <FLYPOKE_DATA>/malecns/ (the FlyWire data folder used by flyfea.brain.fly, sub-folder malecns).
Existing files with the expected size are skipped.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flyfea.brain.fly import DEFAULT_DATA_DIR  # noqa: E402

BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = {   # name: size in bytes (2026-10-14)
    "body-annotations-male-cns-v1.0-minconf-0.5.feather": 14_483_314,
    "body-neurotransmitters-male-cns-v1.0.feather": 43_282_834,
    "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather": 508_025_642,
}

if __name__ == "__main__":
    out = DEFAULT_DATA_DIR / "malecns"
    out.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        dst = out / name
        if dst.exists() and dst.stat().st_size == size:
            print(f"have {name}")
            continue
        print(f"downloading {name} ({size / 1e6:.0f} MB) ...", flush=True)
        urllib.request.urlretrieve(BASE + name, dst)
        got = dst.stat().st_size
        print(f"  {got:,} bytes {'OK' if got == size else '(size differs from 2026-10-14 listing)'}")
    print(f"MaleCNS data in {out}")
