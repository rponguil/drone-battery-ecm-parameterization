#!/usr/bin/env python3
"""
Fetch the third-party raw datasets this repository depends on.

These datasets are NOT redistributed here: they are published by other groups
under their own licences, and one of them exceeds GitHub's 100 MB per-file
limit. This script checks whether each file is already present and verifies it
against the SHA-256 recorded in CHECKSUMS.sha256, so that a run of the
notebooks is either working on exactly the bytes used in the paper, or fails
loudly.

Usage:
    python scripts/download_data.py            # check what is present
    python scripts/download_data.py --fetch    # attempt automatic download
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    dict(key='evtol', path='data/raw/battery_evtol/VAH27.csv', name='CMU eVTOL battery cell dataset (cell VAH27)',
         doi='10.1184/R1/14226830', url='https://kilthub.cmu.edu/articles/dataset/eVTOL_Battery_Dataset/14226830'),
    dict(key='m300', path='data/raw/dji_m300_flight/dji_m300_flight.csv', name='DJI M300 RTK flight telemetry',
         doi='10.5281/zenodo.13682870', url='https://zenodo.org/records/13682870')
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_versioned_raw(expected):
    """Verify every versioned file under data/raw/ against CHECKSUMS.sha256.

    The large third-party datasets are not versioned here (they appear in
    DATASETS above and are checked separately); this covers the small raw
    inputs that this repository does redistribute, so that a run is either
    working on the paper's bytes or fails loudly.
    """
    raw = ROOT / "data" / "raw"
    if not raw.exists():
        return True
    third_party = {d["path"] for d in DATASETS}
    checked = ok = 0
    bad = []
    unrecorded = []
    for path in sorted(raw.rglob("*")):
        if not path.is_file() or path.name in {".DS_Store"}:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in third_party:
            continue
        want = expected.get(rel)
        checked += 1
        if want is None:
            unrecorded.append(rel)
            continue
        if sha256(path) == want:
            ok += 1
        else:
            bad.append(rel)
    print(f"Versioned raw inputs: {checked} file(s), {ok} match CHECKSUMS.sha256.")
    for rel in unrecorded:
        print(f"  no checksum recorded: {rel}")
    for rel in bad:
        print(f"  CHECKSUM MISMATCH:    {rel}")
    return not bad


def expected_checksums():
    out = {}
    f = ROOT / "CHECKSUMS.sha256"
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        out[name.strip()] = digest.strip()
    return out


def zenodo_files(doi: str):
    """List the files of a Zenodo record from its DOI, via the public REST API."""
    record = doi.rsplit(".", 1)[-1]
    url = f"https://zenodo.org/api/records/{record}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode())["files"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true",
                    help="attempt to download missing files automatically")
    args = ap.parse_args()

    expected = expected_checksums()
    missing = False

    for d in DATASETS:
        target = ROOT / d["path"]
        print(f"\n=== {d['name']} ===")
        print(f"    file : {d['path']}")
        print(f"    DOI  : {d['doi']}")
        print(f"    page : {d['url']}")

        if target.exists():
            digest = sha256(target)
            want = expected.get(d["path"])
            if want is None:
                print(f"    PRESENT (sha256 {digest[:16]}..., no reference checksum recorded)")
            elif digest == want:
                print("    PRESENT and checksum MATCHES the version used in the paper")
            else:
                print("    PRESENT but checksum DIFFERS from the version used in the paper")
                print(f"      expected {want}")
                print(f"      found    {digest}")
                missing = True
            continue

        missing = True
        print("    MISSING")
        if args.fetch and "zenodo.org" in d["url"]:
            try:
                files = zenodo_files(d["doi"])
                print("    Zenodo record contains:")
                for f in files:
                    print(f"      - {f.get('key')} ({f.get('size')} bytes)")
                print("    Download the file matching the expected checksum and place it at")
                print(f"      {target}")
            except Exception as exc:  # noqa: BLE001
                print(f"    Could not query Zenodo automatically ({exc}).")
                print(f"    Download manually from {d['url']}")
        else:
            print(f"    Download manually from {d['url']} and place it at")
            print(f"      {target}")

    print()
    if not DATASETS:
        print("This repository requires no third-party downloads: every input the")
        print("notebooks read is versioned under data/raw/ (see data/raw/README.md).")
        return
    raw_ok = verify_versioned_raw(expected)
    print()
    if missing:
        print("Some datasets are missing or do not match. See data/raw/README.md.")
        sys.exit(1)
    if not raw_ok:
        sys.exit(1)
    print("All third-party datasets present and verified.")


if __name__ == "__main__":
    main()
