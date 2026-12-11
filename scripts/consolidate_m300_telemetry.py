#!/usr/bin/env python3
"""
Consolidate (or verify) the DJI Matrice 300 RTK telemetry used in the article.

The analysis reads a single file, data/raw/dji_m300_flight/dji_m300_flight.csv, that is a
concatenation of the 20 per-flight records of the Zenodo deposit
(Grigoriou et al. 2024, doi:10.5281/zenodo.13682870, CC BY 4.0). The deposit itself is not
redistributed here: it is third-party data under its authors' licence.

This script lets a reader confirm that their consolidation matches the bytes the results
were computed from, in both directions.

  verify   -- check an existing consolidated file against the recorded SHA-256, and, when it
              differs, say exactly how (row count, per-flight row counts, column list), so a
              mismatch is diagnosable instead of opaque.
  build    -- concatenate per-flight CSVs from a directory into the consolidated layout.

The target layout, read off the file the article used:

  * separator ';', UTF-8 with a byte-order mark, 276,057 data rows, 34 columns
  * a leading 'flight' column carrying the flight number 1..20
  * the source files' own 'flight' column survives as the duplicate 'flight.1'; that
    duplication is a property of the artefact, not an accident of this script, and is kept
    so that the consolidated file remains byte-comparable
  * flights appear in ascending order, rows within a flight in source order

Usage:
    python3 scripts/consolidate_m300_telemetry.py verify [path]
    python3 scripts/consolidate_m300_telemetry.py build <src_dir> [out_path]
"""
import sys, os, hashlib, glob, io

REFERENCE_SHA256 = "eb62a7ba8db2fe3f79a3a6968d1ee6b1e2240870aa759c6be4a177835b1de7e6"
REL_PATH = os.path.join("data", "raw", "dji_m300_flight", "dji_m300_flight.csv")


def default_path(start):
    """Walk up from `start` until a data/raw/dji_m300_flight directory appears.

    The script sits at notebooks/scripts/ in the working tree and at repositorio/scripts/
    in the deposit, which are different depths below the data directory, so the location
    is searched for rather than assumed.
    """
    d = start
    for _ in range(5):
        cand = os.path.join(d, REL_PATH)
        if os.path.isdir(os.path.dirname(cand)):
            return cand
        d = os.path.dirname(d)
    return os.path.join(start, "..", REL_PATH)
SEP = ";"
N_ROWS = 276057
ROWS_PER_FLIGHT = {1: 15999, 2: 17406, 3: 15785, 4: 16043, 5: 17787, 6: 14399, 7: 10925,
                   8: 18279, 9: 11136, 10: 17946, 11: 16347, 12: 7172, 13: 6674, 14: 17311,
                   15: 17001, 16: 5421, 17: 13157, 18: 14931, 19: 15936, 20: 6402}
COLUMNS = ["flight", "seq", "uid", "timestamp", "flight_logic_state", "wind_speed",
           "wind_angle", "battery_voltage", "battery_current", "position_x", "position_y",
           "position_z", "altitude", "orientation_x", "orientation_y", "orientation_z",
           "orientation_w", "velocity_x", "velocity_y", "velocity_z", "angular_x",
           "angular_y", "angular_z", "linear_acceleration_x", "linear_acceleration_y",
           "linear_acceleration_z", "payload", "yaw", "flight.1", "IDLE_HOVER", "ASCEND",
           "TURN", "HMSL", "DESCEND"]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(path):
    import pandas as pd
    from collections import Counter
    cnt, rows, cols = Counter(), 0, None
    for chunk in pd.read_csv(path, sep=SEP, chunksize=500_000, low_memory=False):
        cnt.update(chunk["flight"].astype(int).tolist())
        rows += len(chunk)
        cols = list(chunk.columns)
    return rows, dict(sorted(cnt.items())), cols


def verify(path):
    if not os.path.exists(path):
        print(f"NOT FOUND: {path}")
        print("Download the deposit (doi:10.5281/zenodo.13682870) and run `build` first.")
        return 2
    digest = sha256_of(path)
    print(f"file    : {path}")
    print(f"sha256  : {digest}")
    if digest == REFERENCE_SHA256:
        print("MATCH: byte-identical to the file the published results were computed from.")
        return 0
    print(f"expected: {REFERENCE_SHA256}")
    print("MISMATCH. Structural comparison follows, so that the cause is identifiable "
          "rather than merely reported.\n")
    rows, per_flight, cols = describe(path)
    ok = True
    if rows != N_ROWS:
        print(f"  rows: {rows} (expected {N_ROWS}, difference {rows - N_ROWS:+d})"); ok = False
    if cols != COLUMNS:
        missing = [c for c in COLUMNS if c not in cols]
        extra = [c for c in cols if c not in COLUMNS]
        print(f"  columns: {len(cols)} (expected {len(COLUMNS)})")
        if missing: print(f"    missing: {missing}")
        if extra:   print(f"    unexpected: {extra}")
        if not missing and not extra: print("    same set, different order")
        ok = False
    for f, n in ROWS_PER_FLIGHT.items():
        got = per_flight.get(f)
        if got != n:
            print(f"  flight {f:2d}: {got} rows (expected {n})"); ok = False
    if ok:
        print("  structure matches; the difference is in formatting (line endings, float "
              "repr, BOM or column order within a row). The analysis reads this file with "
              "pandas, so a formatting-only difference does not change any published "
              "number, but the checksum in CHECKSUMS.sha256 will not match.")
    return 1


def build(src_dir, out_path):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(src_dir, "*.csv")))
    if not files:
        print(f"no .csv files in {src_dir}")
        return 2
    print(f"{len(files)} source files in {src_dir}")
    frames = []
    for i, p in enumerate(sorted(files), start=1):
        df = pd.read_csv(p, sep=SEP, low_memory=False)
        df.insert(0, "flight", i)
        frames.append(df)
        print(f"  flight {i:2d}: {len(df):6d} rows  <- {os.path.basename(p)}")
    out = pd.concat(frames, ignore_index=True)
    with io.open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        out.to_csv(f, sep=SEP, index=False)
    print(f"\nwrote {out_path}: {len(out)} rows, {out.shape[1]} columns")
    print("Now run `verify` on it. The flight numbering above follows the sorted file order; "
          "if verify reports per-flight row-count mismatches, the deposit's file ordering "
          "differs from the one used here and the mapping has to be set explicitly.")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in ("verify", "build"):
        print(__doc__)
        sys.exit(1)
    here = os.path.dirname(os.path.abspath(__file__))
    if args[0] == "verify":
        p = args[1] if len(args) > 1 else default_path(here)
        sys.exit(verify(os.path.abspath(p)))
    if len(args) < 2:
        print("build needs a source directory"); sys.exit(1)
    out = args[2] if len(args) > 2 else default_path(here)
    sys.exit(build(args[1], os.path.abspath(out)))
