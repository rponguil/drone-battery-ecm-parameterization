#!/usr/bin/env python3
"""Refresh a delivery package's CHECKSUMS.sha256 without losing its structure.

The file has three parts and all three must survive a refresh:

  1. a comment header,
  2. one `<sha256>  <relative path>` line per file tracked in the package,
  3. a trailing block for the third-party raw datasets that are NOT redistributed
     (their hashes are the bytes actually used in the paper, and they cannot be
     recomputed from the package because the files are not in it).

A naive `find | sha256sum` regeneration silently drops part 3. This script
rewrites only part 2, verifies part 3 against the real dataset files when they
are reachable, and reports what changed.

Usage:
    python3 refresh_checksums.py <repositorio_dir> [--data-root DIR] [--check]

    --check   verify only; exit 1 if any tracked hash is stale.
"""
import argparse
import hashlib
import os
import sys

EXCLUDE_DIRS = {".git", ".ipynb_checkpoints", "__pycache__"}
EXCLUDE_NAMES = {"CHECKSUMS.sha256", ".DS_Store"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_sections(text):
    """Return (header, body_lines, trailer) preserving the trailing 3rd-party block."""
    lines = text.splitlines()
    # header: leading comment/blank lines
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
        i += 1
    header = lines[:i]
    # trailer: from the last comment block that is followed only by hash lines
    j = len(lines) - 1
    last_comment = None
    while j >= i:
        if lines[j].lstrip().startswith("#"):
            last_comment = j
            break
        j -= 1
    if last_comment is None:
        return header, lines[i:], []
    # walk back over the whole comment block
    k = last_comment
    while k - 1 >= i and (lines[k - 1].lstrip().startswith("#") or not lines[k - 1].strip()):
        k -= 1
    return header, lines[i:k], lines[k:]


def tracked_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for name in sorted(filenames):
            if name in EXCLUDE_NAMES:
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            out.append((rel.replace(os.sep, "/"), full))
    return sorted(out)


def parse_hash_lines(lines):
    d = {}
    for ln in lines:
        parts = ln.split(None, 1)
        if len(ln.strip()) and len(parts) == 2 and len(parts[0]) == 64:
            d[parts[1].strip()] = parts[0]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--data-root", default=None,
                    help="directory holding the third-party raw datasets, to verify the trailer")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    path = os.path.join(repo, "CHECKSUMS.sha256")
    if not os.path.exists(path):
        sys.exit(f"no CHECKSUMS.sha256 in {repo}")

    with open(path, encoding="utf8") as fh:
        header, body, trailer = split_sections(fh.read())

    old = parse_hash_lines(body)
    new = {}
    for rel, full in tracked_files(repo):
        new[rel] = sha256(full)

    changed = [r for r in new if r in old and old[r] != new[r]]
    added = [r for r in new if r not in old]
    removed = [r for r in old if r not in new]

    # verify the third-party trailer where the files are reachable
    trailer_status = []
    for rel, want in parse_hash_lines(trailer).items():
        cand = []
        if args.data_root:
            cand.append(os.path.join(args.data_root, rel))
        cand.append(os.path.join(repo, rel))
        got = None
        for c in cand:
            if os.path.exists(c) and os.path.getsize(c) > 0:
                got = sha256(c)
                break
        if got is None:
            trailer_status.append((rel, "not reachable, kept as recorded"))
        elif got == want:
            trailer_status.append((rel, "MATCH"))
        else:
            trailer_status.append((rel, f"MISMATCH got {got}"))

    for rel, st in trailer_status:
        print(f"third-party {rel}: {st}")
    for r in changed:
        print(f"changed  {r}")
    for r in added:
        print(f"added    {r}")
    for r in removed:
        print(f"removed  {r}")

    if any(st.startswith("MISMATCH") for _, st in trailer_status):
        sys.exit("third-party dataset hash mismatch; refusing to rewrite")

    if args.check:
        stale = bool(changed or added or removed)
        print("STALE" if stale else "UP TO DATE")
        sys.exit(1 if stale else 0)

    if not (changed or added or removed):
        print("no change")
        return

    out = list(header)
    for rel in sorted(new):
        out.append(f"{new[rel]}  {rel}")
    if trailer:
        out.append("")
        out.extend([ln for ln in trailer if ln.strip()])
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"rewrote {path}: {len(new)} tracked files, {len(parse_hash_lines(trailer))} third-party entries kept")


if __name__ == "__main__":
    main()
