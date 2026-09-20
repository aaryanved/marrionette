#!/usr/bin/env python3
"""Download the CMU Graphics Lab Motion Capture Database.

One 1.03 GB archive of every subject in ASF/AMC form. The database is free
for all uses and needs no account, which is the reason this project uses it;
see docs/decisions/0008-cmu-mocap-dataset.md.

Usage:
  python training/mocap/download.py --out data/cmu
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request
import zipfile

URL = "http://mocap.cs.cmu.edu/allasfamc.zip"
EXPECTED_BYTES = 1_083_549_385


def report(done: int, total: int) -> None:
    if not total:
        return
    percent = done / total * 100
    sys.stdout.write(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB  ({percent:5.1f}%)")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/cmu"))
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "allasfamc.zip"

    if archive.exists() and archive.stat().st_size == EXPECTED_BYTES:
        print(f"{archive} already downloaded")
    else:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL) as response, archive.open("wb") as handle:
            total = int(response.headers.get("content-length", 0))
            done = 0
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                done += len(chunk)
                report(done, total)
        print()

    subjects = args.out / "all_asfamc" / "subjects"
    if subjects.is_dir():
        print(f"{subjects} already extracted")
    else:
        print(f"extracting into {args.out}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(args.out)

    count = len(list(subjects.glob("*/*.amc")))
    print(f"{count} motion clips across {len(list(subjects.iterdir()))} subjects")

    if not args.keep_archive:
        archive.unlink(missing_ok=True)
        print(f"removed {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
