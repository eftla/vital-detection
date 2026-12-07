#!/usr/bin/env python
"""Fetch the Schellenberger et al. (2020) radar vital-signs dataset into data/raw/.

Dataset: "A dataset of clinically recorded radar vital signs with synchronised
reference sensor signals", Scientific Data 7, 291 (2020).
    Paper: https://doi.org/10.1038/s41597-020-00629-5
    Data : https://doi.org/10.6084/m9.figshare.12186516  (CC-BY 4.0)

The data comes as three ~2 GB zips (subjects 01-10, 11-20, 21-30) plus a small
spreadsheet with subject metadata. This script

1. asks the public figshare API for the file list (names, sizes, MD5 sums),
2. downloads every file that is missing or has the wrong MD5 (resuming partial
   downloads),
3. extracts the .mat files into data/raw/mat/GDNxxxx/.

If the sandbox cannot reach figshare, download the zips by hand (or get them
some other way) and run

    python scripts/download_data.py --from-zip path/to/datasets_subject_01_to_10_scidata.zip ...

which verifies and extracts local copies instead. Data is never committed (see
.gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_ID = 12186516
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MAT_DIR = RAW_DIR / "mat"

# Fallback list in case the API is unreachable but the download host is not
# (values copied from the figshare API, December 2026).
KNOWN_FILES = [
    {"id": 22515782, "name": "additional_data.xlsx", "size": 21363,
     "md5": "1c8c32c92ddb43145c06768d7dc75057"},
    {"id": 22515785, "name": "datasets_subject_01_to_10_scidata.zip", "size": 2090795424,
     "md5": "1376f77a618611b32eea8e07b4382a55"},
    {"id": 22516136, "name": "datasets_subject_11_to_20_scidata.zip", "size": 1946328412,
     "md5": "e5444c70740d2192e9d9f856a0af9ee6"},
    {"id": 22521941, "name": "datasets_subject_21_to_30_scidata.zip", "size": 1972962229,
     "md5": "5ba656b687e594f7811ce20604512fd4"},
]


def md5sum(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def list_files() -> list[dict]:
    """Return [{id, name, size, md5}] from the figshare API (or the fallback list)."""
    try:
        with urllib.request.urlopen(API_URL, timeout=60) as r:
            meta = json.load(r)
        return [
            {"id": f["id"], "name": f["name"], "size": f["size"], "md5": f["computed_md5"]}
            for f in meta["files"]
        ]
    except Exception as exc:  # noqa: BLE001 - any network error -> fallback
        print(f"[warn] figshare API unreachable ({exc}); using the built-in file list")
        return KNOWN_FILES


def download(file: dict, dest: Path, retries: int = 5) -> None:
    """Download one file with HTTP range resume and MD5 verification."""
    url = f"https://ndownloader.figshare.com/files/{file['id']}"
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                mode = "ab" if have else "wb"
                done, last = have, time.time()
                with open(part, mode) as out:
                    while block := r.read(4 << 20):
                        out.write(block)
                        done += len(block)
                        if time.time() - last > 5:
                            print(f"  {file['name']}: {done / 1e9:.2f} / {file['size'] / 1e9:.2f} GB")
                            last = time.time()
            break
        except Exception as exc:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  attempt {attempt} failed ({exc}); retrying in {wait}s")
            time.sleep(wait)
    else:
        raise SystemExit(
            f"Could not download {file['name']}. The sandbox may block figshare: download the "
            "zips manually and run this script with --from-zip <files>."
        )
    if md5sum(part) != file["md5"]:
        part.unlink()
        raise SystemExit(f"MD5 mismatch for {file['name']}; deleted the partial file, please rerun.")
    part.rename(dest)


def zip_subjects(name: str) -> range | None:
    """Subject numbers a dataset zip holds, from its name (e.g. ..._01_to_10_...)."""
    m = re.search(r"subject_(\d+)_to_(\d+)", name)
    return range(int(m.group(1)), int(m.group(2)) + 1) if m else None


def subject_number(subject: str) -> int:
    return int(re.sub(r"\D", "", subject))


def extract(zip_path: Path, subjects: set[str] | None = None) -> int:
    """Extract the .mat files of a zip into data/raw/mat/<subject>/ (skips existing).

    With `subjects`, only those subjects' folders are extracted."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename)
            if name.suffix != ".mat":
                continue
            if subjects is not None and name.parent.name not in subjects:
                continue
            # Guard against path traversal: keep only "<subject>/<file>.mat".
            target = MAT_DIR / name.parent.name / name.name
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-zip", nargs="+", type=Path, help="use local zip files instead of downloading")
    ap.add_argument("--no-extract", action="store_true", help="download only")
    ap.add_argument("--skip-md5", action="store_true", help="trust files that already exist with the right size")
    ap.add_argument("--subjects", nargs="+", metavar="GDNxxxx",
                    help="only these subjects: download just the zip(s) holding them and extract only them "
                         "(e.g. --subjects GDN0003 for a dashboard demo, ~2 GB)")
    args = ap.parse_args()
    wanted = {s.upper() for s in args.subjects} if args.subjects else None
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.from_zip:
        known = {f["name"]: f for f in KNOWN_FILES}
        zips = []
        for p in args.from_zip:
            if not p.exists():
                sys.exit(f"{p} does not exist")
            ref = known.get(p.name)
            if ref and not args.skip_md5 and md5sum(p) != ref["md5"]:
                sys.exit(f"{p} has the wrong MD5 (corrupt or incomplete upload?)")
            zips.append(p)
    else:
        zips = []
        for f in list_files():
            rng = zip_subjects(f["name"])
            if wanted is not None and rng is not None and not any(subject_number(s) in rng for s in wanted):
                continue                      # this zip holds none of the requested subjects
            dest = RAW_DIR / f["name"]
            ok = dest.exists() and dest.stat().st_size == f["size"]
            if ok and not args.skip_md5:
                ok = md5sum(dest) == f["md5"]
            if ok:
                print(f"[ok]   {f['name']}")
            else:
                print(f"[get]  {f['name']} ({f['size'] / 1e9:.2f} GB)")
                download(f, dest)
            if dest.suffix == ".zip":
                zips.append(dest)

    if not args.no_extract:
        for z in zips:
            print(f"[unzip] {z.name}: {extract(z, wanted)} new .mat files")
        n = len(list(MAT_DIR.glob("*/*.mat")))
        print(f"{n} .mat files in {MAT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
