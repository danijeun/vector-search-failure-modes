"""Download the MS MARCO embeddings (Cohere embed-english-v3.0) used by the experiments.

Files come from huggingface.co/datasets/Cohere/beir-embed-english-v3 (folder msmarco/)
and are checked against the SHA256 sums of the copies used for our results.
They are stored outside the repository (default ~/data/cs634, override with CS634_DATA)
because they are large (about 2.1 GB) and MS MARCO is licensed for non commercial
research only, so we do not redistribute it.

    python scripts/download_data.py            # download what is missing and verify
    python scripts/download_data.py --verify   # only verify
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/Cohere/beir-embed-english-v3/resolve/main/msmarco"
FILES = {  # local name: (remote path, size in bytes, sha256)
    "corpus_0000.parquet": ("corpus/0000.parquet", 2_118_624_298,
                            "54975b13fb21770eb6a516cc4698b048c1ac0e559688043ce79f09cc1448f004"),
    "queries_dev.parquet": ("queries/dev.parquet", 13_760_904,
                            "c10f47166ec7b883e7a4c43594fe8e55f164686351d82069e4d615a5fd37d6c0"),
    "qrels_dev.parquet": ("qrels/dev.parquet", 111_519,
                          "973bea871331018b6afe8108b507c139fdc695b7491a470ce53a375984eac30d"),
}
DEST = Path(os.environ.get("CS634_DATA", Path.home() / "data" / "cs634")) / "msmarco"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, out: Path) -> None:
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk); done += len(chunk)
            if total:
                print(f"\r  {out.name}: {done / total:6.1%}", end="", flush=True)
    print()
    tmp.rename(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="only check existing files")
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (remote, size, digest) in FILES.items():
        path = DEST / name
        if not path.exists() and not args.verify:
            print(f"downloading {name} ({size / 1e6:,.0f} MB)")
            download(f"{BASE}/{remote}", path)
        if not path.exists():
            print(f"MISSING  {path}"); ok = False; continue
        good = path.stat().st_size == size and sha256(path) == digest
        print(f"{'OK      ' if good else 'BAD HASH'} {path}")
        ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
